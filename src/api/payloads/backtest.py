"""Replaying an algorithm over history, and caching the result.

Split out of the single ``api_payloads`` module. Public names are unchanged and still
importable from ``api_payloads``.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd

from ...algorithms.registry import canonical_algorithm_id, get_algorithm_class
from ...brokerages.alpaca.client import create_data_client
from ...core.config.defaults import BACKTEST_PERIOD
from ...core.config import DEFAULT_STRATEGY_ID, get_config
from ...core.cron import CronError, CronSpec, parse_cron
from ...core.strategy_models import STRATEGY_LABELS, prepared_strategy_frame
from ...data import fetch_daily_bars
from ...data.bars import TRADING_MINUTES_PER_DAY, prices_at
from ...data.duckdb_store import pooled_connections
from ...data.state_store import load_state, save_state
from ...common.lazy_field import LazyField
from ...data.universe import resolve_project_path
from ...execution.metrics import calculate_performance_metrics
from ...execution.replay import replay
from ..controls import find_deployment, load_controls
from .strategy_config import config_for_strategy_view

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BACKTEST_CACHE_PATH = "data/backtest_cache.json"
BACKTEST_CACHE_STATE_KEY = "backtest_cache"

#: Bumped whenever the shape of a cached payload changes. ``_load_backtest_cache`` throws away
#: any cache whose version differs, which is the only thing stopping a row written under an
#: older schema from being served to a frontend that no longer understands it.
#:
#: 10: row timestamps carry the time of day.
#: 11: rows carry ``trade_shares`` beside ``trades``.
#: 12: the paper book fills whole shares only, so cached curves priced in fractional fills
#:     are stale.
#: 13: runs are priced at the deployment's own time of day, not off the previous close.
BACKTEST_CACHE_VERSION = 13

BACKTEST_STARTING_EQUITY = 10_000.0


def _backtest_starting_equity() -> float:
    value = float(get_config().backtest_starting_equity or BACKTEST_STARTING_EQUITY)
    return max(value, 1.0)


def _date_range(period: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """An explicit ``YYYY-MM-DD:YYYY-MM-DD`` window, both ends inclusive; None for ``Nm``/``ytd``."""
    match = re.fullmatch(r"(\d{4}-\d{2}-\d{2}):(\d{4}-\d{2}-\d{2})", str(period or "").strip())
    if not match:
        return None
    start, end = (pd.Timestamp(value, tz="UTC") for value in match.groups())
    return (start, end) if start < end else None


def _period_start(period: str) -> pd.Timestamp:
    now = pd.Timestamp.now(tz="UTC")
    if dates := _date_range(period):
        return dates[0]
    months = _period_months(period)
    if months:
        return now - pd.DateOffset(months=months)
    normalized = period.lower()
    if normalized == "ytd":
        return pd.Timestamp(now.year, 1, 1, tz="UTC")
    return now - pd.DateOffset(months=_period_months(BACKTEST_PERIOD))


def _period_label(period: str) -> str:
    if dates := _date_range(period):
        return f"{dates[0].date()} → {dates[1].date()}"
    months = _period_months(period)
    if months:
        return f"{months}M"
    normalized = period.lower()
    if normalized == "ytd":
        return "YTD"
    return period.upper()


def _period_row_count(period: str) -> int:
    # Sessions back to the window's start, not its length: bar fetches count back from today.
    if dates := _date_range(period):
        return max(int((pd.Timestamp.now(tz="UTC") - dates[0]).days * 252 / 365) + 2, 2)
    months = _period_months(period)
    if months:
        return max(int(round(months * 22)), 2)
    return max(int(round((_period_months(BACKTEST_PERIOD)) * 22)), 2)


def _period_months(period: str) -> int | None:
    normalized = str(period or "").strip().lower()
    aliases = {
        "2mo": 2,
        "2month": 2,
        "2months": 2,
        "4mo": 4,
        "4month": 4,
        "4months": 4,
        "6mo": 6,
        "6month": 6,
        "6months": 6,
    }
    if normalized in aliases:
        return aliases[normalized]
    match = re.fullmatch(r"([1-9][0-9]*)m", normalized)
    if match:
        return int(match.group(1))
    return None


def _default_backtest_period() -> str:
    """The window a backtest runs when the caller names none. Fixed, not configured."""
    return BACKTEST_PERIOD


def _load_backtest_cache(path: str = BACKTEST_CACHE_PATH) -> dict[str, Any]:
    if path == BACKTEST_CACHE_PATH:
        cache = load_state(
            BACKTEST_CACHE_STATE_KEY,
            {"version": BACKTEST_CACHE_VERSION, "items": {}},
        )
        if cache.get("version") == BACKTEST_CACHE_VERSION and isinstance(cache.get("items"), dict):
            return cache
        return {"version": BACKTEST_CACHE_VERSION, "items": {}}

    cache_path = resolve_project_path(path)
    if not cache_path.exists():
        return {"version": BACKTEST_CACHE_VERSION, "items": {}}
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"version": BACKTEST_CACHE_VERSION, "items": {}}
    if cache.get("version") != BACKTEST_CACHE_VERSION or not isinstance(cache.get("items"), dict):
        return {"version": BACKTEST_CACHE_VERSION, "items": {}}
    return cache


def _save_backtest_cache(cache: dict[str, Any], path: str = BACKTEST_CACHE_PATH) -> None:
    if path == BACKTEST_CACHE_PATH:
        save_state(BACKTEST_CACHE_STATE_KEY, cache)
        return

    cache_path = resolve_project_path(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")


#: How long a replayed curve is served before a visit starts recomputing it. A backtest does not
#: age the way a signal view does -- the fingerprint in the cache key already catches a config
#: change, and a finished replay of a closed window is the same curve tomorrow. What does move is
#: the bar data underneath it, so this is a slow drip rather than a staleness rule: long enough
#: that flipping between windows never queues a replay per click.
BACKTEST_TTL_SECONDS = 6 * 60 * 60.0

#: One row, read-modify-written, now from background threads. See the signals cache for the
#: failure this prevents: two replays finishing together, the second dropping the first.
_BACKTEST_LOCK = threading.Lock()


def _backtest_cron(strategy: str) -> CronSpec:
    """The schedule a backtest runs on: the deployment's own, else the algorithm's default.

    The deployment's, because the time of day decides which prices a run could see: one at 15:45
    trades on today's session and one at 10:00 mostly on yesterday's.
    """
    deployment = find_deployment(load_controls(), strategy) or {}
    default = get_algorithm_class(strategy).cron
    try:
        return parse_cron(deployment.get("cron") or default)
    except CronError:
        return parse_cron(default)


def _cache_key(strategy: str, period: str, account_id: str = "") -> str:
    """Hash of everything a cached backtest's validity depends on.

    The algorithm declares its own half through ``config_fingerprint`` -- how DCA's plan gets
    in without this function knowing DCA exists. The account is part of the basis too, since
    some config is per account: without it, one algorithm viewed against two accounts would
    collide on one cache entry.
    """
    config = config_for_strategy_view(strategy, account_id)
    try:
        algorithm_basis = get_algorithm_class(strategy).from_config(config).config_fingerprint(config)
    except (KeyError, TypeError, ValueError):
        # An unresolvable strategy still needs a stable key -- reporting it is compute's job.
        algorithm_basis = {"unresolved": strategy}
    try:
        cron = _backtest_cron(strategy).expression
    except KeyError:
        cron = ""
    cache_basis = {
        "cron": cron,
        "strategy": strategy,
        "period": period,
        "account": getattr(config, "account_id", ""),
        "data_feed": config.alpaca_data_feed,
        "starting_equity": _backtest_starting_equity(),
        # Shared knobs every algorithm is sized and costed by, whatever it decides.
        "portfolio": {
            "max_weight_per_symbol": config.max_weight_per_symbol,
            "max_portfolio_exposure": config.max_portfolio_exposure,
            "cash_buffer": config.cash_buffer,
            "transaction_cost_bps": config.transaction_cost_bps,
        },
        "algorithm": algorithm_basis,
    }
    encoded = json.dumps(cache_basis, sort_keys=True, default=str).encode("utf-8")
    return sha256(encoded).hexdigest()


def _json_backtest_rows(history_df: pd.DataFrame) -> list[dict[str, Any]]:
    """The replay's rows as JSON, timestamps and all -- ISO 8601 with time of day, not just the
    date, so an intraday replay's several-bars-per-session don't collapse onto one x-position."""
    rows_df = history_df.reset_index().copy()
    for column in rows_df.columns:
        if pd.api.types.is_datetime64_any_dtype(rows_df[column]):
            rows_df[column] = pd.to_datetime(rows_df[column], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return json.loads(rows_df.to_json(orient="records"))


def _numeric_column(history_df: pd.DataFrame, column: str, fallback: str | None = None) -> pd.Series:
    """``history_df[column]``, coerced to numeric with bad/missing values as 0.0."""
    series = history_df.get(column, history_df.get(fallback, pd.Series(dtype=float)) if fallback else pd.Series(dtype=float))
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def _backtest_order_summary(history_df: pd.DataFrame) -> dict[str, Any]:
    turnover = _numeric_column(history_df, "turnover").abs()
    order_counts = _numeric_column(history_df, "order_count")
    planned_values = _numeric_column(history_df, "planned_order_value")
    skipped_values = _numeric_column(history_df, "skipped_order_value")
    scheduled_counts = _numeric_column(history_df, "scheduled_order_count")
    skipped_counts = _numeric_column(history_df, "skipped_order_count")
    gross_exposure = _numeric_column(history_df, "gross_exposure", fallback="invested").abs()
    equity = pd.to_numeric(history_df.get("equity", pd.Series(dtype=float)), errors="coerce").replace(0, pd.NA)
    starting_equity_series = pd.to_numeric(history_df.get("equity", pd.Series(dtype=float)), errors="coerce").dropna()
    starting_equity = float(starting_equity_series.iloc[0]) if not starting_equity_series.empty else 0.0
    exposure_ratio = (gross_exposure / equity).replace([float("inf"), float("-inf")], pd.NA).dropna()
    order_days = int((turnover > 0).sum())
    total_order_value = float(turnover.sum())
    total_orders = int(order_counts.sum()) if not order_counts.empty else order_days
    max_gross_exposure = float(gross_exposure.max()) if not gross_exposure.empty else 0.0
    return {
        "total_orders": total_orders,
        "scheduled_orders": int(scheduled_counts.sum()) if not scheduled_counts.empty else total_orders,
        "skipped_orders": int(skipped_counts.sum()) if not skipped_counts.empty else 0,
        "order_days": order_days,
        "total_order_value": total_order_value,
        "cumulative_turnover": total_order_value,
        "planned_order_value": float(planned_values.sum()) if not planned_values.empty else total_order_value,
        "skipped_order_value": float(skipped_values.sum()) if not skipped_values.empty else 0.0,
        "average_order_day_value": total_order_value / order_days if order_days else 0.0,
        "max_order_day_value": float(turnover.max()) if not turnover.empty else 0.0,
        "max_gross_exposure": max_gross_exposure,
        "max_gross_exposure_pct": float(exposure_ratio.max()) if not exposure_ratio.empty else 0.0,
        "capital_limit": starting_equity,
        "max_capital_at_work": max_gross_exposure,
        "max_capital_at_work_pct_of_start": max_gross_exposure / starting_equity if starting_equity else 0.0,
    }


def _backtest_response(
    history_df: pd.DataFrame,
    *,
    strategy: str,
    label: str,
    period: str,
    source: str,
    cached: bool = False,
    updated_at: str | None = None,
) -> dict[str, Any]:
    sizing_config = get_config(strategy_id=strategy)
    if history_df.empty:
        raise RuntimeError("Backtest did not produce any equity history.")
    history_df = history_df.copy()
    backtest_cash_limit = _backtest_starting_equity()
    starting_raw_equity = float(history_df["equity"].iloc[0])
    if starting_raw_equity:
        scale = backtest_cash_limit / starting_raw_equity
        for column in (
            "equity",
            "cash",
            "invested",
            "turnover",
            "transaction_costs",
            "dca_contributions",
            "gross_exposure",
            "long_value",
            "short_value",
            "planned_order_value",
            "skipped_order_value",
        ):
            if column in history_df:
                history_df[column] = pd.to_numeric(history_df[column], errors="coerce") * scale
        if "positions" in history_df:
            history_df["positions"] = history_df["positions"].apply(
                lambda positions: {
                    str(symbol): float(value) * scale
                    for symbol, value in (positions or {}).items()
                    if abs(float(value or 0.0) * scale) > 0.005
                }
                if isinstance(positions, dict)
                else {}
            )
    metrics = calculate_performance_metrics(history_df["equity"])
    starting_equity = float(history_df["equity"].iloc[0])
    ending_equity = float(history_df["equity"].iloc[-1])
    ending_cash = float(pd.to_numeric(history_df.get("cash", pd.Series([0.0])), errors="coerce").fillna(0.0).iloc[-1])
    ending_invested = float(pd.to_numeric(history_df.get("invested", pd.Series([0.0])), errors="coerce").fillna(0.0).iloc[-1])
    profit_loss = ending_equity - starting_equity
    return {
        "period": period,
        "period_label": _period_label(period),
        "strategy": strategy,
        "strategy_label": label,
        "source": source,
        "cached": cached,
        "updated_at": updated_at or pd.Timestamp.now(tz="UTC").isoformat(),
        "metrics": metrics,
        "starting_equity": starting_equity,
        "ending_equity": ending_equity,
        "ending_cash": ending_cash,
        "ending_invested": ending_invested,
        "profit_loss": profit_loss,
        "total_return": (ending_equity / starting_equity - 1) if starting_equity else 0.0,
        "sizing": {
            "starting_equity": backtest_cash_limit,
            "cash_limit": backtest_cash_limit,
            "cash_account_only": True,
            "max_portfolio_exposure": sizing_config.max_portfolio_exposure,
            "max_weight_per_symbol": sizing_config.max_weight_per_symbol,
            "cash_buffer": sizing_config.cash_buffer,
        },
        "orders": _backtest_order_summary(history_df),
        "rows": _json_backtest_rows(history_df),
    }


def _fetch_backtest_history(strategy: str, period: str, config) -> dict[str, pd.DataFrame]:
    algorithm = get_algorithm_class(strategy).from_config(config)
    requirements = algorithm.requirements(config, {})
    symbols = requirements.price_symbols or config.symbols
    bars_by_symbol = fetch_daily_bars(
        symbols,
        config=config,
        lookback_days=int(requirements.daily_lookback_days or config.momentum_lookback_days),
        ma_days=int(requirements.daily_ma_days or 0),
        extra_buffer_days=int(requirements.daily_extra_buffer_days or 0) + _period_row_count(period) + 10,
        data_client=create_data_client(config),
        include_latest=True,
    )

    daily_history: dict[str, pd.DataFrame] = {}
    for symbol, frame in bars_by_symbol.items():
        work = prepared_strategy_frame(frame)
        if work.empty:
            continue
        work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
        daily_history[symbol] = work.sort_values("timestamp").set_index("timestamp")
    return daily_history


def _fetch_intraday_backtest_history(
    strategy: str, period: str, config, daily_history: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Fetch intraday bars for algorithms that need them (e.g. options_maxxing).

    Returns a dict keyed by symbol, indexed by intraday timestamps. Each frame has
    OHLCV columns. Falls back to an empty dict if no intraday data is available.
    """
    from ...data.bars import read_history

    algorithm = get_algorithm_class(strategy).from_config(config)
    requirements = algorithm.requirements(config, {})
    bar_minutes = requirements.preferred_bar_minutes or 15
    lookback_minutes = requirements.intraday_lookback_minutes or 0
    if lookback_minutes <= 0:
        return {}

    symbols = sorted(daily_history)
    start = _period_start(period)
    span_days = max((pd.Timestamp.now(tz="UTC") - start).days + 10, 30)  # lookback + the period
    span_minutes = span_days * TRADING_MINUTES_PER_DAY + lookback_minutes

    intraday_history: dict[str, pd.DataFrame] = {}
    providers = _configured_history_providers(config)
    for symbol in symbols:
        best = pd.DataFrame()
        for provider in [*providers, None]:
            try:
                bars = read_history(
                    symbol,
                    lookback_minutes=span_minutes,
                    end=pd.Timestamp.now(tz="UTC"),
                    provider=provider,
                )
            except Exception as exc:
                logger.debug("Intraday fetch failed provider=%s symbol=%s: %s", provider, symbol, exc)
                continue
            if bars.empty:
                continue
            if "interval_minutes" in bars.columns:  # filter to the desired resolution
                bars = bars[bars["interval_minutes"] == bar_minutes]
            if bars.empty:
                continue
            stamps = pd.DatetimeIndex(pd.to_datetime(bars["timestamp"], utc=True))
            work = bars.copy()
            work.index = stamps
            work = work.sort_index()
            if best.empty or len(work) > len(best):
                best = work
        if not best.empty:
            intraday_history[symbol] = best[["open", "high", "low", "close", "volume"]].copy()
    return intraday_history


def _configured_history_providers(config) -> list[str]:
    providers = [
        str(provider).strip().lower()
        for provider in getattr(config, "intraday_market_data_provider_order", [])
        if str(provider).strip()
    ]
    return providers or ["yfinance"]


def _compute_backtest(strategy: str, period: str, account_id: str = "") -> dict[str, Any]:
    """Backtest by replaying the algorithm itself.

    One path for every algorithm: whatever ``requirements()`` declares is what the replay
    loads, and whatever ``plan`` decides is what gets traded, so a backtest cannot test
    different logic than the runtime. Replayed against the account the strategy is deployed
    on, since some config (e.g. a DCA plan) is per account.
    """
    starting_equity = _backtest_starting_equity()
    config = config_for_strategy_view(strategy, account_id)
    algorithm = get_algorithm_class(strategy).from_config(config)
    cron = _backtest_cron(strategy)
    requirements = algorithm.requirements(config, {})

    # Outside any pooled connection: this is network I/O writing provider bars into the cache,
    # and holding the database file open across it locks every other process out.
    daily_history = _fetch_backtest_history(strategy, period, config)
    if not daily_history:
        raise RuntimeError("No historical bars were available for the backtest.")

    # Algorithms declaring intraday_lookback_minutes > 0 get intraday bars and the replay
    # steps at intraday intervals instead of daily.
    intraday_minutes = 0
    intraday_history: dict[str, pd.DataFrame] | None = None
    if requirements.intraday_lookback_minutes > 0:
        intraday_minutes = requirements.preferred_bar_minutes or 15
        intraday_history = _fetch_intraday_backtest_history(strategy, period, config, daily_history)

    start = _period_start(period)
    end = _date_range(period)[1] if _date_range(period) else None
    # A fund that did not trade yet at the window's start (IBIT before 2024) is not a candidate
    # in it. Left in, the shared date axis would silently shrink the window to its listing.
    not_listed = sorted(symbol for symbol, frame in daily_history.items() if frame.index[0] > start)
    daily_history = {s: f for s, f in daily_history.items() if s not in not_listed} or daily_history
    trade_dates = sorted(set.intersection(*(set(df.index) for df in daily_history.values())))
    in_period = [date for date in trade_dates
                 if date >= start and (end is None or date.normalize() <= end)]
    if end is not None and len(in_period) < 2:
        raise RuntimeError(f"No daily bars inside {_period_label(period)}.")
    trade_dates = in_period if len(in_period) >= 2 else trade_dates[-_period_row_count(period):]
    if len(trade_dates) < 2:
        raise RuntimeError("No common trading dates were available for the backtest period.")

    run_time = cron.first_time()
    with pooled_connections(read_only=True):
        # The cached bars nearest the run, so a decision and its fill share the price a live run
        # would have had. Whatever the cache lacks, the replay answers from daily bars.
        intraday_prices = {} if intraday_history else {
            symbol: prices_at(
                symbol, run_time,
                start=trade_dates[0] - pd.Timedelta(days=1), end=trade_dates[-1] + pd.Timedelta(days=1),
            )
            for symbol in daily_history
        }
        history_df, coverage = replay(
            algorithm,
            config,
            daily_history=daily_history,
            trade_dates=trade_dates,
            # Date-level only: the replay steps once per day, and ``run_time`` prices that step.
            should_run=lambda date: cron.matches_date(date),
            run_time=run_time,
            intraday_prices=intraday_prices,
            starting_equity=starting_equity,
            history_providers=_configured_history_providers(config),
            intraday_history=intraday_history,
            intraday_minutes=intraday_minutes,
        )
    payload = _backtest_response(
        history_df,
        strategy=strategy,
        label=STRATEGY_LABELS.get(strategy, strategy.replace("_", " ").title()),
        period=period,
        source="algorithm",
    )
    # Surfaced, not buried: an unreachable window scores every symbol near zero, which would
    # otherwise read as a poor strategy rather than an unsupported window.
    payload["coverage"] = coverage.as_dict()
    payload["account_id"] = getattr(config, "account_id", "")
    payload["not_listed"] = not_listed
    return payload


def _unsupported_reason(strategy: str) -> str:
    """Why this algorithm cannot be replayed, or an empty string when it can.

    Read off the class without instantiating it -- a property of the strategy, not of a
    particular deployment, and instantiating would authenticate a brokerage just to answer it.
    """
    try:
        algorithm = get_algorithm_class(strategy)
    except KeyError:
        return ""
    if getattr(algorithm, "backtestable", True):
        return ""
    return (
        getattr(algorithm, "not_backtestable_reason", "")
        or f"{strategy} cannot be backtested."
    )


def _compute_and_store_backtest(key: str) -> dict[str, Any]:
    """Replay one window and store the curve. The slow half, off the request thread.

    The key carries the arguments rather than the fingerprint, so it can be read back into
    them; the *stored* key is the fingerprinted one, which is what keeps a curve replayed under
    one tuning from ever being served for another.
    """
    strategy, period, account_id = key.split("|", 2)
    # Taken before the replay, so a config saved while it runs files this curve under the
    # config it was actually replayed with -- and the next read sees the mismatch and replays.
    basis = _cache_key(strategy, period, account_id)
    payload = _compute_backtest(strategy, period, account_id)
    payload["cached"] = False
    payload[BASIS_FIELD] = basis
    with _BACKTEST_LOCK:
        cache = _load_backtest_cache()
        cache["items"][basis] = payload
        _save_backtest_cache(cache)
    return payload


#: Which config a curve was replayed under. The in-memory key below is the request's identity
#: and cannot see a save, so a read compares this with the config as it is now.
BASIS_FIELD = "config_basis"

BACKTESTS = LazyField("backtest", _compute_and_store_backtest, ttl_seconds=BACKTEST_TTL_SECONDS)


def _stored_backtest(cache_key: str) -> dict[str, Any] | None:
    with _BACKTEST_LOCK:
        return _load_backtest_cache()["items"].get(cache_key)


def backtest_payload(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """One replayed window: the curve last computed, and a newer one on its way.

    Visiting is what runs it. A read answers instantly with the stored curve and replays behind
    it when that curve is older than :data:`BACKTEST_TTL_SECONDS`, so the chart is never blank
    while a replay is in flight. ``refresh`` is an explicit reload: the stored curve is dropped
    so the chart clears to its skeleton, and the replay runs in the background rather than
    holding the request open for the minutes a long window takes.
    """
    body = body or {}
    period = str(body.get("period") or _default_backtest_period()).strip().lower()
    if ":" in period and not _date_range(period):
        return {"strategy": str(body.get("strategy") or ""), "period": period, "period_label": period,
                "cached": False, "supported": True, "error": "Pick a start date before the end date."}
    strategy = canonical_algorithm_id(str(body.get("strategy") or DEFAULT_STRATEGY_ID))[:80]
    refresh = bool(body.get("refresh"))
    account_id = str(body.get("account_id") or body.get("accountId") or "")[:80]
    shape = {"strategy": strategy, "period": period, "period_label": _period_label(period)}

    # Asked before the cache and before any work, so an unreplayable algorithm says so
    # consistently rather than surfacing a NotImplementedError as a 500.
    unsupported = _unsupported_reason(strategy)
    if unsupported:
        return {**shape, "cached": False, "supported": False, "error": unsupported}

    key = f"{strategy}|{period}|{account_id}"

    if refresh:
        with _BACKTEST_LOCK:
            cache = _load_backtest_cache()
            if cache["items"].pop(_cache_key(strategy, period, account_id), None) is not None:
                _save_backtest_cache(cache)
        BACKTESTS.recompute(key)
        return {**shape, "cached": False, "state": "computing", "refreshing": True, "error": ""}

    current = _cache_key(strategy, period, account_id)
    snapshot = BACKTESTS.get(key)
    if snapshot["value"] and snapshot["value"].get(BASIS_FIELD) != current:
        # Replayed under a config that has since been saved over; with a six-hour TTL, serving
        # it meant a saved plan could take that long to reach the chart.
        snapshot = BACKTESTS.recompute(key)
    stored = snapshot["value"] or _stored_backtest(current)
    if stored:
        stored = {name: value for name, value in stored.items() if name != BASIS_FIELD}
        return {**stored, "cached": True, "state": "ready",
                "refreshing": snapshot["refreshing"], "error": snapshot["error"]}
    return {**shape, "cached": False, "state": snapshot["state"],
            "refreshing": snapshot["refreshing"], "error": snapshot["error"]}
