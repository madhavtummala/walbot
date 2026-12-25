from __future__ import annotations

import pandas as pd
import pytest

from src.api import api_payloads as api_payloads
from src.core import market_context, runner
from src.algorithms.dippy_dca import algorithm as dca_algorithm
from src.algorithms.dippy_dca.config import DippyConfig
from src.core.config import Config
from src.api.payloads import algorithms as algorithms_module
from src.api.payloads import backtest as backtest_module
from src.execution import replay as replay_module
from src.data.state_store import ephemeral_state
from src.api.api_payloads import (
    backtest_payload,
    controls_payload,
    status_payload,
    strategy_signals_payload,
    universe_payload,
)


def _strategy_bars(prices: list[float]) -> pd.DataFrame:
    dates = pd.date_range("2024-01-02", periods=len(prices), freq="B", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": prices,
            "high": [price * 1.01 for price in prices],
            "low": [price * 0.99 for price in prices],
            "close": [price * 1.002 for price in prices],
            "volume": [1_000_000 + index for index in range(len(prices))],
        }
    )


def _dated_bars(dates: list[str], price: float = 100.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(dates, utc=True),
            "open": [price for _date in dates],
            "high": [price * 1.01 for _date in dates],
            "low": [price * 0.99 for _date in dates],
            "close": [price for _date in dates],
            "volume": [1_000_000 for _date in dates],
        }
    )


def _fresh_bars(periods: int = 280, price: float = 100.0) -> pd.DataFrame:
    dates = pd.bdate_range(end=pd.Timestamp.now(tz="UTC").normalize(), periods=periods, tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": [price for _date in dates],
            "high": [price * 1.01 for _date in dates],
            "low": [price * 0.99 for _date in dates],
            "close": [price for _date in dates],
            "volume": [10_000 for _date in dates],
        }
    )



def _patch_payloads(monkeypatch, name, value):
    """Patch ``name`` on every payload module that resolves it.

    ``api_payloads`` is a facade now: the implementations live in ``src/api/payloads/`` and
    each module resolves its imports in its own namespace, so setting an attribute on the
    facade has no effect. Patching wherever the name actually exists keeps these tests stating
    an intent ("this dependency returns X") rather than a location.
    """
    import importlib
    import pkgutil

    import src.api.payloads as payloads_package

    patched = 0
    for info in pkgutil.iter_modules(payloads_package.__path__):
        module = importlib.import_module(f"src.api.payloads.{info.name}")
        if hasattr(module, name):
            monkeypatch.setattr(module, name, value)
            patched += 1
    assert patched, f"no payload module defines {name!r}"


def test_status_payload_redacts_secret_values() -> None:
    payload = status_payload()

    assert isinstance(payload["config"]["alpaca_api_key"], bool)
    assert isinstance(payload["config"]["alpaca_api_secret"], bool)


def test_universe_payload_returns_configured_rows() -> None:
    payload = universe_payload()

    assert payload["count"] > 0
    assert {"symbol", "name", "bucket", "tradable", "enabled"} <= set(payload["rows"][0])


def test_apply_universe_payload_writes_approved_subset(tmp_path, monkeypatch) -> None:
    tradables_csv = tmp_path / "tradables.csv"
    universe_yaml = tmp_path / "universe.yaml"
    tradables_csv.write_text(
        "Ticker,Name\nSPY,SPDR S&P 500 ETF Trust\nQQQ,Invesco QQQ Trust\nGLD,SPDR Gold Trust\n",
        encoding="utf-8",
    )
    universe_yaml.write_text(
        f"""
tradable_universe:
  master_list: {tradables_csv}
  symbols:
    - SPY
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("TRADING_CONFIG_FILE", str(universe_yaml))
    monkeypatch.delenv("TRADABLES_CSV", raising=False)

    payload = api_payloads.apply_universe_payload(
        {
            "rows": [
                {"symbol": "SPY", "bucket": "Broad US equity"},
                {"symbol": "QQQ", "bucket": "Large cap growth"},
                {"symbol": "GLD", "bucket": "Gold"},
            ]
        }
    )

    assert payload["saved"] is True
    assert [row["symbol"] for row in payload["universe"]["rows"]] == ["SPY", "QQQ", "GLD"]
    saved_yaml = (tmp_path / "universe.yaml").read_text(encoding="utf-8")
    assert "- SPY" in saved_yaml
    assert "- QQQ" in saved_yaml
    assert "- GLD" in saved_yaml


def test_apply_universe_payload_accepts_symbols_without_master_csv(tmp_path, monkeypatch) -> None:
    universe_yaml = tmp_path / "universe.yaml"
    universe_yaml.write_text(
        """
tradable_universe:
  master_list: missing_tradables.csv
  symbols:
    - SPY
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("TRADING_CONFIG_FILE", str(universe_yaml))
    monkeypatch.delenv("TRADABLES_CSV", raising=False)

    payload = api_payloads.apply_universe_payload({"symbols": ["AAA", "BBB", "CCC"]})

    assert [row["symbol"] for row in payload["universe"]["rows"]] == ["AAA", "BBB", "CCC"]


def test_recommend_universe_payload_scores_fresh_candidates(tmp_path, monkeypatch) -> None:
    tradables_csv = tmp_path / "tradables.csv"
    universe_yaml = tmp_path / "universe.yaml"
    tradables_csv.write_text(
        "Ticker,Name\nSPY,SPDR S&P 500 ETF Trust\nQQQ,Invesco QQQ Trust\nIBIT,iShares Bitcoin Trust\nGLD,SPDR Gold Trust\nTLT,iShares 20+ Year Treasury Bond ETF\n",
        encoding="utf-8",
    )
    universe_yaml.write_text(
        f"""
tradable_universe:
  master_list: {tradables_csv}
  symbols:
    - SPY
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("TRADING_CONFIG_FILE", str(universe_yaml))
    monkeypatch.delenv("TRADABLES_CSV", raising=False)
    _patch_payloads(monkeypatch, "create_data_client", lambda config: object())

    def fake_fetch_daily_bars(symbols, **kwargs):
        assert kwargs["force_refresh"] is True
        return {symbol: _fresh_bars(price=100.0 + index) for index, symbol in enumerate(symbols)}

    _patch_payloads(monkeypatch, "fetch_daily_bars", fake_fetch_daily_bars)

    payload = api_payloads.recommend_universe_payload({"max_symbols": 5, "refresh": True})

    assert [row["symbol"] for row in payload["rows"]] == ["SPY", "GLD", "TLT", "QQQ", "IBIT"]
    assert payload["eligible_count"] == 5


def test_a_plan_carries_only_what_to_buy_and_how_much() -> None:
    """Cadence lives on the algorithm class and the on/off switch is the deployment's, so a plan
    carrying either would be a second source of truth that nothing reads."""
    from src.algorithms.dippy_dca.config import sanitize_plan

    plan = sanitize_plan(
        {"enabled": True, "frequency": "1hr", "schedule_pattern": "0 9 * * 1-5",
         "buy": {"items": [{"symbol": "SPY", "amount": 40}]}, "sell": {"items": []}},
        [{"symbol": "SPY", "enabled": True}],
    )

    assert set(plan) == {"buy", "sell"}


def test_controls_payload_returns_persisted_choices() -> None:
    payload = controls_payload()

    assert "deployments" in payload["controls"]
    # No global default account: a deployment names its own, or it does not run.
    assert "trading_account_id" not in payload["controls"]
    assert {"algorithm"} <= set(payload["bot"])
    assert "dca" not in payload["bot"]


def test_save_controls_payload_does_not_wake_runtimes(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "walbot.yaml"
    config_path.write_text("algorithms: {}\n", encoding="utf-8")
    monkeypatch.setenv("TRADING_CONFIG_FILE", str(config_path))

    payload = api_payloads.save_controls_payload(
        {
            "controls": {
                "deployments": [
                    {"algorithm": "dippy_dca", "account_id": "local_paper", "enabled": True, "cron": ""}
                ]
            }
        }
    )

    saved = payload["controls"]["deployments"]
    assert [d["algorithm"] for d in saved] == ["dippy_dca"]
    assert saved[0]["enabled"] is True
    # Asserted on the module that owns the controls payload: ``api_payloads`` is a facade and
    # forwards only the names it exports, so a runtime handle would not be visible through it.
    from src.api.payloads import controls as controls_payloads

    assert not hasattr(controls_payloads.bot_runtime, "wake_algorithm")


def test_cache_only_backtest_does_not_compute_without_cached_rows(monkeypatch) -> None:
    def fail_compute(*_args, **_kwargs):
        raise AssertionError("cache-only request should not compute a backtest")

    _patch_payloads(monkeypatch, "universe_payload", lambda: {"rows": []})
    _patch_payloads(monkeypatch, "_load_backtest_cache", lambda: {"version": 2, "items": {}})
    _patch_payloads(monkeypatch, "_compute_backtest", fail_compute)

    payload = backtest_payload({"strategy": "rally_rotation", "period": "6m", "cache_only": True})

    assert payload["strategy"] == "rally_rotation"
    assert payload["period_label"] == "6M"
    assert payload["cached"] is False
    assert "error" in payload


def test_non_refresh_backtest_does_not_compute_without_cached_rows(monkeypatch) -> None:
    def fail_compute(*_args, **_kwargs):
        raise AssertionError("non-refresh request should not compute a backtest")

    _patch_payloads(monkeypatch, "universe_payload", lambda: {"rows": []})
    _patch_payloads(monkeypatch, "_load_backtest_cache", lambda: {"version": 4, "items": {}})
    _patch_payloads(monkeypatch, "_compute_backtest", fail_compute)

    payload = backtest_payload({"strategy": "rally_rotation", "period": "2m"})

    assert payload["strategy"] == "rally_rotation"
    assert payload["cached"] is False
    assert "error" in payload


def test_refresh_backtest_computes_with_market_data_refresh(monkeypatch, run_lazy_inline) -> None:
    calls = []

    def fake_compute(strategy, period, account_id=""):
        calls.append((strategy, period, account_id))
        return {
            "strategy": strategy,
            "period": period,
            "period_label": "6M",
            "cached": False,
            "rows": [{"timestamp": "2026-05-01", "equity": 10_000.0}],
        }

    _patch_payloads(monkeypatch, "universe_payload", lambda: {"rows": []})
    _patch_payloads(monkeypatch, "_load_backtest_cache", lambda: {"version": 4, "items": {}})
    _patch_payloads(monkeypatch, "_save_backtest_cache", lambda cache: None)
    _patch_payloads(monkeypatch, "_compute_backtest", fake_compute)

    # Inline, because ``refresh`` now schedules the replay instead of running it here: the
    # request answers "computing" at once so the chart can clear to its skeleton, and a
    # minutes-long replay never holds an HTTP request open.
    run_lazy_inline(backtest_module.BACKTESTS)
    payload = backtest_payload({"strategy": "trend_following", "period": "6m", "refresh": True})

    assert payload["strategy"] == "trend_following"
    assert payload["state"] == "computing"
    assert calls == [("trend_following", "6m", "")]


def test_backtest_response_explains_profit_loss_breakdown() -> None:
    history = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-01-01", tz="UTC"),
                "equity": 10_000.0,
                "cash": 9_000.0,
                "invested": 1_000.0,
                "positions": {"SPY": 1_000.0},
            },
            {
                "timestamp": pd.Timestamp("2026-01-02", tz="UTC"),
                "equity": 10_461.0,
                "cash": 1_250.0,
                "invested": 9_211.0,
                "positions": {"SPY": 7_000.0, "QQQ": 2_211.0},
            },
        ]
    ).set_index("timestamp")

    payload = api_payloads._backtest_response(
        history,
        strategy="none",
        label="None / DCA",
        period="6m",
        source="dca",
    )

    assert payload["ending_equity"] == 10_461.0
    assert payload["ending_cash"] == 1_250.0
    assert payload["ending_invested"] == 9_211.0
    assert payload["profit_loss"] == 461.0
    assert payload["sizing"]["cash_account_only"] is True
    assert payload["orders"]["capital_limit"] == 10_000.0
    assert payload["orders"]["max_capital_at_work"] == 9_211.0
    assert payload["rows"][-1]["positions"] == {"SPY": 7000.0, "QQQ": 2211.0}



def test_history_backtest_reads_configured_provider_order(monkeypatch) -> None:
    calls = []
    config = Config(intraday_market_data_provider_order=["schwab", "yfinance"])
    # Two sessions of 15-minute bars ending at the signal date, which covers the window asked
    # for below and so stops the walk before it reaches the all-providers read.
    covering = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-04-30 13:30", periods=53, freq="15min", tz="UTC"),
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 1000.0,
            "adjusted_close": 100.5,
        }
    )

    def fake_read_history(symbol, *, lookback_minutes, end, provider=None, **kwargs):
        calls.append((symbol, provider, lookback_minutes, end))
        return pd.DataFrame() if provider == "schwab" else covering

    monkeypatch.setattr(replay_module, "read_history", fake_read_history)

    coverage = replay_module.Coverage()
    as_of = pd.Timestamp("2026-05-01", tz="UTC")
    history = replay_module.HistoryCache(
        ["SPY"],
        [as_of],
        providers=api_payloads._configured_history_providers(config),
        lookback_minutes=780,
    )
    bars = history.bars_as_of(["SPY"], as_of, coverage)

    assert not bars["SPY"].empty
    # The provider walk happens once for the whole replay rather than once per date, but it
    # still walks the configured order, and a provider with nothing to say falls through to
    # the next. The trailing ``None`` reads across all providers, which is only reached
    # because this fixture cannot cover the whole replay span from one of them.
    assert [call[1] for call in calls] == ["schwab", "yfinance", None]
    # Falling back to a second provider still counts as covered.
    assert coverage.as_dict()["history_ratio"] == 1.0
    assert coverage.missing_symbols == set()



class _EmptyBook:
    """A brokerage holding nothing, for the read half of a signal view."""

    supports_fractional_shares = True

    def get_account_state(self) -> dict:
        return {"equity": 10_000.0, "cash": 10_000.0, "buying_power": 10_000.0}

    def get_positions(self) -> dict:
        return {}


def test_dca_view_states_its_planned_total(monkeypatch, run_lazy_inline) -> None:
    """What the plan commits to per month, not what happens to be deployable this minute.

    There is no Schedule row: cadence is set per deployment on the dashboard and every algorithm
    runs inside the trading session regardless, so restating it beside the signals only
    repeated the deployment the reader had just configured.
    """
    plan = {
        "buy": {"items": [{"symbol": "SPY", "amount": 250.0}]},
        "sell": {"items": []},
    }
    _patch_payloads(monkeypatch, "universe_payload", lambda: {"rows": [{"symbol": "SPY"}]})
    monkeypatch.setattr(dca_algorithm.DippyDCAAlgorithm, "budget_plan", lambda self, config: plan)
    monkeypatch.setattr(dca_algorithm.DippyDCAAlgorithm, "_unknown_symbols", lambda self: [])
    monkeypatch.setattr(market_context, "create_data_client", lambda config: object())
    # The view runs the algorithm, and a plan is sized against a real book -- so the read goes
    # through a brokerage even though nothing is placed.
    monkeypatch.setattr(runner, "resolve_brokerage", lambda config: _EmptyBook())

    # ``refresh`` because the view is cached now: a bare call is a cache probe, which reports a
    # miss rather than paying to run the algorithm. Only an explicit refresh computes.
    #
    # Inside ``ephemeral_state`` because the algorithm carries an accrued budget between runs.
    # Reading the live store made the headline depend on whatever this machine's account
    # happened to have accrued, which is a different answer on every developer's laptop.
    with ephemeral_state():
        # Two calls, because that is the contract: ``refresh`` drops the snapshot and schedules
        # the run, and the view is read back once it has landed. Inline so "once it has landed"
        # is deterministic here rather than a sleep.
        run_lazy_inline(algorithms_module.SIGNALS)
        strategy_signals_payload("dippy_dca", body={"refresh": True})
        payload = strategy_signals_payload("dippy_dca")

    rows = {row["symbol"]: row for row in payload["rows"]}
    # Asserted only as "the bucket says something": what it says with real bars is covered by
    # the headline tests in test_dca_accrual, and pinning an exact string here made this test
    # a hostage to price availability.
    assert rows["SPY"]["headline"]
    assert payload["summary"][0] == {"label": "Mode", "value": "DCA"}
    assert payload["summary"][1] == {"label": "Planned", "value": "$250/month"}
    assert "Schedule" not in {row["label"] for row in payload["summary"]}


def _deployment_controls(strategy: str, account_id: str) -> dict:
    return {
        "deployments": [
            {"algorithm": strategy, "account_id": account_id, "enabled": True, "cron": ""}
        ]
    }


def test_signal_view_is_computed_for_the_account_the_strategy_is_deployed_on(monkeypatch) -> None:
    """A DCA plan is per account, so which account the view reads is not a detail.

    The signal view used to build its config with no account at all, so it fell back to the
    default account while the dashboard's bubble board wrote the plan of the deployment's account.
    The two never showed the same plan, an edit appeared to do nothing, and -- because
    ``analyze`` persists accrual -- the preview wrote a ledger under the wrong account too.
    """
    from src.api import controls as controls_module
    from src.api.payloads import strategy_config

    captured: dict = {}

    def capturing_get_config(account_id=None, strategy_id=None):
        captured["account_id"] = account_id
        return Config(symbols=["SPY"], account_id=str(account_id or ""))

    monkeypatch.setattr(controls_module, "load_controls", lambda *a, **kw: _deployment_controls("dippy_dca", "local_paper"))
    monkeypatch.setattr(strategy_config, "get_config", capturing_get_config)

    assert strategy_config.config_for_strategy_view("dippy_dca").account_id == "local_paper"
    assert captured["account_id"] == "local_paper"

    # An explicit account still wins: the dashboard sends the one its own editor is writing.
    assert strategy_config.config_for_strategy_view("dippy_dca", "paper").account_id == "paper"


def test_signal_view_survives_a_deployment_naming_a_deleted_account(monkeypatch) -> None:
    """``sanitize_deployment`` never checks the account exists, so a deployment can outlive one.

    Refusing here would take the whole dashboard down for a stale deployment, so the view falls
    back to the default account. It reports which account it used, so the substitution is
    visible rather than silent.
    """
    from src.api import controls as controls_module
    from src.api.payloads import strategy_config
    from src.core.config import UnknownAccountError

    def strict_get_config(account_id=None, strategy_id=None):
        if account_id:
            raise UnknownAccountError(str(account_id), ["paper"])
        return Config(symbols=["SPY"], account_id="paper")

    monkeypatch.setattr(controls_module, "load_controls", lambda *a, **kw: _deployment_controls("dippy_dca", "deleted"))
    monkeypatch.setattr(strategy_config, "get_config", strict_get_config)

    assert strategy_config.config_for_strategy_view("dippy_dca").account_id == "paper"


def test_backtest_cache_key_separates_accounts(monkeypatch) -> None:
    """One DCA deployment viewed against two accounts has different plans, so different curves.

    Without the account in the basis they collided on one cache entry and whichever ran first
    answered for both -- and editing one account's plan did not invalidate the other's.
    """
    from src.api.payloads import strategy_config
    from src.api.payloads.backtest import _cache_key

    monkeypatch.setattr(
        strategy_config,
        "get_config",
        lambda account_id=None, strategy_id=None: Config(symbols=["SPY"], account_id=str(account_id or "")),
    )

    assert _cache_key("dippy_dca", "6m", "paper") != _cache_key("dippy_dca", "6m", "local_paper")
    assert _cache_key("dippy_dca", "6m", "paper") == _cache_key("dippy_dca", "6m", "paper")
    assert _cache_key("dippy_dca", "6m", "paper") != _cache_key("dippy_dca", "4m", "paper")


def _dca_backtest_history(monkeypatch, strategy, plan, *, price=100.0, equity=100_000.0):
    """Drive a DCA backtest through the same unified path the dashboard uses."""
    dates = pd.bdate_range(end=pd.Timestamp.now(tz="UTC").normalize(), periods=130)
    symbols = [item["symbol"] for item in plan["buy"]["items"]]
    bars = {symbol: _dated_bars([str(d.date()) for d in dates], price=price) for symbol in symbols}
    config = Config(symbols=symbols, cash_buffer=0.0, transaction_cost_bps=0.0,
                    backtest_starting_equity=equity)

    _patch_payloads(monkeypatch, "get_config", lambda *a, **kw: config)
    _patch_payloads(monkeypatch, "create_data_client", lambda config: object())
    _patch_payloads(monkeypatch, "fetch_daily_bars", lambda syms, **kw: {s: bars[s] for s in syms})
    monkeypatch.setattr(dca_algorithm.DippyDCAAlgorithm, "budget_plan", lambda self, config: plan)
    monkeypatch.setattr(dca_algorithm, "broker_supports_fractional_shares", lambda account_id: True)

    payload = api_payloads._compute_backtest(strategy, "6m")
    return pd.DataFrame(payload["rows"]).set_index("timestamp")


def test_dca_backtest_spend_rate_does_not_depend_on_cadence(monkeypatch) -> None:
    """Plan amounts are dollars per MONTH. Spending the full amount on every scheduled run
    would model (runs per month) x the plan, and would make a frequent cadence look better
    purely because it deployed more capital -- so the replay accrues like the live algorithm.
    """
    from src.algorithms.dippy_dca.algorithm import DippyDCAAlgorithm

    # Well above the one-share floor, so the two cadences genuinely diverge in how often they
    # can act rather than both being limited by share rounding.
    budget = 3_000.0
    plan = {"buy": {"items": [{"symbol": "AAA", "amount": budget}]}, "sell": {"items": []}}

    monkeypatch.setattr(DippyDCAAlgorithm, "cron", "0 11 * * 1")   # Mondays only
    weekly = _dca_backtest_history(monkeypatch, "dippy_dca", plan)
    monkeypatch.setattr(DippyDCAAlgorithm, "cron", "0 11 * * 1-5")  # every weekday
    daily = _dca_backtest_history(monkeypatch, "dippy_dca", plan)

    weekly_total = weekly["dca_contributions"].iloc[-1]
    daily_total = daily["dca_contributions"].iloc[-1]

    # The invariant itself: ~5x the runs deploys the same money. Asserted directly rather than
    # via each total's distance from the plan rate, because that formulation passes whenever
    # both happen to be wrong by the same amount.
    assert weekly_total == pytest.approx(daily_total, rel=0.15)

    # ~6 months x $3,000/month, plus at most the reserve, which dips may spend ahead of plan.
    # The reserve is a fixed sum rather than growing with the horizon, which is what keeps the
    # *rate* equal to the plan rate over a long enough run -- on a six-month replay it is still
    # a visible fraction of the total.
    six_months = 6.0 * budget
    reserve = DippyConfig().reserve_months * budget
    for total in (weekly_total, daily_total):
        assert 0.85 * six_months <= total <= six_months + reserve


def test_dca_backtest_only_trades_on_its_scheduled_weekdays(monkeypatch) -> None:
    """The replay gates on the same cron the runtime does, so a backtest cannot model a
    different cadence than the one that will actually trade."""
    from src.algorithms.dippy_dca.algorithm import DippyDCAAlgorithm

    plan = {"buy": {"items": [{"symbol": "AAA", "amount": 3_000.0}]}, "sell": {"items": []}}

    monkeypatch.setattr(DippyDCAAlgorithm, "cron", "0 11 * * 1")   # Mondays only
    history = _dca_backtest_history(monkeypatch, "dippy_dca", plan)
    traded = history[history["order_count"] > 0]

    assert not traded.empty
    assert set(pd.DatetimeIndex(traded.index).dayofweek) == {0}


def test_dca_backtest_never_spends_more_cash_than_it_has(monkeypatch) -> None:
    """A budget the account cannot fund is held back, not overdrawn."""
    plan = {"buy": {"items": [{"symbol": "AAA", "amount": 5_000.0}]}, "sell": {"items": []}}

    history = _dca_backtest_history(monkeypatch, "dippy_dca", plan, equity=1_000.0)

    assert (history["cash"] >= -0.01).all()
    assert history["dca_contributions"].iloc[-1] <= 1_000.0 + 0.01





def test_an_algorithm_declares_what_invalidates_its_cached_backtest() -> None:
    """Editing a DCA plan must invalidate that backtest, and nothing else must know why.

    The plan used to be passed down through three backtest signatures purely to reach the
    cache hash -- an argument the algorithm never received, existing only to change a string.
    """
    from src.algorithms.registry import get_algorithm_class
    from src.api.payloads.backtest import _cache_key
    from src.core.config import get_config

    dca = get_algorithm_class("dippy_dca").from_config(get_config(strategy_id="dippy_dca"))
    assert "plan" in dca.config_fingerprint(get_config(strategy_id="dippy_dca"))

    momentum = get_algorithm_class("rally_rotation").from_config(get_config(strategy_id="rally_rotation"))
    assert "plan" not in momentum.config_fingerprint(get_config(strategy_id="rally_rotation"))

    # Stable for the same inputs, and distinct per strategy and per period.
    assert _cache_key("rally_rotation", "6m") == _cache_key("rally_rotation", "6m")
    assert _cache_key("rally_rotation", "6m") != _cache_key("rally_rotation", "4m")
    assert _cache_key("rally_rotation", "6m") != _cache_key("dippy_dca", "6m")


def test_an_unknown_strategy_still_hashes_rather_than_raising() -> None:
    """Reporting a bad strategy id is the compute step's job, not the cache key's."""
    from src.api.payloads.backtest import _cache_key

    assert _cache_key("no_such_algorithm", "6m")


def test_an_algorithm_that_cannot_be_replayed_refuses_before_computing(monkeypatch) -> None:
    """A resting-order algorithm has nothing the paper book can simulate.

    The refusal has to happen before the replay runs, not as an exception out of it: the API
    would otherwise answer 500 and the dashboard would say only "backtest failed".
    """
    computed = []
    monkeypatch.setattr(
        backtest_module, "_compute_backtest",
        lambda *args, **kwargs: computed.append(args) or {},
    )

    payload = backtest_payload({"strategy": "options_maxxing", "period": "3m", "refresh": True})

    assert computed == []
    assert payload["supported"] is False
    assert "resting" in payload["error"]


def test_the_refusal_is_not_served_from_a_stale_cache(monkeypatch) -> None:
    """Asked before the cache, so a curve written before the flag existed cannot outlive it."""
    monkeypatch.setattr(
        backtest_module, "_load_backtest_cache",
        lambda: {"items": {backtest_module._cache_key("options_maxxing", "3m", ""): {
            "strategy": "options_maxxing", "total_return": 0.42,
        }}},
    )

    payload = backtest_payload({"strategy": "options_maxxing", "period": "3m"})

    assert payload["supported"] is False
    assert "total_return" not in payload


def test_a_replayable_algorithm_is_unaffected(monkeypatch) -> None:
    monkeypatch.setattr(backtest_module, "_load_backtest_cache", lambda: {"items": {}})

    payload = backtest_payload({"strategy": "rally_rotation", "period": "3m"})

    # Falls through to the ordinary "nothing replayed yet" answer rather than the refusal.
    # There is no "No cached ..." message any more: a visit *starts* the replay, so having
    # nothing to show is a state that is already resolving rather than an error to report.
    assert payload.get("supported") is not False
    assert payload["state"] == "computing"
    assert not payload["error"]


def test_every_broker_that_knows_its_opening_value_reports_a_day_pl() -> None:
    """Only Alpaca showed a day's move; the sidebar read "--" for everyone else.

    The figure was computed inside the Alpaca branch alone, so a broker that could answer the
    question was never asked it. Schwab carries the session's opening value in
    ``initialBalances.liquidationValue`` -- it was in the payload all along and simply never
    read.
    """
    from src.api.payloads.accounts import _brokerage_positions

    class Broker:
        def __init__(self, state): self._state = state
        def get_account_state(self): return self._state
        def get_position_details(self): return []

    import src.core.pipeline as pipeline

    class Cfg:
        account_id = "schwab2"

    knows = Broker({"equity": 9812.01, "cash": 0.0, "last_equity": 9866.91})
    original = pipeline.resolve_brokerage
    try:
        pipeline.resolve_brokerage = lambda config: knows
        out = _brokerage_positions(Cfg(), "schwab")
        assert out["day_pl"] == pytest.approx(-54.90, abs=0.01)
        assert out["day_pl_percent"] == pytest.approx(-54.90 / 9866.91, rel=1e-6)

        # A broker that cannot answer stays blank rather than claiming a 100% gain.
        pipeline.resolve_brokerage = lambda config: Broker({"equity": 101_676.46, "cash": 0.0})
        assert _brokerage_positions(Cfg(), "paper")["day_pl"] is None
    finally:
        pipeline.resolve_brokerage = original


def test_an_explicit_date_window_is_bounded_on_both_ends() -> None:
    period = "2022-01-03:2022-10-12"
    assert backtest_module._period_start(period) == pd.Timestamp("2022-01-03", tz="UTC")
    assert backtest_module._date_range(period)[1] == pd.Timestamp("2022-10-12", tz="UTC")
    assert backtest_module._period_label(period) == "2022-01-03 → 2022-10-12"
    # Deep enough to reach back to the start, since fetches count back from today.
    assert backtest_module._period_row_count(period) > 4 * 252
    assert backtest_module._date_range("2022-10-12:2022-01-03") is None


def test_a_reversed_date_window_is_refused_before_any_work() -> None:
    payload = backtest_payload({"strategy": "rally_rotation", "period": "2022-10-12:2022-01-03"})
    assert payload["error"] and not payload["cached"]


def test_a_saved_config_is_not_answered_with_the_view_computed_before_it(monkeypatch, run_lazy_inline) -> None:
    """The in-memory snapshot is keyed by strategy and account, which cannot see a save.

    Serving it anyway kept a saved Dippy DCA plan off the page for the whole TTL, through page
    reloads too, since the process is what holds it. A snapshot computed under another config
    has to be dropped and recomputed, never served.
    """
    saved = {"version": 1}
    monkeypatch.setattr(algorithms_module, "_signals_cache_key",
                        lambda strategy, account_id="", config=None: f"config-v{saved['version']}")
    monkeypatch.setattr(algorithms_module.SIGNALS, "_compute", lambda key: {
        "strategy": "dippy_dca", "rows": [], "summary": [],
        algorithms_module.BASIS_FIELD: f"config-v{saved['version']}",
        "computed_under": saved["version"],
    })
    run_lazy_inline(algorithms_module.SIGNALS)

    with ephemeral_state():
        strategy_signals_payload("dippy_dca", body={"refresh": True})
        assert strategy_signals_payload("dippy_dca")["computed_under"] == 1

        saved["version"] = 2
        after_save = strategy_signals_payload("dippy_dca")
        assert after_save.get("computed_under") != 1, "served the view of the config before the save"

        latest = strategy_signals_payload("dippy_dca")
        assert latest["computed_under"] == 2
        assert algorithms_module.BASIS_FIELD not in latest, "the fingerprint is internal"


def test_a_saved_config_is_not_answered_with_the_curve_replayed_before_it(monkeypatch, run_lazy_inline) -> None:
    """The same hole as the signal view, with a six-hour TTL behind it."""
    from src.api.payloads.backtest import backtest_payload

    saved = {"version": 1}
    monkeypatch.setattr(backtest_module, "_unsupported_reason", lambda strategy: "")
    monkeypatch.setattr(backtest_module, "_cache_key",
                        lambda strategy, period, account_id="": f"config-v{saved['version']}")
    monkeypatch.setattr(backtest_module, "_compute_backtest",
                        lambda strategy, period, account_id="": {"replayed_under": saved["version"]})
    run_lazy_inline(backtest_module.BACKTESTS)

    with ephemeral_state():
        request = {"strategy": "dippy_dca", "period": "3m"}
        backtest_payload({**request, "refresh": True})
        assert backtest_payload(request)["replayed_under"] == 1

        saved["version"] = 2
        assert backtest_payload(request).get("replayed_under") != 1, "served the curve from before the save"
        latest = backtest_payload(request)
        assert latest["replayed_under"] == 2
        assert backtest_module.BASIS_FIELD not in latest


def test_a_backtest_runs_at_the_deployments_own_time_of_day(monkeypatch) -> None:
    """The time decides which prices a run could see, so moving it has to replay the curve."""
    from datetime import time

    deployed = {"cron": "45,55 15 * * 1-5"}
    monkeypatch.setattr(backtest_module, "load_controls", lambda: {})
    monkeypatch.setattr(backtest_module, "find_deployment", lambda controls, strategy: deployed)
    _patch_payloads(monkeypatch, "get_config", lambda *a, **kw: Config(symbols=["SPY"]))

    assert backtest_module._backtest_cron("rally_rotation").first_time() == time(15, 45)
    before = backtest_module._cache_key("rally_rotation", "3m")
    deployed["cron"] = "0 10 * * 1-5"
    assert backtest_module._cache_key("rally_rotation", "3m") != before
    # An agent-driven deployment has no clock, so the algorithm's own default answers.
    deployed["cron"] = ""
    assert backtest_module._backtest_cron("rally_rotation").first_time() == time(9, 30)
