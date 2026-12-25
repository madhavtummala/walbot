"""Backtest by replaying an algorithm, rather than by reimplementing it.

Every algorithm already exposes the contract the live runner uses: ``plan`` decides from a
context, ``execute`` places and records. If ``plan`` is a pure function of its
``AlgorithmContext`` -- which is the whole point of ``AlgorithmRequirements`` -- then a
backtest is that same loop with the context built from history and the brokerage replaced by
a fill simulator.

``ephemeral_state`` wraps the loop, so the algorithm state a replay reads and writes lives in
a throwaway dict: a backtest must not read, let alone overwrite, the live account's memory.

This replaces two hand-written backtests that each reimplemented a strategy's scoring logic
and could silently drift from the algorithm they claimed to test. Adding an algorithm now
costs nothing here: declare its data needs in ``requirements()`` and it is backtestable.

History coverage is reported rather than assumed. The cache accumulates bars from live runs,
so depth grows over time, and a window it does not reach would otherwise score every symbol
near zero and look merely unprofitable instead of unsupported.
"""

from __future__ import annotations

import logging
from datetime import datetime, time
from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd

from ..brokerages.paper.brokerage import PaperBrokerage
from ..algorithms.base import BaseAlgorithm
from ..core.interfaces import MARKET_TZ, CashDividend, OrderRequest
from ..core.market_context import ContextSource, build_algorithm_context
from ..core.orders import round_shares
from ..data.bars import (
    TOTAL_RETURN_COLUMN,
    TRADING_MINUTES_PER_DAY,
    calendar_days_for,
    coverage_minutes,
    read_history,
)
from ..data.state_store import ephemeral_state

logger = logging.getLogger(__name__)


def dividend_schedule(
    symbols: list[str],
    trade_dates: list[pd.Timestamp],
    dividends: dict[str, list[CashDividend]] | None = None,
) -> dict[pd.Timestamp, list[tuple[str, CashDividend]]]:
    """Map each trade date to the distributions going ex on it.

    An ex-date that is not itself a trade date attaches to the next one, so a payment is never
    dropped merely because the replay steps on a coarser grid than the calendar.
    """
    if dividends is None:
        from ..data.dividends import read_dividends

        frame = read_dividends(symbols)
        dividends = {}
        for row in frame.to_dict(orient="records"):
            dividends.setdefault(str(row["symbol"]).upper(), []).append(
                CashDividend(
                    symbol=str(row["symbol"]).upper(),
                    ex_date=row["ex_date"],
                    amount=float(row["amount"]),
                    payable_date=row.get("payable_date"),
                    record_date=row.get("record_date"),
                    special=bool(row.get("special", False)),
                    source=str(row.get("source", "")),
                )
            )

    ordered = sorted(trade_dates)
    if not ordered:
        return {}
    out: dict[pd.Timestamp, list[tuple[str, CashDividend]]] = {}
    for symbol in symbols:
        for item in dividends.get(str(symbol).upper(), []):
            ex = pd.Timestamp(item.ex_date, tz="UTC")
            # A payment that went ex before the replay opened was earned by whoever held the
            # shares then, which was nobody here. Without this every historical distribution
            # piles onto the first trade date -- currently harmless only because the book
            # starts empty, and quietly wrong the moment it does not.
            if ex < ordered[0]:
                continue
            landing = [date for date in ordered if date >= ex]
            if not landing:
                continue
            out.setdefault(landing[0], []).append((str(symbol).upper(), item))
    return out


def _payable_on(
    ex_trade_date: pd.Timestamp,
    dividend: CashDividend,
    trade_dates: list[pd.Timestamp],
) -> pd.Timestamp:
    """The trade date the cash actually lands on, never earlier than the ex-date itself."""
    if dividend.payable_date is None:
        return ex_trade_date
    payable = pd.Timestamp(dividend.payable_date, tz="UTC")
    landing = [date for date in sorted(trade_dates) if date >= payable]
    # Past the end of the replay the payment still belongs to the holder, so it settles on the
    # final date rather than vanishing.
    return max(landing[0], ex_trade_date) if landing else max(trade_dates[-1], ex_trade_date)


@dataclass
class Coverage:
    """How much of what the algorithm asked for the cache could actually supply.

    Counted in minutes rather than symbols now that horizons are stated that way: a symbol
    the cache holds two sessions of, against a twelve-session horizon, is not "covered" in any
    useful sense, and the old per-symbol count called it so.
    """

    history_requested: int = 0
    history_supplied: int = 0
    missing_symbols: set[str] = field(default_factory=set)
    #: How each symbol was priced at each run, when the replay was given a run time.
    run_prices: dict[str, int] = field(default_factory=dict)

    @property
    def history_ratio(self) -> float:
        return min(self.history_supplied / self.history_requested, 1.0) if self.history_requested else 1.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "history_requested_minutes": self.history_requested,
            "history_supplied_minutes": self.history_supplied,
            "history_ratio": round(self.history_ratio, 4),
            "missing_symbols": sorted(self.missing_symbols),
            "run_prices": dict(self.run_prices),
            "complete": not self.missing_symbols and self.history_ratio >= 1.0,
        }


#: The regular session's close, and how near it a run has to be for the day's own closing bar
#: to stand in for the price it saw. Outside that the close is information from later in the day.
SESSION_CLOSE = time(16, 0)
NEAR_CLOSE_MINUTES = 30


def runs_near_close(run_time: time) -> bool:
    """Whether the day's closing bar is a fair stand-in for the price at ``run_time``."""
    close = SESSION_CLOSE.hour * 60 + SESSION_CLOSE.minute
    return close - (run_time.hour * 60 + run_time.minute) <= NEAR_CLOSE_MINUTES


@dataclass
class RunPrices:
    """What each symbol was worth when a daily algorithm ran on one date.

    ``seen`` holds only prices that had printed by the run: a cached intraday bar, or the day's
    close for a run beside it. A symbol absent from it had nothing newer than the previous
    session's close. ``fills`` prices every symbol, because an order still executes: the day's
    open stands in where ``seen`` has nothing.
    """

    seen: dict[str, float] = field(default_factory=dict)
    fills: dict[str, float] = field(default_factory=dict)


def run_prices_on(
    trade_date: pd.Timestamp,
    run_time: time,
    daily_history: dict[str, pd.DataFrame],
    intraday_prices: dict[str, pd.Series],
    coverage: Coverage,
) -> RunPrices:
    """Price every symbol as of ``run_time`` on ``trade_date``, from the best source cached."""
    prices = RunPrices()
    near_close = runs_near_close(run_time)
    # Daily bars are stamped at the close, which is the same calendar date in UTC.
    session = trade_date.date()
    for symbol, frame in daily_history.items():
        if trade_date not in frame.index:
            continue
        bar = frame.loc[trade_date]
        close = float(bar["close"])
        cached = intraday_prices.get(symbol)
        intraday = float(cached.get(session, 0.0)) if cached is not None else 0.0
        # A stored intraday bar is never restated, while a daily series is after a split. One
        # that sits well outside the day's own range is on a different basis, not a real price.
        low, high = float(bar.get("low", close)), float(bar.get("high", close))
        if intraday > 0 and low * 0.98 <= intraday <= high * 1.02:
            prices.seen[symbol] = prices.fills[symbol] = intraday
            source = "intraday"
        elif near_close:
            prices.seen[symbol] = prices.fills[symbol] = close
            source = "day_close"
        else:
            opened = float(bar.get("open", 0.0) or 0.0)
            prices.fills[symbol] = opened if opened > 0 else close
            source = "previous_close"
        coverage.run_prices[source] = coverage.run_prices.get(source, 0) + 1
    return prices


def _with_run_bar(
    sliced: dict[str, pd.DataFrame],
    history: dict[str, pd.DataFrame],
    trade_date: pd.Timestamp,
    seen: dict[str, float],
) -> dict[str, pd.DataFrame]:
    """Append the day so far as the newest daily bar, the way the live fetch appends its quote."""
    out = dict(sliced)
    for symbol, price in seen.items():
        frame = history[symbol]
        today = frame.loc[[trade_date]].reset_index()
        close = float(today["close"].iloc[0])
        if TOTAL_RETURN_COLUMN in today and close > 0:
            today[TOTAL_RETURN_COLUMN] = today[TOTAL_RETURN_COLUMN].astype(float) * (price / close)
        for column in ("open", "high", "low", "close"):
            today[column] = price
        today["volume"] = 0.0
        earlier = out.get(symbol)
        out[symbol] = today if earlier is None else pd.concat([earlier, today], ignore_index=True)
    return out


def _slice_daily(history: dict[str, pd.DataFrame], as_of: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Daily bars up to and including ``as_of``, with the index restored to a column.

    Algorithms read ``timestamp`` as a column, the way the live fetchers return it.
    """
    sliced: dict[str, pd.DataFrame] = {}
    for symbol, frame in history.items():
        window = frame.loc[:as_of]
        if not window.empty:
            sliced[symbol] = window.reset_index()
    return sliced


class HistoryCache:
    """Every symbol's cached bars, read once for the whole replay and sliced per date.

    Daily bars have always been loaded once and sliced -- see :func:`_slice_daily` -- but the
    intraday window was re-read from the store on every trade date, for every symbol, for every
    configured provider. A twelve-month backtest spent 97 of its 99 seconds on 21,000 database
    round trips, which put it past the dashboard's request timeout and surfaced as an aborted
    fetch rather than as anything explicable.

    The window one date needs is a sub-range of the window the whole replay needs, so a single
    read per symbol answers all of them. Slicing reproduces ``read_history``'s own window --
    ``[end - calendar_days_for(lookback), end]`` -- so a date sees exactly the rows it saw
    before, including the blend of fine bars recently and daily bars further back.
    """

    def __init__(
        self,
        symbols: list[str],
        trade_dates: list[pd.Timestamp],
        *,
        providers: list[str],
        lookback_minutes: int,
    ) -> None:
        self.lookback_minutes = lookback_minutes
        # ``None`` reads across every provider, which is the usual case; a named provider is
        # tried first so a deliberate preference wins when it can answer in full.
        self.providers: list[str | None] = [*providers, None]
        self.window_days = calendar_days_for(lookback_minutes) if lookback_minutes > 0 else 0
        self._frames: dict[tuple[str, str | None], tuple[pd.DataFrame, Any]] = {}
        if lookback_minutes <= 0 or not trade_dates:
            return

        ordered = sorted(trade_dates)
        end = ordered[-1] + pd.Timedelta(hours=20)
        # Enough to cover the replay itself plus the lookback behind its first date.
        span_days = (ordered[-1] - ordered[0]).days + self.window_days + 1
        span_minutes = int(span_days * TRADING_MINUTES_PER_DAY)

        for symbol in symbols:
            for provider in self.providers:
                try:
                    bars = read_history(symbol, lookback_minutes=span_minutes, end=end, provider=provider)
                except Exception as exc:
                    logger.warning("History cache read failed provider=%s symbol=%s: %s", provider, symbol, exc)
                    continue
                if bars.empty:
                    continue
                stamps = pd.DatetimeIndex(pd.to_datetime(bars["timestamp"], utc=True))
                self._frames[(symbol, provider)] = (bars, stamps)
                if coverage_minutes(bars) >= span_minutes:
                    # This provider reaches the whole replay, so it reaches every date inside
                    # it: there is nothing a later provider could add.
                    break

    def _window(self, symbol: str, provider: str | None, as_of: pd.Timestamp) -> pd.DataFrame:
        """The rows a read for ``as_of`` would have returned, without going to the store."""
        entry = self._frames.get((symbol, provider))
        if entry is None:
            return pd.DataFrame()
        bars, stamps = entry
        end = as_of + pd.Timedelta(hours=20)
        floor = end - pd.Timedelta(days=self.window_days)
        # A tz-aware DatetimeIndex against tz-aware bounds: the comparison stays in pandas so
        # a provider frame carrying object-dtype timestamps cannot silently mismatch.
        left = int(stamps.searchsorted(floor, side="left"))
        right = int(stamps.searchsorted(end, side="right"))
        return bars.iloc[left:right] if right > left else pd.DataFrame()

    def bars_as_of(
        self, symbols: list[str], as_of: pd.Timestamp, coverage: Coverage
    ) -> dict[str, pd.DataFrame]:
        """Each symbol's history window ending at ``as_of``, measuring what it could supply."""
        bars_by_symbol: dict[str, pd.DataFrame] = {}
        for symbol in symbols:
            coverage.history_requested += self.lookback_minutes
            # Deepest wins, not first. Taking the first provider with *any* rows let a two-day
            # sliver from the preferred provider shadow months of history from another, and the
            # symbol then scored as flat with nothing in the output saying why.
            #
            # Each window is measured once and the number carried, rather than re-measuring the
            # incumbent on every comparison: measuring a window rebuilds its frame and its
            # market-minute axis, which made this bookkeeping cost more than the scoring it
            # feeds.
            best, best_covered = pd.DataFrame(), 0
            for provider in self.providers:
                window = self._window(symbol, provider, as_of)
                covered = coverage_minutes(window)
                if covered > best_covered:
                    best, best_covered = window, covered
                if best_covered >= self.lookback_minutes:
                    break
            if best.empty:
                coverage.missing_symbols.add(symbol)
                continue
            bars_by_symbol[symbol] = best
            coverage.history_supplied += min(best_covered, self.lookback_minutes)
        return bars_by_symbol

class ReplayContextSource(ContextSource):
    """Satisfies the same requirements from cached history, as of one past date.

    The counterpart to ``LiveContextSource``. It exists so the backtester stops assembling its
    own ``AlgorithmContext``: the shape of a context, and what each requirement means, is now
    decided in one place for both paths.

    Every method answers strictly as of ``as_of``. That is where the backtest's honesty lives
    -- daily bars are sliced at the signal date, prices are that date's closes, and the cache
    read ends there -- so a decision physically cannot see data it could not have had.
    """

    def __init__(
        self,
        as_of: pd.Timestamp,
        daily_history: dict[str, pd.DataFrame],
        *,
        history: HistoryCache,
        coverage: Coverage,
        intraday_history: dict[str, pd.DataFrame] | None = None,
        intraday_as_of: pd.Timestamp | None = None,
        run_date: pd.Timestamp | None = None,
        run_at: datetime | None = None,
        seen: dict[str, float] | None = None,
    ) -> None:
        self.as_of = as_of
        self.daily_history = daily_history
        self.history = history
        self.coverage = coverage
        self.intraday_history = intraday_history
        self.intraday_as_of = intraday_as_of
        #: The date and moment of the run, and the prices that had printed by then. Unset when
        #: the replay was given no run time, and the source then ends at ``as_of``.
        self.run_date = run_date
        self.run_at = run_at
        self.seen = seen or {}

    def timestamp(self) -> datetime:
        return self.run_at or self.as_of.to_pydatetime()

    def latest_prices(self, symbols: list[str], config) -> dict[str, float]:
        prices: dict[str, float] = {}
        # In intraday mode, prefer the intraday close at the exact timestamp.
        if self.intraday_history and self.intraday_as_of is not None:
            for symbol in symbols:
                frame = self.intraday_history.get(symbol)
                if frame is not None and self.intraday_as_of in frame.index:
                    prices[symbol] = float(frame.loc[self.intraday_as_of, "close"])
        # Fall back to daily closes for any symbol not priced intraday.
        for symbol in symbols:
            if symbol in prices:
                continue
            frame = self.daily_history.get(symbol)
            if frame is not None and self.as_of in frame.index:
                prices[symbol] = float(frame.loc[self.as_of, "close"])
        prices.update({s: p for s, p in self.seen.items() if s in symbols})
        return prices

    def daily_bars(self, symbols: list[str], requirements, config) -> dict[str, Any]:
        sliced = _slice_daily(self.daily_history, self.as_of)
        if self.run_date is None or not self.seen:
            return sliced
        return _with_run_bar(sliced, self.daily_history, self.run_date, self.seen)

    def intraday_bars(self, symbols: list[str], requirements, config) -> dict[str, Any]:
        return self.history.bars_as_of(sorted(self.daily_history), self.as_of, self.coverage)



def _open_in_cash_equivalent(
    book: PaperBrokerage, symbol: str, closes: dict[str, float], fractional: bool
) -> None:
    """Park the whole opening balance in ``symbol`` instead of holding it as raw cash.

    A funded account does not sit at 0% waiting to be invested -- the balance is in T-bills
    earning the bill rate until something needs it. Opening in cash therefore flatters nothing
    but understates income, and, more importantly, never exercises the liquidation a real
    rebalance has to perform to get at that money. Starting here measures both.
    """
    price = float(closes.get(symbol, 0.0) or 0.0)
    if price <= 0:
        logger.warning("No %s price on the first trade date; the book opens in cash instead", symbol)
        return
    cash = float(book.state.get("cash", 0.0))
    # The balance has to cover the spread as well as the shares. Sizing off the clean close
    # asks for exactly the cash on hand and then cannot pay to cross, so the order is refused
    # and the book opens in cash -- silently, and only when costs are switched on.
    payable = price * (1.0 + book.cost_bps / 10_000.0)
    # Truncated, never rounded: rounding a whole balance up asks for a fraction of a cent more
    # than the account holds, and the book refuses the order rather than overdraw.
    quantity = round_shares(cash / payable, supports_fractional_shares=fractional)
    if quantity <= 0:
        return
    book.submit_order(
        OrderRequest(symbol=symbol, action="buy", quantity=quantity, extra={"latest_price": price})
    )
    logger.info("Book opens in %s: %s shares at %.2f", symbol, quantity, price)


def replay(
    algorithm: BaseAlgorithm,
    config: Any,
    *,
    daily_history: dict[str, pd.DataFrame],
    trade_dates: list[pd.Timestamp],
    should_run,
    starting_equity: float,
    history_providers: list[str] | None = None,
    # Whole shares, matching the ``PaperBrokerage`` this replay executes through: the opening
    # buy is submitted straight to the book rather than sized through ``place_orders``, so it
    # has to obey the same rounding the brokerage declares.
    fractional: bool = False,
    dividends: dict[str, list[CashDividend]] | None = None,
    history: "HistoryCache | None" = None,
    open_in: str = "",
    cost_bps: float = 0.0,
    intraday_history: dict[str, pd.DataFrame] | None = None,
    intraday_minutes: int = 0,
    run_time: time | None = None,
    intraday_prices: dict[str, pd.Series] | None = None,
) -> tuple[pd.DataFrame, Coverage]:
    """Step ``algorithm`` through ``trade_dates``, trading once on each.

    When ``intraday_minutes > 0`` and ``intraday_history`` is provided, the replay generates
    intraday timestamps within each trading session (every ``intraday_minutes`` from 09:30 to
    16:00 ET) and uses them as trade dates instead of daily timestamps. This lets algorithms
    like options_maxxing that declare ``intraday_lookback_minutes > 0`` be backtested at their
    actual execution cadence.

    ``daily_history`` is keyed by symbol and indexed by timestamp. ``should_run(date)`` gates
    a date against the algorithm's ``Schedule``; a date that does not run still marks the
    portfolio to market, so the equity curve is continuous.

    ``run_time`` is the market time the algorithm runs at, and makes the replay see what a live
    run at that time sees: the newest price that had printed, appended as today's bar. That is
    ``intraday_prices`` (:func:`~src.data.bars.prices_at`, per symbol) where a bar is cached,
    the day's close for a run beside it, and otherwise nothing newer than the previous close.
    Orders fill at that same price, or at the day's open when there was none. See
    :class:`RunPrices`. It does not apply to a replay stepping intraday, which has its own clock.

    Without ``run_time``, signals are computed from bars up to the *previous* date and executed
    at this date's close, so no decision can see the price it trades at.

    ``history`` lets a caller replaying the same symbols over the same dates many times -- a
    parameter sweep -- read the bar store once for all of them instead of once per run. It is
    a pure cache of what the store holds, so sharing it cannot make two runs differ.

    ``cost_bps`` is the half-spread plus slippage charged on every fill, in basis points --
    a buy pays above the close, a sell receives below it. Zero by default, which is what this
    replay has always assumed; it is an argument rather than a constant because for a book
    turning over 100x its stake a year the number is worth more than the gross return, and
    "does the edge survive execution" should be asked as a curve rather than assumed.

    ``open_in`` names a symbol to park the opening balance in -- ``"SGOV"`` for an account
    whose idle cash really sits in T-bills. Its bars must be in ``daily_history``, or the book
    opens in cash as usual.
    """
    requirements = algorithm.requirements(config, {})
    coverage = Coverage()
    records: list[dict[str, Any]] = []

    # When intraday stepping is requested, derive intraday timestamps from the intraday bars.
    # Each symbol's intraday bar timestamps are unioned to get the master stepping grid.
    use_intraday = intraday_minutes > 0 and intraday_history and any(
        not frame.empty for frame in intraday_history.values()
    )
    if use_intraday:
        intraday_stamps: set[pd.Timestamp] = set()
        for frame in intraday_history.values():
            if not frame.empty:
                intraday_stamps.update(frame.index)
        trade_dates = sorted(intraday_stamps)
        if not trade_dates:
            use_intraday = False

    # One read per symbol for the whole replay, sliced per date below.
    history = history or HistoryCache(
        sorted(daily_history),
        trade_dates if not use_intraday else sorted(
            {ts.normalize() for ts in trade_dates}
        ),
        providers=history_providers or ["yfinance"],
        lookback_minutes=requirements.intraday_lookback_minutes,
    )

    schedule = dividend_schedule(sorted(daily_history), trade_dates, dividends)
    pending: list[tuple[pd.Timestamp, str, float]] = []
    dividend_income = 0.0
    contributed = 0.0
    allocation_mode = ""

    with ephemeral_state():
        book = PaperBrokerage(config)
        book.cost_bps = max(float(cost_bps or 0.0), 0.0)
        book.state.update({"cash": float(starting_equity), "positions": {}, "prices": {}})

        for index, trade_date in enumerate(trade_dates):
            # Intraday: use the intraday bar's close. Daily: use the daily bar's close.
            if use_intraday:
                closes = {}
                for symbol, frame in intraday_history.items():
                    if trade_date in frame.index:
                        closes[symbol] = float(frame.loc[trade_date, "close"])
                # Also pull daily closes for symbols not in intraday but held.
                for symbol, frame in daily_history.items():
                    day_stamp = trade_date.normalize()
                    if symbol not in closes and day_stamp in frame.index:
                        closes[symbol] = float(frame.loc[day_stamp, "close"])
            else:
                closes = {
                    symbol: float(frame.loc[trade_date, "close"])
                    for symbol, frame in daily_history.items()
                    if trade_date in frame.index
                }

            if index == 0 and open_in:
                _open_in_cash_equivalent(book, open_in.upper(), closes, fractional)
            positions = book.get_positions()

            for symbol, amount in schedule.get(trade_date, ()):
                held = positions.get(symbol, 0.0)
                if abs(held) > 1e-9:
                    pending.append((_payable_on(trade_date, amount, trade_dates), symbol, held * amount.amount))

            still_pending: list[tuple[pd.Timestamp, str, float]] = []
            paid_today = 0.0
            for payable, symbol, value in pending:
                if payable <= trade_date:
                    paid_today += value
                else:
                    still_pending.append((payable, symbol, value))
            pending = still_pending
            if paid_today:
                book.state["cash"] = float(book.state.get("cash", 0.0)) + paid_today
                dividend_income += paid_today

            running = index > 0 and should_run(trade_date)
            run: RunPrices | None = None
            if running and run_time is not None and not use_intraday:
                run = run_prices_on(trade_date, run_time, daily_history, intraday_prices or {}, coverage)
            fills = run.fills if run else closes

            # Sized against what the book was worth when the algorithm ran, not at the close.
            book.mark_prices(fills)
            account = book.get_account_state()
            equity = float(account["equity"])
            order_count = 0
            turnover = 0.0
            trades: dict[str, float] = {}
            # Alongside the notional rather than instead of it. Dollars are what the chart sizes
            # and totals against; shares are what a reader recognises -- "+1" against a $498 ETF
            # is a fact about the order, where "$498" could as easily be a price as a quantity.
            trade_shares: dict[str, float] = {}

            if running:
                signal_date = trade_dates[index - 1]
                context = build_algorithm_context(
                    config,
                    requirements,
                    algorithm_id=getattr(algorithm, "algorithm_id", ""),
                    positions={s: int(v) for s, v in positions.items()},
                    equity=equity,
                    # The source does the slicing, for both grids: it answers strictly as of
                    # ``signal_date`` and nothing here needs to pre-truncate anything.
                    source=ReplayContextSource(
                        signal_date,
                        daily_history,
                        history=history,
                        coverage=coverage,
                        intraday_history=intraday_history if use_intraday else None,
                        intraday_as_of=signal_date if use_intraday else None,
                        run_date=trade_date if run else None,
                        run_at=(
                            datetime.combine(trade_date.date(), run_time, tzinfo=MARKET_TZ)
                            if run and run_time else None
                        ),
                        seen=run.seen if run else None,
                    ),
                )
                proposed = algorithm.plan(context)
                plan = replace(
                    proposed,
                    strategy=getattr(algorithm, "algorithm_id", ""),
                    # Priced off the replay's own fills, not the context's: the book is
                    # marked at these, and sizing against anything else would have the
                    # backtest trade at a price it never records.
                    latest_prices=fills,
                    as_of=context.timestamp,
                    intents=[i for i in proposed.intents if i.kind != "weight" or i.value],
                )
                allocation_mode = str(plan.metadata.get("allocation_mode", "") or allocation_mode)

                outcome = algorithm.execute(plan, config, book)
                filled = [o for o in outcome["order_results"] if o.get("status") == "submitted"]
                order_count = len(filled)
                for order in filled:
                    value = abs(float(order.get("quantity", 0.0)) * float(order.get("latest_price", 0.0)))
                    turnover += value
                    buying = str(order.get("action", "")).lower() == "buy"
                    if buying:
                        contributed += value
                    symbol = str(order.get("symbol", "") or "")
                    if symbol:
                        shares = abs(float(order.get("quantity", 0.0) or 0.0))
                        trades[symbol] = trades.get(symbol, 0.0) + (value if buying else -value)
                        trade_shares[symbol] = trade_shares.get(symbol, 0.0) + (shares if buying else -shares)

            # Every date is recorded at its close, whether or not anything ran before it.
            book.mark_prices(closes)
            account = book.get_account_state()

            positions = book.get_positions()
            records.append(
                {
                    "timestamp": trade_date,
                    "equity": float(account["equity"]),
                    "cash": float(account["cash"]),
                    "invested": float(account["equity"]) - float(account["cash"]),
                    "positions": {s: positions.get(s, 0.0) * p for s, p in closes.items()
                                  if abs(positions.get(s, 0.0) * p) > 0.005},
                    "dca_contributions": contributed,
                    "dividend_income": dividend_income,
                    "dividends_paid": paid_today,
                    "turnover": turnover,
                    "trades": trades,
                    "trade_shares": trade_shares,
                    "order_count": order_count,
                    "allocation_mode": allocation_mode,
                }
            )

    if coverage.missing_symbols:
        logger.warning(
            "Backtest history coverage %.0f%%; no cached bars for %s",
            coverage.history_ratio * 100,
            ", ".join(sorted(coverage.missing_symbols)),
        )
    return pd.DataFrame(records).set_index("timestamp").sort_index(), coverage
