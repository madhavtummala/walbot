"""Dippy DCA: dollar-cost average a monthly budget per symbol, leaning into dips from a reserve.

  dip   = (3-month high - price) / high, divided by that fund's normal 3-month swing
  buy   = this run's budget x (1 + dip_aggressiveness x dip^2), the extra drawn from a reserve

The reserve is ``reserve_months`` of each symbol's budget. It is spent on dips and refilled out
of the budget once the price is back near its high -- never during a dip, so a fund is not
under-bought at exactly the moment it is cheapest. Over any long run the spend rate is the
plan rate; the reserve only moves *when* the money goes in.

Why this shape, from the 2020-2026 replays behind it:

* Holding budget back to wait for dips loses to plain DCA -- markets rise more often than they
  fall, and money waiting in T-bills misses it. So nothing is ever held back from the plan;
  the reserve is extra money set aside once, and that is where dip buys come from.
* The squared dip ignores ordinary wobbles and leans hard into real drops without a threshold
  knob, and beat a thresholded straight line in nearly every episode tested.
* The dip is measured in each fund's *own* swing, so a 10% drop is a big dip for a broad index
  fund and a routine one for a volatile sector fund -- the per-fund calibration is built in.

A sell bucket is the mirror image: scheduled sales are deferred into the reserve (up to
``reserve_months`` of them) and released on a spike above the 3-month low, keeping the position
invested longer. Selling *ahead* on spikes was tested and loses.

Every amount in a plan means dollars per month, per symbol, accrued against elapsed wall-clock
time rather than divided by run count -- so cadence controls only the *opportunity* to act, and
a missed run self-corrects on the next one's longer interval.

Emits ``notional`` intents in ``incremental`` mode. Its memory depends on what actually
*filled*, which is why it overrides ``state_after``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ...common.config_utils import as_float, raw_plan
from ...common.timeutils import parse_iso_utc
from ...core.orders import FRACTIONAL_SHARE_PRECISION
from ...core.interfaces import (
    MODE_INCREMENTAL,
    AlgorithmContext,
    AlgorithmPlan,
    AlgorithmRequirements,
    Intent,
    SignalView,
)
from ..base import BaseAlgorithm
from .config import DIP_LOOKBACK_DAYS, VOLATILITY_DAYS, DippyConfig, plan_budgets, sanitize_plan
from .signals import signal_rows, signal_view

logger = logging.getLogger(__name__)

#: Average hours in a calendar month (365.25 * 24 / 12).
HOURS_IN_MONTH = 730.5

#: Ceiling on how much budget one gap between runs may accrue. Without it, a bot that was off
#: for half a year would come back and try to deploy half a year of budget in one session.
MAX_CATCHUP_MONTHS = 1.0

#: Fewest closes that will produce a volatility worth measuring a dip against. Demanding the
#: whole year would refuse to trade a recent listing, and every backtest shorter than a year.
MIN_HISTORY_BARS = 30

#: Dips (in swings) past which the measure stops growing. A move this far is more often a bad
#: split adjustment or a stale bar than a real opportunity; the reserve bounds the spend anyway.
MAX_DIP = 3.0

#: Below this many swings off the high the price counts as "back near its high", which is when
#: a spent reserve refills. Refilling during a dip would under-buy at the cheapest moment.
NEAR_HIGH = 0.25


# --------------------------------------------------------------------------------------
# Memory: what this algorithm carries between runs.
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SymbolState:
    """One symbol's balances, carried on the context and returned on the plan.

    ``pending`` is budget that is due but has not filled yet -- mostly the remainder share
    rounding left behind. ``reserve`` is the dip money for a buy (full when untouched) and the
    deferred sales for a sell (empty when untouched); ``None`` means never set.
    ``legacy_accrued`` carries the old single balance across the upgrade, once.
    """

    pending: float = 0.0
    reserve: float | None = None
    last_run_at: str = ""
    legacy_accrued: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "pending": round(self.pending, 6),
            "reserve": None if self.reserve is None else round(self.reserve, 6),
            "last_run_at": self.last_run_at,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> SymbolState:
        if not isinstance(raw, dict):
            return cls()
        if "pending" not in raw and "accrued" in raw:
            # The old model kept one signed balance: positive was unspent budget, negative was
            # spending already done ahead of plan. Resolved against the budget in ``plan``.
            return cls(last_run_at=str(raw.get("last_run_at") or ""), legacy_accrued=as_float(raw.get("accrued")))
        reserve = raw.get("reserve")
        return cls(
            pending=as_float(raw.get("pending")),
            reserve=None if reserve is None else as_float(reserve),
            last_run_at=str(raw.get("last_run_at") or ""),
        )


def state_from_context(state: Any) -> dict[str, SymbolState]:
    """Read the whole book of per-symbol balances off ``AlgorithmContext.state``."""
    if not isinstance(state, dict):
        return {}
    return {str(symbol).upper(): SymbolState.from_dict(value) for symbol, value in state.items()}


def state_to_context(book: dict[str, SymbolState]) -> dict[str, Any]:
    """The inverse, for the plan to carry back. Nothing here touches a store."""
    return {symbol: symbol_state.as_dict() for symbol, symbol_state in book.items()}


def accrue(state: SymbolState, monthly_budget: float, now: datetime) -> tuple[SymbolState, float]:
    """Advance ``state`` to ``now``: the clock, plus the budget earned since the last run.

    The first run only seeds the clock -- budget is never accrued retroactively.
    """
    previous = parse_iso_utc(state.last_run_at)
    state = replace(state, last_run_at=now.isoformat())
    if previous is None:
        return state, 0.0
    elapsed_hours = max((now - previous).total_seconds() / 3600.0, 0.0)
    elapsed_months = min(elapsed_hours / HOURS_IN_MONTH, MAX_CATCHUP_MONTHS)
    return state, abs(float(monthly_budget)) * elapsed_months


def resolve_reserve(state: SymbolState, monthly_budget: float, settings: DippyConfig) -> SymbolState:
    """Give a symbol that has never had a reserve its starting one.

    A buy starts full -- the reserve is money set aside up front, and the replays showed that
    building it out of the budget instead is just holding cash back, which loses to plain DCA.
    A sell starts with nothing deferred.

    State from the old model carries over: spending it already did ahead of plan is that same
    dip money already spent, so it comes out of the reserve (anything beyond the reserve is
    forgiven rather than repaid), and unspent budget stays due.
    """
    if state.reserve is not None:
        return state
    capacity = reserve_capacity(monthly_budget, settings)
    buying = monthly_budget >= 0
    legacy = state.legacy_accrued
    if legacy is None:
        return replace(state, reserve=capacity if buying else 0.0)
    pending = max(legacy, 0.0)
    reserve = min(max(capacity + min(legacy, 0.0), 0.0), capacity) if buying else 0.0
    return replace(state, pending=state.pending + pending, reserve=reserve, legacy_accrued=None)


def min_executable(price: float, supports_fractional_shares: bool) -> float:
    """Smallest trade that survives share rounding for this symbol on this brokerage.

    Arithmetic, not policy: derived from the rounding rule that would otherwise truncate a small
    order to nothing. On a whole-share brokerage that's one share.
    """
    price = max(float(price), 0.0)
    return price / 10**FRACTIONAL_SHARE_PRECISION if supports_fractional_shares else price


# --------------------------------------------------------------------------------------
# The dip, and what it does to the money.
# --------------------------------------------------------------------------------------


def evaluate_dip(bars: pd.DataFrame | None, price: float) -> dict[str, Any]:
    """How far ``price`` sits below its 3-month high and above its 3-month low, in swings.

    A swing is the fund's own normal move over the same three months -- its daily volatility
    over the last year, scaled to the window -- so the same number means the same thing for a
    broad index fund and a volatile sector one.
    """
    closes = pd.to_numeric(bars["close"], errors="coerce").dropna() if _has_closes(bars) else pd.Series(dtype=float)
    price = float(price or 0.0)
    if len(closes) < MIN_HISTORY_BARS or price <= 0:
        return {"ok": False, "reason": "No price history", "dip": 0.0, "spike": 0.0, "detail": {}}

    returns = closes.tail(VOLATILITY_DAYS + 1).apply(math.log).diff().dropna()
    swing = float(returns.std()) * math.sqrt(DIP_LOOKBACK_DAYS) if len(returns) > 1 else 0.0
    window = closes.tail(DIP_LOOKBACK_DAYS)
    high = max(float(window.max()), price)
    low = min(float(window.min()), price)
    below_high = (high - price) / high if high > 0 else 0.0
    above_low = (price - low) / low if low > 0 else 0.0
    if not math.isfinite(swing) or swing <= 0:
        # A price that never moves has no dips -- size at the plan rate rather than refuse.
        dip = spike = 0.0
    else:
        dip = min(below_high / swing, MAX_DIP)
        spike = min(above_low / swing, MAX_DIP)
    return {
        "ok": True,
        "reason": _dip_reason(dip, below_high),
        "dip": dip,
        "spike": spike,
        "detail": {
            "high": round(high, 4),
            "low": round(low, 4),
            "swing": round(swing, 4),
            "below_high": round(below_high, 4),
            "above_low": round(above_low, 4),
            "dip": round(dip, 3),
            "spike": round(spike, 3),
        },
    }


def _dip_reason(dip: float, below_high: float) -> str:
    if dip < NEAR_HIGH:
        return "Near its 3-month high"
    return f"{below_high:.0%} below its 3-month high ({dip:.1f} swings)"


def _has_closes(bars: pd.DataFrame | None) -> bool:
    return bars is not None and not bars.empty and "close" in bars


def reserve_capacity(monthly_budget: float, settings: DippyConfig) -> float:
    """The full reserve for one symbol, in dollars."""
    return abs(float(monthly_budget)) * max(float(settings.reserve_months), 0.0)


def boost(dip: float, settings: DippyConfig) -> float:
    """``1 + dip_aggressiveness x dip^2``: the multiple of the budget a full reserve buys at."""
    return 1.0 + max(float(settings.dip_aggressiveness), 0.0) * float(dip) ** 2


def allocate_buy(
    pending: float, reserve: float, accrual: float, dip: float, monthly_budget: float, settings: DippyConfig
) -> tuple[float, float]:
    """Route this run's accrual and the reserve: returns the new ``(pending, reserve)``.

    The dip extra is ``accrual x k x dip^2``, scaled by how full the reserve is so a long fall
    spends it gradually instead of emptying it on the first red day. Near the high, the budget
    tops the reserve back up in proportion to what is missing; in a dip it never does.
    """
    capacity = reserve_capacity(monthly_budget, settings)
    if capacity <= 0:
        # Reserve dialled to zero: whatever it still held is handed back to the plan gradually.
        release = min(max(reserve, 0.0), accrual)
        return pending + accrual + release, reserve - release

    fill = max(reserve, 0.0) / capacity
    refill = 0.0
    if dip < NEAR_HIGH:
        refill = accrual * (1.0 - fill)
        # A reserve above a lowered capacity drains by the same rule, a run at a time.
        refill = min(refill, capacity - reserve) if refill > 0 else max(refill, capacity - reserve)
    reserve += refill
    extra = min(accrual * (boost(dip, settings) - 1.0) * fill, max(reserve, 0.0))
    return pending + accrual - refill + extra, reserve - extra


def allocate_sell(
    pending: float, deferred: float, accrual: float, spike: float, monthly_budget: float, settings: DippyConfig
) -> tuple[float, float]:
    """The mirror for a sell bucket: returns the new ``(pending, deferred)``.

    Each run's sale is deferred; a spike releases ``accrual x k x spike^2`` of what is owed, and
    anything owed past the reserve's capacity is released regardless -- so sales run at most
    ``reserve_months`` behind plan and never ahead of it.
    """
    capacity = reserve_capacity(monthly_budget, settings)
    owed = max(deferred, 0.0) + accrual
    release = min(owed, accrual * (boost(spike, settings) - 1.0) + max(owed - capacity, 0.0))
    return pending + release, owed - release


def broker_supports_fractional_shares(account_id: str) -> bool:
    """Read the account's capability off the class, without instantiating (and authenticating) it.

    ``BaseBrokerage`` declares the attribute, so an unknown account falls back to whole shares
    -- the conservative reading -- rather than to a missing attribute.
    """
    from ...brokerages.base import BaseBrokerage
    from ...brokerages.registry import get_brokerage_class
    from ...core.config import get_account_broker_type

    try:
        broker_cls = get_brokerage_class(get_account_broker_type(account_id))
    except KeyError:
        return BaseBrokerage.supports_fractional_shares
    return broker_cls.supports_fractional_shares


class DippyDCAAlgorithm(BaseAlgorithm):
    """Accrue a monthly budget per symbol; buy more of it on dips, from a refilling reserve."""

    algorithm_id = "dippy_dca"
    tuning_class = DippyConfig

    #: The budgets are this algorithm's real configuration -- a list of dollar amounts per
    #: symbol is not a parameter form.
    tune_editor = "budgets"

    #: No floors of any kind. ``rebalance_threshold`` is a target-drift concept that would
    #: suppress a small DCA buy exactly as planned; a dollar minimum is no better, since the
    #: only reason an order can't send is share rounding, which :func:`min_executable` derives
    #: directly rather than from a number someone has to pick.
    min_trade_dollars = 0.0
    rebalance_threshold = 0.0

    #: One run a day. The time of day was tested and does not matter -- the average price at
    #: 11:00 and at 15:45 differed by a few basis points over the last year.
    cron = "0 11 * * 1-5"

    def budget_plan(self, config: Any) -> dict[str, Any]:
        """The per-symbol monthly budgets, filtered to what is actually tradable."""
        from ...data.universe import tradable_symbols

        return sanitize_plan(raw_plan(config, self.algorithm_id), tradable_symbols(config))

    def config_fingerprint(self, config: Any) -> dict[str, Any]:
        """The plan is this algorithm's real configuration, so it belongs in the fingerprint --
        editing a bucket amount changes every future decision."""
        return {**super().config_fingerprint(config), "plan": self.budget_plan(config)}

    def requirements(self, config: Any, current_positions: dict[str, int]) -> AlgorithmRequirements:
        settings = self.tuning(config)
        return AlgorithmRequirements(
            price_symbols=sorted(plan_budgets(self.budget_plan(config))),
            daily_lookback_days=settings.required_daily_bars,
            needs_state=True,  # The pending budget and the reserve, per symbol.
        )

    def plan(self, context: AlgorithmContext) -> AlgorithmPlan:
        """Accrue each symbol's budget, route it through the reserve, and order what is due.

        Accrual is a pure function of elapsed time, so running this twice in quick succession
        accrues the same total as running it once.
        """
        config = context.config
        settings = self.tuning(config)
        budgets = plan_budgets(self.budget_plan(config))
        fractional = broker_supports_fractional_shares(getattr(config, "account_id", "") or "")

        # A naive timestamp is read as UTC, not the wall clock -- else a replay accrues a whole
        # backtest's budget against the moment it was run.
        now = context.timestamp if context.timestamp.tzinfo else context.timestamp.replace(tzinfo=timezone.utc)

        book = state_from_context(context.state)
        intents: list[Intent] = []
        rows: list[dict[str, Any]] = []

        for symbol, monthly_budget in sorted(budgets.items()):
            if not monthly_budget:
                continue
            buying = monthly_budget > 0
            symbol_state = resolve_reserve(book.get(symbol, SymbolState()), monthly_budget, settings)
            symbol_state, accrual = accrue(symbol_state, monthly_budget, now)

            price = float(context.latest_prices.get(symbol, 0.0) or 0.0)
            floor_dollars = min_executable(price, fractional)
            reading = evaluate_dip(context.daily_bars_by_symbol.get(symbol), price)
            pending, reserve = symbol_state.pending, float(symbol_state.reserve or 0.0)
            fill = reserve / reserve_capacity(monthly_budget, settings) if reserve_capacity(monthly_budget, settings) else 0.0

            if not reading["ok"]:
                # Nothing to measure against: the budget still comes due, the reserve waits.
                pending += accrual
            elif buying:
                pending, reserve = allocate_buy(pending, reserve, accrual, reading["dip"], monthly_budget, settings)
            else:
                pending, reserve = allocate_sell(pending, reserve, accrual, reading["spike"], monthly_budget, settings)
            symbol_state = replace(symbol_state, pending=pending, reserve=reserve)
            book[symbol] = symbol_state

            held = float(context.positions.get(symbol, 0.0))
            size = max(pending, 0.0) if buying else min(max(pending, 0.0), held * price)
            # Hard facts only: is there data to size against, does the order clear rounding.
            deploys = bool(reading["ok"]) and price > 0 and size >= floor_dollars and size > 0
            if deploys:
                intents.append(Intent(symbol=symbol, kind="notional", value=size if buying else -size))

            rows.append({
                "symbol": symbol,
                "buying": buying,
                "held": held,
                "price": price,
                "monthly_budget": monthly_budget,
                "state": symbol_state,
                "floor_dollars": floor_dollars,
                "reading": reading,
                "boost": boost(reading["dip"] if buying else reading["spike"], settings),
                "fill": fill,
                "reserve_capacity": reserve_capacity(monthly_budget, settings),
                "size": size,
                "deployed": deploys,
                "fractional": fractional,
            })

        return AlgorithmPlan(
            intents=intents,
            mode=MODE_INCREMENTAL,
            signals=signal_rows(rows),
            metadata={
                "allocation_mode": "DCA",
                "monthly_total": sum(abs(value) for value in budgets.values()),
                "dip_aggressiveness": settings.dip_aggressiveness,
                "reserve_months": settings.reserve_months,
            },
            state=state_to_context(book),
        )

    def signal_view(self, plan: AlgorithmPlan) -> SignalView:
        return signal_view(plan, unknown=self._unknown_symbols())

    def _unknown_symbols(self) -> list[str]:
        """Plan symbols sanitisation dropped -- otherwise a typo shows up as nothing at all."""
        from ...data.universe import tradable_symbols
        from .config import unknown_plan_symbols

        return unknown_plan_symbols(raw_plan(self.config, self.algorithm_id), tradable_symbols(self.config))

    def state_after(self, plan: AlgorithmPlan, outcome: dict[str, Any]) -> dict[str, Any]:
        """Draw down the pending budget by what actually reached the market.

        Deducting the *filled* notional rather than the intent keeps the remainder (the part
        that rounded away below one share) pending for the next run rather than vanishing. A
        run that proposes but never submits therefore keeps its budget.
        """
        book = state_from_context(plan.state)
        for order in outcome.get("order_results") or []:
            if order.get("status") != "submitted":
                continue
            symbol = str(order.get("symbol", "")).upper()
            filled = abs(as_float(order.get("quantity"))) * as_float(order.get("latest_price"))
            if symbol not in book or filled <= 0:
                continue
            book[symbol] = replace(book[symbol], pending=book[symbol].pending - filled)
        return state_to_context(book)
