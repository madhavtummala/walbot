"""Tuning for Dippy DCA: the two sizing knobs, and the per-symbol budgets it deploys.

Two kinds of configuration, both this algorithm's own. :class:`DippyConfig` is the ordinary
tuning dataclass every algorithm has. The *plan* -- what to buy and how much of it per month --
is the rest, and it needs its own reader because it is a nested structure rather than a list of
scalars, which is also why the Tune screen renders it through a purpose-built editor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...common.config_utils import as_float

#: Where a plan lives inside this algorithm's ordinary config section -- ``algorithms.<id>.plan``,
#: read and written through ``/api/algorithm-config`` like every other algorithm's knobs.

#: Hard ceiling on a per-symbol budget, in dollars per month per symbol.
MAX_ITEM_AMOUNT = 5_000.0

#: The plan carries what to buy and how much, and nothing else -- cadence and enablement live
#: on the deployment, not here.
BUCKETS = ("buy", "sell")


#: Window the dip is measured against: the highest close (lowest, for a sell) of the last
#: three months. Long enough that a correction registers, short enough that a fund still
#: recovering from last year's fall is not permanently "in a dip".
DIP_LOOKBACK_DAYS = 63

#: Window for a fund's own volatility, which sets the size of its normal swing. A year, so one
#: violent week moves it only a little.
VOLATILITY_DAYS = 252


@dataclass(frozen=True)
class DippyConfig:
    """Two knobs. Everything else is derived from each fund's own price history.

        dip  = drop from the 3-month high / that fund's normal 3-month swing
        buy  = this run's budget x (1 + dip_aggressiveness x dip^2), the extra paid from a reserve

    A sell bucket is the mirror: its sales are *deferred* into the reserve and released on a
    spike above the 3-month low, so the position stays invested longer rather than being sold
    ahead of plan.
    """

    #: How hard to lean into a dip once it is real. Squared, so ordinary wobbles barely register
    #: and a crash dominates: at 4, one normal swing below the high buys 5x the day's budget.
    dip_aggressiveness: float = 4.0
    #: Size of the reserve, in months of each symbol's own budget. It funds the dip buys and
    #: refills from the budget once the price is back near its high. Smaller leans toward bull
    #: markets (less money waiting); zero is plain DCA.
    reserve_months: float = 3.0

    @property
    def required_daily_bars(self) -> int:
        return VOLATILITY_DAYS + 30


# --------------------------------------------------------------------------------------
# The plan: per-symbol monthly budgets.
# --------------------------------------------------------------------------------------


def sanitize_plan(plan: dict[str, Any] | None, universe: set[str]) -> dict[str, Any]:
    """Normalize a plan and keep only symbols present in the configured universe.

    An absent or empty plan sanitizes to empty buckets -- never a built-in default basket, which
    would let clearing the board silently leave the algorithm still buying.
    """
    sanitized: dict[str, Any] = {}

    for bucket in BUCKETS:
        raw_items = ((plan or {}).get(bucket) or {}).get("items") or []
        seen: set[str] = set()
        items: list[dict[str, Any]] = []
        for item in raw_items:
            symbol = str(item.get("symbol", "")).strip().upper()
            if not symbol or symbol not in universe or symbol in seen:
                continue
            seen.add(symbol)
            items.append({
                "symbol": symbol,
                "amount": min(as_float(item.get("amount"), default=0.0), MAX_ITEM_AMOUNT),
            })
        sanitized[bucket] = {"amount": sum(item["amount"] for item in items), "items": items}

    return sanitized


def unknown_plan_symbols(plan: dict[str, Any], universe: set[str]) -> list[str]:
    """Plan symbols that are not in the tradable universe.

    :func:`sanitize_plan` drops them, so without this a typo in a bucket is invisible: the row
    simply never appears and the money is silently never spent.
    """
    unknown: list[str] = []
    for bucket in BUCKETS:
        for item in (plan.get(bucket) or {}).get("items", []) or []:
            symbol = str(item.get("symbol", "")).strip().upper()
            if symbol and symbol not in universe and symbol not in unknown:
                unknown.append(symbol)
    return unknown


def plan_budgets(plan: dict[str, Any]) -> dict[str, float]:
    """Monthly dollar budget per symbol, signed: buy items positive, sell items negative."""
    budgets: dict[str, float] = {}
    for bucket in BUCKETS:
        sign = 1.0 if bucket == "buy" else -1.0
        for item in (plan.get(bucket) or {}).get("items", []) or []:
            symbol = str(item.get("symbol", "")).strip().upper()
            if not symbol:
                continue
            budgets[symbol] = budgets.get(symbol, 0.0) + (sign * abs(as_float(item.get("amount"))))
    return budgets
