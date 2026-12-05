"""What a Dippy DCA run decided about each bucket, and why.

Every amount here restates something ``plan`` already computed -- nothing is recalculated, so
the preview and the order it previews stay identical. The dip and the reserve are continuous,
so each is reported on its own line; only the genuinely hard conditions (no data, nothing held
to trim, an order too small to clear share rounding) are ever marked blocking.
"""

from __future__ import annotations

from typing import Any

from ...core.interfaces import (
    ACTION_BLOCKED,
    ACTION_ENTER,
    ACTION_IDLE,
    AlgorithmPlan,
    Check,
    SignalRow,
    SignalView,
)


def signal_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Turn one run's per-symbol working values into the published signal rows.

    Kept as plain dicts because ``plan.signals`` is data rather than presentation: the MCP
    agent reads it and a backtest records it. :func:`signal_view` is what shapes it for a deck.
    """
    return {row["symbol"]: _row(row) for row in rows}


def _row(row: dict[str, Any]) -> dict[str, Any]:
    state = row["state"]
    reading = row["reading"]
    buying = bool(row["buying"])
    size = float(row["size"])
    floor_dollars = float(row["floor_dollars"])
    return {
        # Spread first so the explicit keys below win.
        **reading.get("detail", {}),
        "signal": 1 if buying else -1,
        "side": "LONG" if buying else "SHORT",
        # The order size, signed -- what a reader actually ranks rows by.
        "score": (size if buying else -size),
        "close": row["price"] or None,
        "action": _action(row),
        "monthly_budget": row["monthly_budget"],
        "pending": round(state.pending, 2),
        "reserve": round(float(state.reserve or 0.0), 2),
        "reserve_capacity": round(float(row["reserve_capacity"]), 2),
        "boost": round(float(row["boost"]), 3),
        "min_executable": round(floor_dollars, 2),
        "next_order": round(size if buying else -size, 2),
        "notional": round((size if buying else -size) if row["deployed"] else 0.0, 2),
        "reason": _headline(row),
        "checks": _checks(row),
    }


def _action(row: dict[str, Any]) -> str:
    if row["deployed"]:
        return ACTION_ENTER
    # Nothing budgeted at all is idle; wanting to trade and being stopped is blocked.
    return ACTION_BLOCKED if row["monthly_budget"] else ACTION_IDLE


def _headline(row: dict[str, Any]) -> str:
    reading = row["reading"]
    size = abs(float(row["size"]))
    floor_dollars = float(row["floor_dollars"])
    buying = bool(row["buying"])

    if not reading["ok"]:
        return str(reading.get("reason") or "No price history")
    if row["deployed"]:
        return f"{'Buying' if buying else 'Selling'} ${size:.0f} -- {reading['reason'].lower()}"
    if not buying and float(row.get("held") or 0.0) <= 0.0:
        return "Nothing held to sell -- sells trim a position, they never short it"
    if size <= 0:
        return "Holding the sale back for a spike" if not buying else "Nothing due yet"
    if size < floor_dollars:
        # A whole-share floor means a small budget against an expensive name waits for the
        # pending balance to cover one share -- name the wait.
        budget = abs(float(row["monthly_budget"]))
        months = (floor_dollars - size) / budget if budget > 0 else 0.0
        wait = f", ~{months:.0f} months away" if not row["fractional"] and months >= 1 else ""
        return f"${size:.0f} due against a ${floor_dollars:.0f} share{wait}"
    # Reached only by a preview: ``plan`` deploys whenever the size clears the floor.
    return f"Ready to {'buy' if buying else 'sell'} ${size:.0f} on the next scheduled run"


def _checks(row: dict[str, Any]) -> list[dict[str, Any]]:
    """The dip and the reserve, then the hard conditions, in the order ``plan`` applies them."""
    reading = row["reading"]
    buying = bool(row["buying"])
    size = abs(float(row["size"]))
    floor_dollars = float(row["floor_dollars"])
    detail = reading.get("detail", {})
    reserve = float(row["state"].reserve or 0.0)
    capacity = float(row["reserve_capacity"])

    checks = []
    if reading["ok"]:
        if buying:
            value = f"{float(detail.get('below_high') or 0):.0%} off the 3-month high · {float(reading['dip']):.1f} swings"
        else:
            value = f"{float(detail.get('above_low') or 0):.0%} over the 3-month low · {float(reading['spike']):.1f} swings"
        checks.append(Check(
            label="Dip" if buying else "Spike",
            # A small dip is the model working, not a failure: it only changes the size.
            ok=True,
            value=f"{value} · {float(row['boost']):.1f}x",
            limit="",
            blocking=False,
        ))
    checks.append(Check(
        label="Reserve" if buying else "Deferred sales",
        # Never fails: an empty reserve means plain DCA until the price is back near its high.
        ok=True,
        value=f"${reserve:,.0f} of ${capacity:,.0f}",
        limit="",
        blocking=False,
    ))

    if not reading["ok"]:
        checks.append(Check(
            label="Priceable",
            ok=False,
            value=str(reading.get("reason") or "No price history"),
            limit="a few weeks of daily bars",
            blocking=True,
        ))
        return [check.__dict__ for check in checks]

    # A sell budget trims what is held, never opens a short -- so on the sell side the position
    # itself is a gate the buy side has no counterpart to.
    if not buying:
        held = float(row.get("held") or 0.0)
        checks.append(Check(
            label="Position to trim",
            ok=held > 0.0,
            value=f"{held:g} sh held" if held > 0 else "nothing held",
            limit="> 0 shares",
            blocking=held <= 0.0,
        ))
        if held <= 0.0:
            return [check.__dict__ for check in checks]

    if size > 0:
        whole_share = not row["fractional"] and float(row["price"]) > 0
        checks.append(Check(
            label="Clears share rounding",
            ok=size >= floor_dollars,
            value=f"${size:,.0f} order",
            limit=f"≥ ${floor_dollars:,.0f}" + (" (one share)" if whole_share else ""),
            blocking=size < floor_dollars,
        ))
    return [check.__dict__ for check in checks]


def signal_view(plan: AlgorithmPlan, *, unknown: list[str]) -> SignalView:
    """Render every configured bucket, whether or not the algorithm is running -- the deployment's
    switch controls placing orders, not whether the plan exists."""
    rows = [
        SignalRow(
            symbol=symbol,
            action=str(values["action"]),
            headline=str(values["reason"]),
            metrics=[
                {"label": "Budget", "value": _signed_dollars(values["monthly_budget"]) + "/mo"},
                {"label": "Upcoming", "value": _order_size(values)},
                {"label": "Reserve", "value": _reserve(values)},
                {"label": "Price", "value": _price(values)},
                # The reference the dip is measured from, so it can be checked against a chart.
                {"label": "3-mo high", "value": _high(values)},
            ],
            checks=[Check(**check) for check in values["checks"]],
        )
        for symbol, values in plan.signals.items()
    ]
    # No cross-sectional score to sort on -- buckets carry budgets, not scores.
    rows.sort(key=lambda row: (-sum(check.ok for check in row.checks), row.symbol))

    monthly_total = float(plan.metadata.get("monthly_total") or 0.0)
    summary = [
        {"label": "Mode", "value": str(plan.metadata.get("allocation_mode") or "DCA")},
        {"label": "Planned", "value": f"${monthly_total:,.0f}/month"},
        # One tile, not two. The count only means anything against the total it is drawn
        # from -- "2" answers nothing that "2/5" does not answer better.
        {"label": "Deploying", "value": f"{sum(1 for row in rows if row.action == ACTION_ENTER)}/{len(rows)}"},
        {"label": "Dip lean", "value": f"{plan.metadata.get('dip_aggressiveness')}"},
        {"label": "Reserve", "value": f"{plan.metadata.get('reserve_months')} months"},
    ]
    if unknown:
        summary.append({"label": "Not tradable", "value": ", ".join(unknown)})
    return SignalView(rows=rows, summary=summary)


def _signed_dollars(amount: float) -> str:
    """``-$60`` rather than ``$-60``: the sign belongs to the amount, not to the currency."""
    return f"-${abs(float(amount)):,.0f}" if float(amount) < 0 else f"${float(amount):,.0f}"


def _order_size(values: dict[str, Any]) -> str:
    size = float(values["next_order"])
    return _signed_dollars(size) if size else "--"


def _reserve(values: dict[str, Any]) -> str:
    """How much of the reserve is left -- dip money for a buy, sales held back for a sell."""
    capacity = float(values.get("reserve_capacity") or 0.0)
    if capacity <= 0:
        return "--"
    return f"${float(values.get('reserve') or 0.0):,.0f} / ${capacity:,.0f}"


def _high(values: dict[str, Any]) -> str:
    """The 3-month high the dip is measured from, and how far below it the price sits."""
    high = values.get("high")
    if not high:
        return "--"
    return f"${float(high):,.2f} ({-float(values.get('below_high') or 0.0):+.1%})"


def _price(values: dict[str, Any]) -> str:
    close = values.get("close")
    if not close:
        return "--"
    return f"${float(close):,.2f}"
