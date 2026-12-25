"""Making a broker's resting orders match what a run decided they should be.

Plain functions, not a base class: an algorithm whose output is an order book rather than a
target portfolio overrides ``execute`` and calls :func:`reconcile_orders` from there.

The broker is the source of truth, never our own memory -- every run reads the working orders
back before deciding anything, since a remembered book cannot survive a partial fill or a
manual cancellation. Reconciliation is idempotent, so a cron cadence can run it as often as it
likes. And order identity is a role (``DesiredOrder.key``), not a submission, so an order
re-priced repeatedly across a session stays one thing; broker order ids are recorded against
the key in algorithm state.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from ..core.interfaces import DesiredOrder
from ..core.orders import (
    FUNDING_EPSILON,
    SHARE_EPSILON,
    buy_cost,
    cash_after_open_buys,
    liquidation_legs,
    submit_planned_orders,
)

logger = logging.getLogger(__name__)

#: Where an algorithm records the broker order id standing behind each desired order's key.
ORDER_IDS_KEY = "order_ids"


def reconcile_orders(
    desired: List[DesiredOrder],
    brokerage: Any,
    recorded: Dict[str, str],
    *,
    persist: Any = None,
    order_window_days: int | None = None,
) -> Dict[str, Any]:
    """Cancel what is no longer wanted, then place or re-price the rest.

    ``recorded`` maps each desired order's key to the broker order id last known to stand
    behind it. Returns ``{"results", "order_ids", "working"}``; the caller persists
    ``order_ids`` and reports ``results``.

    Cancels run first so a replacement is never submitted alongside the order it replaces.

    ``persist`` is called with the id map after every change to it. An order that exists at the
    broker but not in our state is the one condition this system cannot recover from -- so the
    write cannot be batched behind work that can still fail. Without it, a broker error on the
    third leg discards the ids of the two already submitted, and the next run, reading empty
    state, submits the whole book a second time.

    The invariant every branch below keeps: **an id is dropped only once the broker has
    confirmed the order is gone.** A working-order listing is a snapshot that can be stale or
    partial, so "absent from the listing" is never on its own taken as "no longer exists".
    """
    try:
        # Unset leaves the bound to the brokerage: reading too short a window is what makes this
        # resubmit the book, so only a caller that knows what bounds its orders narrows it.
        working = brokerage.get_orders("WORKING", days=order_window_days)
    except NotImplementedError as exc:
        # Refusing here is the safe direction: proceeding would resubmit the whole desired book
        # every run, since nothing would ever look already-present.
        raise NotImplementedError(
            f"{type(brokerage).__name__} cannot list working orders, which order reconciliation "
            "requires. An algorithm that rests orders needs a brokerage that holds them, so it "
            "cannot be backtested against the paper book."
        ) from exc

    working_by_id = {str(o.get("order_id")): o for o in working if o.get("order_id")}
    results: List[Dict[str, Any]] = []
    wanted = {order.key: order for order in desired}
    # Seeded from what was already recorded rather than built up from scratch, so a key this
    # pass never resolves is carried forward instead of being forgotten. Forgetting an id
    # orphans a live order: nothing tracks it, so no later run can ever cancel it.
    order_ids: Dict[str, str] = {key: order_id for key, order_id in recorded.items() if order_id}

    # Buys live at the broker right now, so each new one is checked against what they leave.
    open_buys = {
        order_id: row for order_id, row in working_by_id.items()
        if str(row.get("action", "")).lower() == "buy"
    }
    cash: float | None = None

    def unaffordable(desired_order: DesiredOrder, replacing: str = "") -> str:
        """Why this buy would need margin, or ``""`` once cash covers it.

        Sells cash equivalents to make up a shortfall, so ``""`` can mean a sale just went out.
        """
        nonlocal cash
        request = desired_order.request
        if request.action.lower() != "buy":
            return ""
        if cash is None:
            cash = float(brokerage.get_account_state().get("cash") or 0.0)
        others = [row for order_id, row in open_buys.items() if order_id != replacing]
        available = cash_after_open_buys(cash, others)
        price = float(request.limit_price or request.stop_price or 0.0)
        cost = buy_cost(request.quantity, price, request.asset_type)
        if price > 0 and cost <= available + FUNDING_EPSILON:
            return ""
        reason = (
            f"Insufficient cash for {request.symbol}: ${cost:.2f} required, "
            f"${max(available, 0.0):.2f} available without margin"
        )
        if price <= 0:
            return reason
        sales, blocked = _sell_cash_equivalents(cost - available, brokerage, working)
        results.extend(sales)
        raised = sum(row["trade_dollars"] for row in sales if row["status"] == "submitted")
        cash += raised
        if raised + FUNDING_EPSILON >= cost - available:
            return ""
        return f"{reason}; {blocked}"

    def track(key: str, desired_order: DesiredOrder, replaced: str = "") -> None:
        """Count a buy that just went out against the ones after it."""
        order_id = order_ids.get(key, "")
        if replaced and replaced != order_id:
            open_buys.pop(replaced, None)
        request = desired_order.request
        if order_id and request.action.lower() == "buy":
            open_buys[order_id] = {
                "symbol": request.symbol, "action": "buy", "quantity": request.quantity,
                "limit_price": request.limit_price, "stop_price": request.stop_price,
                "asset_type": request.asset_type,
            }

    def commit() -> None:
        if persist is not None:
            persist(dict(order_ids))

    for key, order_id in list(recorded.items()):
        if key in wanted or not order_id:
            continue
        existing = working_by_id.get(order_id, {})
        # Cancelled even when the listing does not show it. ``cancel_order`` is contracted to
        # treat an already-gone order as a success, so the call is safe either way -- and it is
        # the only way to be sure a stale id is not still live at the broker.
        if not _cancel(brokerage, order_id, key):
            results.append(_result(
                key, "cancel_failed", order_id,
                symbol=str(existing.get("symbol", "")),
                action=str(existing.get("action", "")),
                status="unreconciled",
            ))
            continue
        order_ids.pop(key, None)
        open_buys.pop(order_id, None)
        commit()
        results.append(_result(
            key, "cancelled", order_id,
            symbol=str(existing.get("symbol", "")),
            action=str(existing.get("action", "")),
            quantity=float(existing.get("quantity", 0.0) or 0.0),
        ))

    for key, desired_order in wanted.items():
        existing_id = recorded.get(key, "")
        existing = working_by_id.get(existing_id) if existing_id else None
        if existing is None:
            if existing_id:
                # Recorded but not listed. Most often it filled or was cancelled, but a partial
                # listing looks identical -- and submitting beside an order that is still live
                # would leave two working orders for one role. Cancel first: a no-op if it is
                # genuinely gone, and the thing that prevents a duplicate if it is not.
                if not _cancel(brokerage, existing_id, key):
                    results.append(_result(
                        key, "cancel_failed", existing_id,
                        symbol=desired_order.request.symbol,
                        action=desired_order.request.action,
                        status="unreconciled",
                    ))
                    continue
                order_ids.pop(key, None)
                commit()
            reason = unaffordable(desired_order)
            if reason:
                results.append(_unfunded(key, desired_order, "", reason))
                continue
            results.append(_submit(key, desired_order, brokerage, order_ids))
            track(key, desired_order)
            commit()
        elif _needs_replacement(desired_order, existing):
            reason = unaffordable(desired_order, replacing=existing_id)
            if reason:
                # The resting order stays, at the price it was already placed at.
                results.append(_unfunded(key, desired_order, existing_id, reason))
                continue
            results.append(_replace(key, desired_order, existing_id, brokerage, order_ids))
            track(key, desired_order, replaced=existing_id)
            commit()
        else:
            order_ids[key] = existing_id
            results.append(_result(
                key, "unchanged", existing_id,
                symbol=desired_order.request.symbol,
                action=desired_order.request.action,
                quantity=float(desired_order.request.quantity),
            ))

    commit()
    return {"results": results, "order_ids": order_ids, "working": working}


def _cancel(brokerage: Any, order_id: str, key: str) -> bool:
    """Cancel ``order_id``, reporting whether the broker confirmed it is gone.

    ``False`` means the id must stay recorded: the order may still be live, and an id we stop
    tracking is one no later run can cancel. Not letting the exception escape matters as much --
    it would abandon the rest of the book mid-pass, which is how orders get orphaned.
    """
    try:
        brokerage.cancel_order(order_id)
        return True
    except Exception as exc:  # noqa: BLE001 - one stuck cancel must not end the pass
        logger.warning("Could not cancel %s (order %s): %s; keeping it recorded", key, order_id, exc)
        return False


def _sell_cash_equivalents(
    shortfall: float, brokerage: Any, working: List[Dict[str, Any]]
) -> tuple[List[Dict[str, Any]], str]:
    """Sell SGOV and the like to raise ``shortfall``. Returns ``(sale results, why it fell short)``.

    All or nothing: a sale that still leaves the bid unaffordable would only move money about.
    Sales are reported but never recorded as desired orders, so no later run cancels one.
    """
    holdings = brokerage.get_cash_equivalents()
    open_sells = [
        row for row in working
        if row.get("symbol") in holdings and str(row.get("action", "")).lower() == "sell"
    ]
    # A market sale from an earlier run is about to become cash. Selling again before it does
    # would raise the same money twice.
    if any(str(row.get("order_type", "")).lower() == "market" for row in open_sells):
        return [], "waiting for an earlier cash-equivalent sale to fill"
    # Shares behind any other open sell are spoken for, and may never turn into cash.
    for row in open_sells:
        held = holdings[row["symbol"]]
        unfilled = float(row.get("quantity") or 0.0) - float(row.get("filled_quantity") or 0.0)
        holdings[row["symbol"]] = {**held, "shares": max(held["shares"] - unfilled, 0.0)}

    legs = liquidation_legs(
        shortfall, holdings, [], bool(getattr(brokerage, "supports_fractional_shares", False))
    )
    if sum(float(leg["trade_dollars"]) for leg in legs) + FUNDING_EPSILON < shortfall:
        return [], "cash equivalents cannot cover the difference"
    sales = [
        {**row, "key": f"{row['symbol']}:funding", "reconciled": row["status"], "order_type": "market"}
        for row in submit_planned_orders(brokerage, legs)
        if float(row["quantity"]) > SHARE_EPSILON
    ]
    return sales, "a cash-equivalent sale was refused"


def _unfunded(key: str, desired: DesiredOrder, order_id: str, reason: str) -> Dict[str, Any]:
    """A buy held back because it would borrow. Reported like a rejection, so it is as visible."""
    logger.warning("Order %s not sent: %s", key, reason)
    return _result(
        key, "rejected", order_id, symbol=desired.request.symbol,
        action=desired.request.action, quantity=float(desired.request.quantity),
        status="rejected", reason=reason,
        limit_price=desired.request.limit_price, stop_price=desired.request.stop_price,
        order_type=desired.request.order_type,
    )


def _submit(key: str, desired: DesiredOrder, brokerage: Any, order_ids: Dict[str, str]) -> Dict[str, Any]:
    try:
        result = brokerage.submit_order(desired.request)
    except Exception as exc:
        # One rejected order must not abandon the rest of the book.
        logger.warning("Order %s rejected: %s", key, exc)
        # The price it asked for is reported on a rejection too. The success branch below
        # carries it and this one did not, so a refused order reached the journal as "1
        # requested" -- size and direction and nothing else, on exactly the row a reader opens
        # to work out why the broker said no. What it asked is the first thing they need.
        return _result(
            key, "rejected", "", symbol=desired.request.symbol,
            action=desired.request.action, quantity=float(desired.request.quantity),
            status="rejected", reason=str(exc),
            limit_price=desired.request.limit_price, stop_price=desired.request.stop_price,
            order_type=desired.request.order_type,
        )
    order_id = str(result.get("order_id", "") or "")
    if not order_id:
        # An accepted order we cannot name is worse than a rejected one: only the rejection is
        # recoverable. Recording "" would make the next run look up an empty id, find nothing,
        # and submit again -- every run, stacking live orders each time.
        logger.error(
            "Broker accepted %s (%s %s %s) without returning an order id; it cannot be tracked "
            "or cancelled and must be reconciled by hand",
            key, desired.request.action, desired.request.quantity, desired.request.symbol,
        )
        order_ids.pop(key, None)
        return _result(
            key, "untracked", "", symbol=desired.request.symbol,
            action=desired.request.action, quantity=float(desired.request.quantity),
            status="untracked", reason="broker returned no order id",
        )
    order_ids[key] = order_id
    logger.info(
        "Placed %s: %s %s %s @ %s",
        key, desired.request.action, desired.request.quantity,
        desired.request.symbol, desired.request.limit_price or "market",
    )
    return _result(
        key, "submitted", order_ids[key], symbol=desired.request.symbol,
        action=desired.request.action, quantity=float(desired.request.quantity),
        status="submitted", limit_price=desired.request.limit_price,
        stop_price=desired.request.stop_price, order_type=desired.request.order_type,
    )


def _replace(
    key: str, desired: DesiredOrder, order_id: str, brokerage: Any, order_ids: Dict[str, str]
) -> Dict[str, Any]:
    """Re-price in place; fall back to cancel-and-resubmit where the venue refuses.

    Replace is tried first because it is atomic -- the order is never absent from the book.
    Not every venue allows it in every order state (e.g. Alpaca while still ``accepted``), so
    the fallback cancels and resubmits, and records which route it took.
    """
    try:
        result = brokerage.replace_order(order_id, desired.request)
    except Exception as exc:
        logger.info("Order %s could not be re-priced in place (%s); resubmitting", key, exc)
        # Guarded: a cancel that fails for a reason other than "already gone" (a network error,
        # a broker outage) must not escape and abandon the rest of the book. The old order may
        # still be resting, so it keeps its id and this run leaves the price where it was --
        # a stale price being strictly better than an untracked order plus a duplicate.
        if not _cancel(brokerage, order_id, key):
            order_ids[key] = order_id
            return _result(
                key, "cancel_failed", order_id, symbol=desired.request.symbol,
                action=desired.request.action, quantity=float(desired.request.quantity),
                status="unreconciled", reason="could not re-price or cancel; order left as it was",
            )
        outcome = _submit(key, desired, brokerage, order_ids)
        if outcome.get("reconciled") == "submitted":
            return {**outcome, "reconciled": "resubmitted", "previous_order_id": order_id}
        # Both routes failed; the old order is confirmed cancelled, so there is nothing to record.
        order_ids.pop(key, None)
        return outcome
    order_ids[key] = str(result.get("order_id", order_id))
    return _result(
        key, "replaced", order_ids[key], symbol=desired.request.symbol,
        action=desired.request.action, quantity=float(desired.request.quantity),
        status="submitted", previous_order_id=order_id,
        limit_price=desired.request.limit_price, stop_price=desired.request.stop_price,
        order_type=desired.request.order_type,
    )


def _result(key: str, reconciled: str, order_id: str, **fields: Any) -> Dict[str, Any]:
    """One reconciliation outcome, in the shape the journal and logs already read.

    ``action`` stays the trade side (buy/sell); what the reconciler *did* is a separate axis
    and lives in ``reconciled``.
    """
    return {"key": key, "reconciled": reconciled, "order_id": order_id, **fields}


def _needs_replacement(desired: DesiredOrder, existing: Dict[str, Any]) -> bool:
    """Whether the working order differs from what is wanted by enough to re-price.

    Quantity, side and order type are exact; prices are compared against
    ``replace_tolerance`` since a wide-spread instrument shouldn't churn on a cent of drift.
    """
    request = desired.request
    if str(existing.get("action", "")).lower() != request.action.lower():
        return True
    if float(existing.get("quantity", 0.0)) != float(request.quantity):
        return True
    if str(existing.get("order_type", "")).lower() != request.order_type.lower():
        return True
    return _moved(request.limit_price, existing.get("limit_price"), desired.replace_tolerance) or _moved(
        request.stop_price, existing.get("stop_price"), desired.replace_tolerance
    )


def _moved(wanted: float | None, current: Any, tolerance: float) -> bool:
    """Whether a price differs by more than ``tolerance`` as a fraction of the wanted price."""
    if wanted is None:
        return False
    current_price = float(current or 0.0)
    if current_price <= 0:
        return True
    return abs(float(wanted) - current_price) > max(float(wanted) * max(tolerance, 0.0), 0.005)
