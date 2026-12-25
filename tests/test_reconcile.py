"""Reconciliation: making the broker's working orders match what a run decided.

The property under test throughout is idempotence. A reconciler that is not idempotent cannot be
driven by a cron -- running twice in a minute would double the book, and skipping an hour would
leave it wrong until someone noticed. Every test here is really asking "does asserting the same
desired state twice do nothing the second time".
"""

from __future__ import annotations

from typing import Any

import pytest

from src.algorithms.options_maxxing.algorithm import OptionsMaxxingAlgorithm
from src.algorithms.reconcile import ORDER_IDS_KEY
from src.core.interfaces import AlgorithmPlan, DesiredOrder, OrderRequest
from src.data.state_store import ephemeral_state


class FakeBrokerage:
    """A broker that remembers what is working, so reconciliation can be observed."""

    supports_options = True

    def __init__(self, working: list[dict[str, Any]] | None = None):
        self.working = list(working or [])
        self.submitted: list[OrderRequest] = []
        self.cancelled: list[str] = []
        self.replaced: list[tuple[str, OrderRequest]] = []
        self._next_id = 100
        self.cash = 100_000.0
        self.cash_equivalents: dict[str, dict[str, float]] = {}

    def get_cash_equivalents(self) -> dict[str, dict[str, float]]:
        return dict(self.cash_equivalents)

    def get_account_state(self) -> dict[str, Any]:
        # Buying power is deliberately huge: no bid may ever be justified by it.
        return {"equity": 100_000.0, "cash": self.cash, "buying_power": 1_000_000.0}

    def get_orders(self, status: str = "WORKING", *, days: int = 60) -> list[dict[str, Any]]:
        return list(self.working)

    def submit_order(self, request: OrderRequest) -> dict[str, Any]:
        self.submitted.append(request)
        self._next_id += 1
        return {"order_id": str(self._next_id), "status": "accepted", "symbol": request.symbol}

    def cancel_order(self, order_id: str) -> None:
        self.cancelled.append(str(order_id))
        self.working = [o for o in self.working if str(o.get("order_id")) != str(order_id)]

    def replace_order(self, order_id: str, request: OrderRequest) -> dict[str, Any]:
        self.replaced.append((str(order_id), request))
        self._next_id += 1
        return {"order_id": str(self._next_id), "status": "accepted", "symbol": request.symbol}


class Config:
    account_id = "test"


def bid(price: float = 1.15, quantity: int = 1) -> OrderRequest:
    return OrderRequest(
        symbol="QQQM  260220C00100000", action="buy", quantity=quantity,
        order_type="limit", limit_price=price, asset_type="option",
    )


def working_bid(order_id: str = "100", price: float = 1.15, quantity: int = 1) -> dict[str, Any]:
    return {
        "order_id": order_id, "symbol": "QQQM  260220C00100000", "action": "buy",
        "quantity": float(quantity), "order_type": "limit", "limit_price": price,
        "stop_price": 0.0, "status": "WORKING", "asset_type": "option",
    }


def run(brokerage: FakeBrokerage, orders, state=None) -> dict[str, Any]:
    """Drive reconciliation the way the algorithm does, so the tests exercise the real path."""
    plan = AlgorithmPlan(strategy="options_maxxing", desired_orders=list(orders), state=dict(state or {}))
    with ephemeral_state():
        return OptionsMaxxingAlgorithm({}).execute(plan, Config(), brokerage)


def test_a_wanted_order_that_does_not_exist_is_submitted() -> None:
    brokerage = FakeBrokerage()

    outcome = run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid())])

    assert len(brokerage.submitted) == 1
    assert outcome["state"][ORDER_IDS_KEY] == {"QQQM:entry": "101"}


def test_an_unchanged_order_is_left_alone() -> None:
    brokerage = FakeBrokerage([working_bid("100")])

    outcome = run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid(1.15))],
        state={ORDER_IDS_KEY: {"QQQM:entry": "100"}},
    )

    assert brokerage.submitted == [] and brokerage.replaced == [] and brokerage.cancelled == []
    assert outcome["order_results"][0]["reconciled"] == "unchanged"


def test_reconciling_twice_changes_nothing_the_second_time() -> None:
    """The property the whole 5-minute cadence rests on."""
    brokerage = FakeBrokerage()
    orders = [DesiredOrder(key="QQQM:entry", request=bid())]

    first = run(brokerage, orders)
    brokerage.working = [working_bid(first["state"][ORDER_IDS_KEY]["QQQM:entry"])]
    second = run(brokerage, orders, state=first["state"])

    assert len(brokerage.submitted) == 1
    assert second["order_results"][0]["reconciled"] == "unchanged"


def test_a_re_priced_order_is_replaced_not_duplicated() -> None:
    brokerage = FakeBrokerage([working_bid("100", price=1.15)])

    run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid(1.40))],
        state={ORDER_IDS_KEY: {"QQQM:entry": "100"}},
    )

    assert brokerage.replaced and not brokerage.submitted
    assert brokerage.replaced[0][1].limit_price == 1.40


def test_a_move_inside_the_tolerance_does_not_churn_the_book() -> None:
    brokerage = FakeBrokerage([working_bid("100", price=1.15)])

    run(brokerage,
        [DesiredOrder(key="QQQM:entry", request=bid(1.16), replace_tolerance=0.05)],
        state={ORDER_IDS_KEY: {"QQQM:entry": "100"}},
    )

    assert not brokerage.replaced


def test_an_order_no_longer_wanted_is_cancelled() -> None:
    brokerage = FakeBrokerage([working_bid("100")])

    run(brokerage, [], state={ORDER_IDS_KEY: {"QQQM:entry": "100"}})

    assert brokerage.cancelled == ["100"]


def test_a_quantity_change_always_replaces() -> None:
    brokerage = FakeBrokerage([working_bid("100", quantity=1)])

    run(brokerage,
        [DesiredOrder(key="QQQM:entry", request=bid(1.15, quantity=2), replace_tolerance=0.99)],
        state={ORDER_IDS_KEY: {"QQQM:entry": "100"}},
    )

    # Tolerance governs prices only: a different size is a different order, not a re-price.
    assert brokerage.replaced


def test_an_order_absent_from_the_working_set_is_cancelled_before_being_forgotten() -> None:
    """Recorded by us, absent from the broker's working set -- which has two causes that look
    identical from here: it filled, or the listing was stale or partial.

    So the id is not dropped on the strength of the listing alone. ``cancel_order`` is
    contracted to treat an already-gone order as a success, which makes the call free in the
    first case and the only thing that prevents a leak in the second: an id we stop tracking
    without confirming is an order no later run can ever cancel.
    """
    brokerage = FakeBrokerage([])

    outcome = run(brokerage, [], state={ORDER_IDS_KEY: {"QQQM:entry": "100"}})

    assert brokerage.cancelled == ["100"]
    # Confirmed gone, so now it is safe to forget.
    assert outcome["state"][ORDER_IDS_KEY] == {}


def test_an_id_whose_cancel_fails_stays_recorded() -> None:
    """The other half of the rule above: without a confirmation the id must survive the run,
    or the order it names becomes untrackable."""
    class Stuck(FakeBrokerage):
        def cancel_order(self, order_id):
            raise RuntimeError("broker unreachable")

    brokerage = Stuck([])
    outcome = run(brokerage, [], state={ORDER_IDS_KEY: {"QQQM:entry": "100"}})

    assert outcome["state"][ORDER_IDS_KEY] == {"QQQM:entry": "100"}
    assert outcome["order_results"][0]["reconciled"] == "cancel_failed"


def test_an_order_placed_before_a_mid_pass_failure_is_still_recorded() -> None:
    """An order that exists at the broker but not in our state is the one thing this system
    cannot recover from -- nothing tracks it, so nothing can ever cancel it.

    So ids are written as each order is placed rather than once the pass returns. Here the
    broker dies while listing orders for the *second* symbol's leg; the first symbol's entry is
    already live, and its id has to survive the exception that ends the run.
    """
    class DiesAfterOneSubmit(FakeBrokerage):
        def submit_order(self, request):
            if self.submitted:
                raise RuntimeError("broker unreachable")
            return super().submit_order(request)

    brokerage = DiesAfterOneSubmit()
    other = OrderRequest(
        symbol="SPY   260220C00500000", action="buy", quantity=1,
        order_type="limit", limit_price=2.0, asset_type="option",
    )
    outcome = run(brokerage, [
        DesiredOrder(key="QQQM:entry", request=bid()),
        DesiredOrder(key="SPY:entry", request=other),
    ])

    assert outcome["state"][ORDER_IDS_KEY] == {"QQQM:entry": "101"}
    # The second never reached the broker, so there is nothing to record for it.
    assert outcome["order_results"][1]["reconciled"] == "rejected"


def test_a_cold_start_with_untracked_working_orders_leaves_them_alone() -> None:
    # We have no memory of order 999, so it is not ours to cancel.
    brokerage = FakeBrokerage([working_bid("999")])

    run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid())], state={})

    assert brokerage.cancelled == []
    assert len(brokerage.submitted) == 1


def test_one_rejected_order_does_not_abandon_the_rest() -> None:
    class PartlyRefusing(FakeBrokerage):
        def submit_order(self, request):
            if request.order_type == "limit":
                raise RuntimeError("rejected by venue")
            return super().submit_order(request)

    brokerage = PartlyRefusing()
    stop = OrderRequest(
        symbol="QQQM  260220C00100000", action="sell", quantity=1,
        order_type="stop", stop_price=1.50, asset_type="option",
    )

    outcome = run(brokerage, [
        DesiredOrder(key="QQQM:entry", request=bid()),
        DesiredOrder(key="QQQM:stop", request=stop),
    ])

    actions = {result["key"]: result["reconciled"] for result in outcome["order_results"]}
    assert actions == {"QQQM:entry": "rejected", "QQQM:stop": "submitted"}


def test_a_venue_that_refuses_replace_still_re_prices() -> None:
    """Alpaca refuses to replace an order in ``accepted`` status.

    Without a fallback the bid would freeze at whatever price the first fire of the day set,
    which for a strategy whose entire mechanism is walking a resting bid in is total failure --
    and a silent one, since nothing errors.
    """
    class RefusingReplace(FakeBrokerage):
        def replace_order(self, order_id, request):
            raise RuntimeError("cannot replace order in accepted status")

    brokerage = RefusingReplace([working_bid("100", price=1.15)])

    outcome = run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid(1.40))],
        state={ORDER_IDS_KEY: {"QQQM:entry": "100"}},
    )

    assert brokerage.cancelled == ["100"]
    assert brokerage.submitted[0].limit_price == 1.40
    result = outcome["order_results"][0]
    # Says which route it took, because the two differ in whether a gap existed.
    assert result["reconciled"] == "resubmitted"
    assert result["previous_order_id"] == "100"
    assert outcome["state"][ORDER_IDS_KEY] == {"QQQM:entry": "101"}


def test_when_both_replace_and_resubmit_fail_no_dead_id_is_recorded() -> None:
    class RefusingBoth(FakeBrokerage):
        def replace_order(self, order_id, request):
            raise RuntimeError("cannot replace")

        def submit_order(self, request):
            raise RuntimeError("rejected by venue")

    brokerage = RefusingBoth([working_bid("100", price=1.15)])

    outcome = run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid(1.40))],
        state={ORDER_IDS_KEY: {"QQQM:entry": "100"}},
    )

    # The old order was cancelled on the way through, so keeping its id would have the next run
    # believe a dead order is still working -- and leave the desired order never placed.
    assert outcome["state"][ORDER_IDS_KEY] == {}
    assert outcome["order_results"][0]["reconciled"] == "rejected"


def test_state_is_persisted_even_when_nothing_was_placed() -> None:
    """The trap this class exists to avoid: memory that only survives a run that traded."""
    brokerage = FakeBrokerage()
    plan = AlgorithmPlan(strategy="options_maxxing", desired_orders=[], state={"symbols": {"QQQM": {"x": 1}}})

    with ephemeral_state() as store:
        OptionsMaxxingAlgorithm({}).execute(plan, Config(), brokerage)

    assert store["algorithm_state:options_maxxing:test"]["symbols"] == {"QQQM": {"x": 1}}


def test_a_brokerage_that_cannot_list_orders_is_refused_loudly() -> None:
    class Blind:
        def get_orders(self, status="WORKING", *, days=60):
            raise NotImplementedError("no order listing")

    # Proceeding would re-submit the whole book every run, since nothing would look present.
    with pytest.raises(NotImplementedError, match="reconciliation"):
        run(Blind(), [DesiredOrder(key="QQQM:entry", request=bid())])


def test_results_keep_the_trade_side_separate_from_the_reconciler_verb() -> None:
    """The order journal files ``action`` under ``side``, so it must stay buy/sell."""
    brokerage = FakeBrokerage([working_bid("100")])

    outcome = run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid(1.15))],
        state={ORDER_IDS_KEY: {"QQQM:entry": "100"}},
    )

    result = outcome["order_results"][0]
    assert result["action"] == "buy"
    assert result["reconciled"] == "unchanged"
    assert result["symbol"] == "QQQM  260220C00100000"


def test_a_cancelled_order_still_reports_what_it_was() -> None:
    brokerage = FakeBrokerage([working_bid("100")])

    outcome = run(brokerage, [], state={ORDER_IDS_KEY: {"QQQM:entry": "100"}})

    result = outcome["order_results"][0]
    assert (result["reconciled"], result["action"], result["symbol"]) == (
        "cancelled", "buy", "QQQM  260220C00100000"
    )


def test_a_rejected_order_still_reports_the_price_it_asked_for() -> None:
    """The success branch carried the limit and the rejection branch did not, so a refused
    order reached the journal as "1 requested" -- size and direction and nothing else, on
    exactly the row a reader opens to work out why the broker said no.
    """
    class Refusing(FakeBrokerage):
        def submit_order(self, request):
            raise RuntimeError("account not eligible to trade uncovered option contracts")

    outcome = run(Refusing([]), [DesiredOrder(key="QQQM:entry", request=bid(1.15))])

    rejected = outcome["order_results"][0]
    assert rejected["reconciled"] == "rejected"
    assert rejected["limit_price"] == 1.15
    assert rejected["order_type"] == "limit"
    assert "uncovered" in rejected["reason"]


def test_a_bid_that_cash_cannot_cover_is_not_sent() -> None:
    brokerage = FakeBrokerage()
    brokerage.cash = 100.0

    outcome = run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid(1.15))])

    assert brokerage.submitted == []
    assert outcome["order_results"][0]["status"] == "rejected"
    assert "without margin" in outcome["order_results"][0]["reason"]


def test_two_bids_cannot_share_the_same_cash() -> None:
    brokerage = FakeBrokerage()
    brokerage.cash = 200.0

    run(brokerage, [DesiredOrder(key="A:entry", request=bid(1.15)), DesiredOrder(key="B:entry", request=bid(1.15))])

    assert len(brokerage.submitted) == 1


def test_repricing_counts_the_new_cost_once_and_keeps_the_old_order_if_short() -> None:
    order = [DesiredOrder(key="QQQM:entry", request=bid(1.50))]
    state = {ORDER_IDS_KEY: {"QQQM:entry": "100"}}

    funded = FakeBrokerage([working_bid("100", 1.15)])
    funded.cash = 150.0
    run(funded, order, state)
    assert len(funded.replaced) == 1

    short = FakeBrokerage([working_bid("100", 1.15)])
    short.cash = 120.0
    outcome = run(short, order, state)
    assert (short.replaced, short.cancelled) == ([], [])
    assert outcome["state"][ORDER_IDS_KEY] == {"QQQM:entry": "100"}


def test_an_exit_is_sent_whatever_the_cash() -> None:
    brokerage = FakeBrokerage()
    brokerage.cash = -500.0
    sell = OrderRequest(
        symbol="QQQM  260220C00100000", action="sell", quantity=1,
        order_type="limit", limit_price=1.0, asset_type="option",
    )

    run(brokerage, [DesiredOrder(key="QQQM:exit", request=sell)])

    assert len(brokerage.submitted) == 1


def _sgov(shares: float) -> dict[str, dict[str, float]]:
    return {"SGOV": {"shares": shares, "price": 100.0, "value": shares * 100.0}}


def _sgov_sell(order_type: str, quantity: float) -> dict[str, Any]:
    return {
        "order_id": "7", "symbol": "SGOV", "action": "sell", "quantity": quantity,
        "order_type": order_type, "limit_price": 101.0 if order_type == "limit" else 0.0,
    }


def test_a_bid_short_of_cash_is_funded_by_selling_sgov_first() -> None:
    brokerage = FakeBrokerage()
    brokerage.cash = 50.0
    brokerage.cash_equivalents = _sgov(20)

    outcome = run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid(3.0))])

    sale, entry = brokerage.submitted
    assert (sale.symbol, sale.action, sale.quantity, sale.order_type) == ("SGOV", "sell", 3, "market")
    assert entry.action == "buy"
    assert [row["key"] for row in outcome["order_results"]] == ["SGOV:funding", "QQQM:entry"]
    # The sale is not a resting order this algorithm owns, so nothing may later cancel it.
    assert set(outcome["state"][ORDER_IDS_KEY]) == {"QQQM:entry"}


def test_what_one_sale_leaves_over_goes_toward_the_next_bid() -> None:
    brokerage = FakeBrokerage()
    brokerage.cash = 0.0
    brokerage.cash_equivalents = _sgov(20)

    run(brokerage, [DesiredOrder(key="A:entry", request=bid(1.50)), DesiredOrder(key="B:entry", request=bid(0.40))])

    # $200 raised for the $150 bid already covers the $40 one.
    assert [order.symbol for order in brokerage.submitted].count("SGOV") == 1
    assert len(brokerage.submitted) == 3


def test_an_unfilled_sgov_sale_is_waited_for_not_repeated() -> None:
    brokerage = FakeBrokerage([_sgov_sell("market", 3.0)])
    brokerage.cash = 0.0
    brokerage.cash_equivalents = _sgov(20)

    outcome = run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid(3.0))])

    assert brokerage.submitted == []
    assert "waiting" in outcome["order_results"][0]["reason"]


def test_nothing_is_sold_when_it_could_not_fund_the_bid() -> None:
    brokerage = FakeBrokerage([_sgov_sell("limit", 18.0)])
    brokerage.cash = 0.0
    brokerage.cash_equivalents = _sgov(20)

    # Two free shares: the other eighteen already sit behind a resting limit sell.
    run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid(3.0))])

    assert brokerage.submitted == []


@pytest.mark.parametrize("raises", [True, False])
def test_a_refused_sgov_sale_holds_the_bid_back(raises) -> None:
    class RefusingSales(FakeBrokerage):
        def submit_order(self, request):
            if request.action == "sell":
                if raises:
                    raise RuntimeError("halted")
                return {"order_id": "9", "status": "rejected"}
            return super().submit_order(request)

    brokerage = RefusingSales()
    brokerage.cash = 0.0
    brokerage.cash_equivalents = _sgov(20)

    outcome = run(brokerage, [DesiredOrder(key="QQQM:entry", request=bid(3.0))])

    assert brokerage.submitted == []
    assert [row["status"] for row in outcome["order_results"]] == ["rejected", "rejected"]
