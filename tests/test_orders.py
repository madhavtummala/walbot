from __future__ import annotations
from typing import Any

import pytest

from src.core import orders as orders, pipeline
from src.core.config import Config
from src.core.interfaces import AlgorithmRequirements, OrderRequest
from src.data.state_store import ephemeral_state


class FakeBrokerage:
    def __init__(self):
        self.submitted = []

    def submit_order(self, request: OrderRequest) -> dict[str, Any]:
        self.submitted.append((request.symbol, request.action, request.quantity))
        return {"order_id": "order-1"}

    def validate_short_sale_feasibility(
        self, symbol: str, quantity: int, target_shares: int, latest_price: float
    ) -> dict[str, Any]:
        return {"shortable": True, "reason": "ok"}


def _sync(brokerage, latest_prices, current_positions, target_weights, equity, **kwargs):
    """Plan then submit, the pairing ``pipeline.place_orders`` performs in production."""
    planned = orders.plan_position_orders(
        latest_prices,
        current_positions,
        target_weights,
        equity,
        supports_fractional_shares=getattr(brokerage, "supports_fractional_shares", False),
        **kwargs,
    )
    return orders.submit_planned_orders(brokerage, planned)


def test_sync_positions_sells_positions_missing_from_targets() -> None:
    brokerage = FakeBrokerage()
    result = _sync(
        brokerage,
        latest_prices={"SPY": 100.0},
        current_positions={"SPY": 3},
        target_weights={},
        equity=1_000.0,
        min_trade_dollars=1.0,
        rebalance_threshold=0.0,
    )

    assert brokerage.submitted == [("SPY", "sell", 3)]
    assert result[0]["action"] == "sell"
    assert result[0]["target_weight"] == 0.0


def test_sync_positions_submits_sells_before_buys() -> None:
    brokerage = FakeBrokerage()
    result = _sync(
        brokerage,
        latest_prices={"AAA": 100.0, "BBB": 100.0},
        current_positions={"AAA": 2},
        target_weights={"AAA": 0.0, "BBB": 0.5},
        equity=1_000.0,
        min_trade_dollars=1.0,
        rebalance_threshold=0.0,
    )

    assert brokerage.submitted == [("AAA", "sell", 2), ("BBB", "buy", 5)]
    assert [order["target_weight"] for order in result] == [0.0, 0.5]


def test_sync_positions_executes_negative_target_weight_as_short() -> None:
    brokerage = FakeBrokerage()
    result = _sync(
        brokerage,
        latest_prices={"AAA": 100.0},
        current_positions={},
        target_weights={"AAA": -0.5},
        equity=1_000.0,
        min_trade_dollars=1.0,
        rebalance_threshold=0.0,
    )

    assert brokerage.submitted == [("AAA", "sell", 5)]
    assert result[0]["target_weight"] == -0.5
    assert result[0]["target_shares"] == -5
    assert result[0]["position_intent"] == "sell_short"


def test_sync_positions_skips_infeasible_short_sale() -> None:
    brokerage = FakeBrokerage()
    brokerage.validate_short_sale_feasibility = lambda *a, **kw: {"shortable": False, "reason": "asset is not shortable"}

    result = _sync(
        brokerage,
        latest_prices={"AAA": 100.0},
        current_positions={},
        target_weights={"AAA": -0.5},
        equity=1_000.0,
        min_trade_dollars=1.0,
        rebalance_threshold=0.0,
    )

    assert brokerage.submitted == []
    assert result[0]["action"] == "skip"
    assert result[0]["approval_status"] == "short_sale_not_feasible"
    assert result[0]["reason"] == "asset is not shortable"


class FractionalBrokerage(FakeBrokerage):
    supports_fractional_shares = True


def test_plan_orders_size_whole_shares_by_default() -> None:
    planned = orders.plan_position_orders(
        latest_prices={"SPY": 140.0},
        current_positions={},
        target_weights={"SPY": 0.3},
        equity=10_000.0,
        min_trade_dollars=1.0,
        rebalance_threshold=0.0,
    )

    # 3000 / 140 = 21.428..., truncated to whole shares.
    assert planned[0]["quantity"] == 21
    assert isinstance(planned[0]["quantity"], int)


def test_plan_orders_size_fractional_shares_when_supported() -> None:
    planned = orders.plan_position_orders(
        latest_prices={"SPY": 140.0},
        current_positions={},
        target_weights={"SPY": 0.3},
        equity=10_000.0,
        min_trade_dollars=1.0,
        rebalance_threshold=0.0,
        supports_fractional_shares=True,
    )

    # 3000 / 140 = 21.428..., kept to 2dp and truncated so it never overshoots 3000 dollars.
    assert planned[0]["quantity"] == 21.42
    assert planned[0]["trade_dollars"] <= 3_000.0


def test_short_targets_stay_whole_shares_even_when_fractional_supported() -> None:
    planned = orders.plan_position_orders(
        latest_prices={"SPY": 140.0},
        current_positions={},
        target_weights={"SPY": -0.3},
        equity=10_000.0,
        min_trade_dollars=1.0,
        rebalance_threshold=0.0,
        supports_fractional_shares=True,
    )

    assert planned[0]["target_shares"] == -21
    assert float(planned[0]["quantity"]).is_integer()


def test_sync_positions_uses_brokerage_fractional_capability() -> None:
    brokerage = FractionalBrokerage()
    _sync(
        brokerage,
        latest_prices={"SPY": 140.0},
        current_positions={},
        target_weights={"SPY": 0.3},
        equity=10_000.0,
        min_trade_dollars=1.0,
        rebalance_threshold=0.0,
    )

    symbol, side, quantity = brokerage.submitted[0]
    assert (symbol, side) == ("SPY", "buy")
    assert not float(quantity).is_integer()


def test_sync_positions_closes_fractional_holding_exactly() -> None:
    brokerage = FractionalBrokerage()
    _sync(
        brokerage,
        latest_prices={"SPY": 100.0},
        current_positions={"SPY": 2.5},
        target_weights={},
        equity=1_000.0,
        min_trade_dollars=1.0,
        rebalance_threshold=0.0,
    )

    assert brokerage.submitted == [("SPY", "sell", 2.5)]


def test_a_position_worth_less_than_the_minimum_can_still_be_closed() -> None:
    """The trade floors suppress noise, and closing a position is never noise.

    A $30 holding can never move far enough to clear a $50 floor, so applying the floor to an
    exit stranded it permanently -- ``MODE_TARGET`` says the intent list *is* the portfolio, and
    the book would never reach it. Partial fills and splits produce these holdings routinely.
    """
    planned = orders.plan_share_orders(
        {"AAPL": 10.0}, {"AAPL": 3.0}, {"AAPL": 0.0}, 100_000.0,
        min_trade_dollars=50.0, rebalance_threshold=0.02,
    )

    assert [(o["symbol"], o["action"], o["quantity"]) for o in planned] == [("AAPL", "sell", 3.0)]


def test_a_small_trim_is_still_suppressed() -> None:
    """The other side of it: the floors still do their job on an adjustment that leaves the
    position open, which is the case they were written for."""
    planned = orders.plan_share_orders(
        {"AAPL": 10.0}, {"AAPL": 100.0}, {"AAPL": 98.0}, 100_000.0,
        min_trade_dollars=50.0, rebalance_threshold=0.02,
    )

    assert planned == []


class RejectingBrokerage(FakeBrokerage):
    """Rejects orders for ``reject_symbol``, the way Alpaca rejects shares held for an open order."""

    def __init__(self, reject_symbol: str):
        super().__init__()
        self.reject_symbol = reject_symbol

    def submit_order(self, request: OrderRequest) -> dict[str, Any]:
        if request.symbol == self.reject_symbol:
            raise RuntimeError("insufficient qty available for order")
        return super().submit_order(request)


def test_rejected_order_does_not_abort_the_rest_of_the_batch() -> None:
    brokerage = RejectingBrokerage("AAA")
    results = _sync(
        brokerage,
        latest_prices={"AAA": 100.0, "BBB": 100.0},
        current_positions={"AAA": 5, "BBB": 5},
        target_weights={},
        equity=1_000.0,
        min_trade_dollars=1.0,
        rebalance_threshold=0.0,
    )

    by_symbol = {row["symbol"]: row for row in results}
    assert by_symbol["AAA"]["status"] == "rejected"
    assert "insufficient qty" in by_symbol["AAA"]["reason"]
    assert by_symbol["BBB"]["status"] == "submitted"
    assert brokerage.submitted == [("BBB", "sell", 5)]


# --------------------------------------------------------------------------------------
# Order funding: fitting a planned batch to the money that will be there to pay for it.
# --------------------------------------------------------------------------------------


def _buy(symbol: str, quantity: float, price: float) -> dict:
    return {
        "symbol": symbol,
        "action": "buy",
        "quantity": quantity,
        "target_weight": 0.1,
        "target_shares": quantity,
        "current_shares": 0,
        "trade_dollars": quantity * price,
        "latest_price": price,
        "position_intent": "buy_to_open",
        "opens_short": False,
        "short_shares_after": 0,
    }


def _sell(symbol: str, quantity: float, price: float, opens_short: bool = False) -> dict:
    return {
        **_buy(symbol, quantity, price),
        "action": "sell",
        "target_shares": -quantity if opens_short else 0,
        "current_shares": 0 if opens_short else quantity,
        "position_intent": "sell_short" if opens_short else "sell_to_close",
        "opens_short": opens_short,
    }


def test_funding_leaves_an_affordable_batch_alone() -> None:
    planned = [_buy("SPY", 10, 100.0), _buy("QQQ", 5, 200.0)]

    fundable, unfunded, report = orders.fund_planned_orders(planned, available_cash=5_000.0)

    assert unfunded == []
    assert [order["quantity"] for order in fundable] == [10, 5]
    assert {order["funding_status"] for order in fundable} == {"full"}
    assert report["shortfall"] == 0.0


def test_funding_counts_sale_proceeds_toward_the_buys() -> None:
    """Sells are planned first precisely so their proceeds pay for the buys."""
    planned = [_sell("GLD", 10, 100.0), _buy("SPY", 10, 100.0)]

    fundable, unfunded, report = orders.fund_planned_orders(planned, available_cash=200.0)

    assert unfunded == []
    assert report["sale_proceeds"] == 1_000.0
    assert [order["quantity"] for order in fundable] == [10, 10]


def test_funding_ignores_short_sale_proceeds() -> None:
    """A short sale brings a margin requirement, not spendable cash."""
    planned = [_sell("GLD", 10, 100.0, opens_short=True), _buy("SPY", 10, 100.0)]

    fundable, _, report = orders.fund_planned_orders(planned, available_cash=200.0)

    assert report["sale_proceeds"] == 0.0
    # Only the $200 of buying power funds the buy, so it lands at 2 shares rather than 10.
    buy = [order for order in fundable if order["action"] == "buy"][0]
    assert buy["quantity"] == 2 and buy["funding_status"] == "reduced"


def test_funding_reserve_is_held_back_from_cash() -> None:
    planned = [_buy("SPY", 10, 100.0)]

    _, unfunded, report = orders.fund_planned_orders(
        planned, available_cash=1_000.0, reserve=200.0, min_trade_dollars=1.0
    )

    assert unfunded == []
    assert report["budget"] == 800.0


def test_funding_shrinks_the_logged_rejections_to_fit() -> None:
    """The four legs a live run had refused, at the sizes and balances it reported.

    Each was submitted at its full target against a balance that could not cover it, and the
    broker refused them one at a time. Fitted to the batch, they go out smaller instead.
    """
    planned = [
        _buy("XSD", 3.68, 1082.47 / 3.68),
        _buy("SLV", 86.63, 3626.33 / 86.63),
        _buy("VGK", 18.95, 1533.24 / 18.95),
    ]

    fundable, unfunded, report = orders.fund_planned_orders(
        planned,
        available_cash=802.74 + 2_734.40 + 1_429.75,
        supports_fractional_shares=True,
        min_trade_dollars=1.0,
    )

    assert unfunded == []
    assert {order["funding_status"] for order in fundable} == {"reduced"}
    # Every leg keeps its share of the portfolio rather than the first ones taking it all.
    assert report["funded_notional"] <= report["budget"] + orders.FUNDING_EPSILON
    assert sorted(report["reduced"]) == ["SLV", "VGK", "XSD"]
    for order in fundable:
        assert order["quantity"] < order["requested_quantity"]
        assert "Reduced" in order["reason"]


def test_pro_rata_keeps_the_shape_of_the_intended_portfolio() -> None:
    planned = [_buy("AAA", 100, 10.0), _buy("BBB", 50, 10.0)]

    fundable, _, _ = orders.fund_planned_orders(
        planned, available_cash=750.0, supports_fractional_shares=True, min_trade_dollars=1.0
    )

    quantities = {order["symbol"]: order["quantity"] for order in fundable}
    # Half the budget short, so both legs land at half size and the 2:1 ratio survives.
    assert quantities == {"AAA": 50.0, "BBB": 25.0}


def test_greedy_fills_whole_legs_rather_than_shaving_all_of_them() -> None:
    """On a whole-share brokerage, shaving every DCA leg can deploy nothing at all."""
    planned = [_buy("AAA", 1, 300.0), _buy("BBB", 1, 300.0), _buy("CCC", 1, 300.0)]

    fundable, unfunded, _ = orders.fund_planned_orders(
        planned, available_cash=620.0, policy=orders.FUNDING_GREEDY, min_trade_dollars=1.0
    )

    assert [order["quantity"] for order in fundable] == [1, 1]
    assert [order["symbol"] for order in unfunded] == ["CCC"]
    assert "Insufficient funds" in unfunded[0]["reason"]


def test_funding_sells_cash_equivalents_to_cover_a_shortfall() -> None:
    """The DCA case: only buys, and the idle cash is parked in T-bills."""
    planned = [_buy("VTI", 10, 100.0)]

    fundable, unfunded, report = orders.fund_planned_orders(
        planned,
        available_cash=200.0,
        cash_equivalents={"SGOV": {"shares": 100.0, "price": 100.0, "value": 10_000.0}},
        min_trade_dollars=1.0,
    )

    assert unfunded == []
    liquidation, buy = fundable
    assert (liquidation["symbol"], liquidation["action"]) == ("SGOV", "sell")
    assert liquidation["funding_source"] == "cash_equivalent"
    # Rounded up, so a fill worse than the last print still leaves the batch funded.
    assert liquidation["quantity"] == 9
    assert buy["quantity"] == 10 and buy["funding_status"] == "full"
    assert report["cash_equivalents_liquidated"] == 900.0


def test_funding_never_liquidates_what_the_batch_already_trades() -> None:
    """Selling SGOV to fund a buy of SGOV would only undo itself."""
    planned = [_buy("SGOV", 10, 100.0)]

    fundable, unfunded, report = orders.fund_planned_orders(
        planned,
        available_cash=200.0,
        cash_equivalents={"SGOV": {"shares": 100.0, "price": 100.0, "value": 10_000.0}},
        min_trade_dollars=1.0,
    )

    assert report["cash_equivalents_liquidated"] == 0.0
    assert len(fundable) == 1 and fundable[0]["action"] == "buy"
    assert fundable[0]["quantity"] == 2


def test_funding_liquidates_only_what_it_is_short() -> None:
    planned = [_buy("VTI", 10, 100.0)]

    _, _, report = orders.fund_planned_orders(
        planned,
        available_cash=900.0,
        cash_equivalents={"SGOV": {"shares": 100.0, "price": 10.0, "value": 1_000.0}},
        min_trade_dollars=1.0,
    )

    # $100 short of $1000, so ~$100 is freed rather than the whole sleeve.
    assert 100.0 <= report["cash_equivalents_liquidated"] <= 110.0


def test_funding_drops_a_leg_it_cannot_clear_the_minimum_for() -> None:
    planned = [_buy("SPY", 10, 100.0)]

    # $40 of budget would buy 0.4 shares -- a real trade, but not one worth its costs.
    fundable, unfunded, report = orders.fund_planned_orders(
        planned, available_cash=40.0, min_trade_dollars=50.0, supports_fractional_shares=True
    )

    assert fundable == []
    assert [order["symbol"] for order in unfunded] == ["SPY"]
    assert unfunded[0]["funding_status"] == "unfunded"
    assert report["unfunded"] == ["SPY"]


def test_funding_an_empty_batch_is_a_no_op() -> None:
    assert orders.fund_planned_orders([], available_cash=1_000.0) == ([], [], {})


def test_a_paper_only_algorithm_is_refused_on_a_live_non_alpaca_account() -> None:
    """The gate this replaced sniffed for ``paper-api.alpaca.markets`` in ``alpaca_base_url``.

    That field is meaningless for a Schwab account -- and worse than meaningless, because it
    defaults to the Alpaca *paper* URL, so the check passed for every non-Alpaca account and a
    paper-only strategy could trade real money. The brokerage answers for itself now.
    """
    from src.brokerages.schwab.brokerage import SchwabBrokerage

    config = Config(account_id="schwab_live")
    # Untouched by a Schwab account, so it still holds the paper default the old check read.
    assert "paper-api.alpaca.markets" in config.alpaca_base_url

    with pytest.raises(pipeline.TradingRefused, match="restricted to paper trading"):
        pipeline.assert_tradable(
            AlgorithmRequirements(paper_only=True),
            config,
            SchwabBrokerage.__new__(SchwabBrokerage),
        )


def test_a_paper_only_algorithm_runs_on_the_paper_book() -> None:
    from src.brokerages.paper.brokerage import PaperBrokerage

    with ephemeral_state():
        pipeline.assert_tradable(
            AlgorithmRequirements(paper_only=True),
            Config(account_id="local_paper"),
            PaperBrokerage(Config(account_id="local_paper")),
        )


def test_the_kill_switch_refuses_every_order_path() -> None:
    """Asserted in ``execute_algorithm`` rather than in one driver, so the dashboard and the MCP
    tools cannot reach the broker without crossing it."""
    from src.brokerages.paper.brokerage import PaperBrokerage

    with ephemeral_state():
        with pytest.raises(pipeline.TradingRefused, match="KILL_SWITCH"):
            pipeline.assert_tradable(
                AlgorithmRequirements(),
                Config(account_id="local_paper", kill_switch=True),
                PaperBrokerage(Config(account_id="local_paper")),
            )


def test_a_brokerage_that_does_not_answer_is_treated_as_live() -> None:
    """The conservative direction: the cost of guessing wrong is a paper-only strategy trading
    real money, so silence means live."""
    class Undeclared(pipeline.Brokerage):
        def get_account_state(self): return {}
        def get_positions(self): return {}
        def submit_order(self, request): return {}

    assert Undeclared().is_paper is False


def test_a_margin_debit_is_covered_before_any_buy() -> None:
    planned = [_buy("AAA", 10, 100.0)]
    fundable, _, report = orders.fund_planned_orders(
        planned,
        available_cash=-500.0,
        reserve=200.0,
        cash_equivalents={"SGOV": {"shares": 100.0, "price": 100.0, "value": 10_000.0}},
    )

    # $1,000 of buys plus the $500 owed, with the reserve not stacked on top of the debt.
    assert report["cash_equivalents_liquidated"] >= 1_500.0
    assert report["cash_equivalents_liquidated"] < 1_700.0
    assert fundable[-1]["quantity"] == 10


@pytest.mark.parametrize("policy", [orders.FUNDING_GREEDY, orders.FUNDING_PRO_RATA])
def test_a_margin_debit_with_nothing_to_sell_buys_nothing(policy) -> None:
    fundable, unfunded, _ = orders.fund_planned_orders(
        [_buy("AAA", 10, 100.0)], available_cash=-500.0, policy=policy
    )

    assert fundable == []
    assert [row["symbol"] for row in unfunded] == ["AAA"]


def test_open_buys_reserve_the_cash_their_unfilled_part_will_take() -> None:
    working = [
        {"symbol": "AAA", "action": "buy", "quantity": 10, "filled_quantity": 4, "limit_price": 50.0},
        {"symbol": "OPT", "action": "buy", "quantity": 1, "limit_price": 2.0, "asset_type": "option"},
        {"symbol": "BBB", "action": "buy", "quantity": 1, "limit_price": 0.0},
        {"symbol": "CCC", "action": "sell", "quantity": 99, "limit_price": 50.0},
    ]

    assert orders.cash_after_open_buys(1_000.0, working, {"BBB": 100.0}) == 400.0
    # With no price its cost is unbounded, so nothing is treated as spare.
    assert orders.cash_after_open_buys(1_000.0, working) == 0.0
