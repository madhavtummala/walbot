"""Budget and reserve behaviour for Dippy DCA.

Each of these fails silently otherwise: the bot keeps running, keeps placing orders, and
simply spends the wrong amount.

The accrual half of the algorithm is exercised with ``reserve_months: 0`` -- no reserve means
no dip buying, so a run deploys the plain plan rate and accrual arithmetic is isolated from
the sizing model.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import pytest

from src.algorithms.dippy_dca.algorithm import (
    HOURS_IN_MONTH,
    MAX_DIP,
    NEAR_HIGH,
    DippyDCAAlgorithm,
    SymbolState,
    accrue,
    allocate_buy,
    allocate_sell,
    boost,
    evaluate_dip,
    min_executable,
    reserve_capacity,
    resolve_reserve,
)
from src.algorithms.dippy_dca.config import DippyConfig
from src.core.interfaces import ACTION_BLOCKED, MODE_INCREMENTAL, AlgorithmContext

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
SETTINGS = DippyConfig(dip_aggressiveness=4.0, reserve_months=3.0)

#: No reserve, so no dip buying: the plan rate alone.
STEADY_SETTINGS = {"dippy_dca": {"reserve_months": 0.0}}


class FakeConfig:
    """Only the attributes the algorithm actually reads."""

    def __init__(self, algorithm_configs: dict[str, Any] | None = None) -> None:
        self.account_id = "test"
        self.algorithm_configs = dict(algorithm_configs or {})


def _plan(symbol: str = "AAA", monthly_budget: float = 100.0) -> dict[str, Any]:
    return {
        "buy": {"items": [{"symbol": symbol, "amount": monthly_budget}]},
        "sell": {"items": []},
    }


def _sell_plan(symbol: str = "AAA", amount: float = 25.0) -> dict[str, Any]:
    return {"buy": {"items": []}, "sell": {"items": [{"symbol": symbol, "amount": amount}]}}


def _bars(closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"close": closes})


def _flat_bars(price: float, count: int = 260) -> pd.DataFrame:
    """A series that wobbles around ``price`` and ends on it: about 1% a day of noise, so the
    fund has a swing to measure against, and the last close sits at its high -- no dip."""
    closes = [price * (1.005 if index % 2 else 0.995) for index in range(count)]
    closes[-1] = price * 1.005
    return _bars(closes)


class Simulation:
    """Drive an algorithm over a series of runs, filling its orders the way ``execute`` would.

    Carries the state by hand -- context in, plan out, ``state_after`` deciding what the next
    run sees -- because that is exactly what the live path does through DuckDB and the replay
    does through its ephemeral store.
    """

    def __init__(self, algorithm, config, prices, *, bars=None, fractional: bool = False):
        self.algorithm = algorithm
        self.config = config
        self.prices = prices
        self.bars = bars or {}
        self.fractional = fractional
        self.state: dict[str, Any] = {}
        self.positions: dict[str, float] = {}
        self.deployed = 0.0
        self.trades: list[tuple[datetime, str, float]] = []

    def run(self, now: datetime) -> Any:
        plan = self.algorithm.plan(
            AlgorithmContext(
                config=self.config,
                latest_prices=self.prices,
                daily_bars_by_symbol=dict(self.bars),
                positions=dict(self.positions),
                equity=100_000.0,
                account_id="test",
                state=self.state,
                timestamp=now,
            )
        )
        assert plan.mode == MODE_INCREMENTAL

        order_results = []
        for intent in plan.intents:
            price = self.prices[intent.symbol]
            raw_shares = intent.value / price
            shares = round(raw_shares, 2) if self.fractional else float(int(raw_shares))
            if shares == 0:
                continue
            self.positions[intent.symbol] = self.positions.get(intent.symbol, 0.0) + shares
            self.deployed += shares * price
            self.trades.append((now, intent.symbol, shares * price))
            order_results.append({
                "symbol": intent.symbol,
                "status": "submitted",
                "quantity": abs(shares),
                "latest_price": price,
            })
        self.state = self.algorithm.state_after(plan, {"order_results": order_results})
        return plan


def _simulation(monkeypatch, *, prices, plan, settings=None, fractional=True, bars=None) -> Simulation:
    config = FakeConfig(algorithm_configs=settings or {})
    monkeypatch.setattr(DippyDCAAlgorithm, "budget_plan", lambda self, _config: plan)
    monkeypatch.setattr(
        "src.algorithms.dippy_dca.algorithm.broker_supports_fractional_shares",
        lambda account_id: fractional,
    )
    bars = bars or {symbol: _flat_bars(price) for symbol, price in prices.items()}
    return Simulation(DippyDCAAlgorithm(config), config, prices, bars=bars, fractional=fractional)


def _steady_simulation(monkeypatch, *, prices, plan, fractional=False) -> Simulation:
    """The algorithm with the reserve tuned out, so only accrual acts."""
    return _simulation(
        monkeypatch, prices=prices, plan=plan, settings=STEADY_SETTINGS, fractional=fractional
    )


# --------------------------------------------------------------------------------------
# Accrual arithmetic
# --------------------------------------------------------------------------------------


def test_first_run_only_seeds_the_clock() -> None:
    """Budget is never accrued retroactively for time before the plan was known."""
    state, accrual = accrue(SymbolState(), monthly_budget=100.0, now=START)

    assert accrual == 0.0
    assert state.last_run_at == START.isoformat()


def test_accrual_is_proportional_to_elapsed_wall_clock_time() -> None:
    seeded, _ = accrue(SymbolState(), 100.0, START)
    _, accrual = accrue(seeded, 100.0, START + timedelta(hours=HOURS_IN_MONTH / 2))

    assert accrual == pytest.approx(50.0)


def test_a_long_outage_cannot_deploy_unbounded_catch_up() -> None:
    seeded, _ = accrue(SymbolState(), 100.0, START)
    _, accrual = accrue(seeded, 100.0, START + timedelta(days=365))

    assert accrual == pytest.approx(100.0)


def test_min_executable_is_derived_from_share_rounding_not_from_config() -> None:
    """There is no configured trade minimum: the floor is what rounding will keep."""
    assert min_executable(500.0, supports_fractional_shares=False) == 500.0
    # Two decimal places of fractional precision, so a hundredth of a share.
    assert min_executable(500.0, supports_fractional_shares=True) == 5.0


def test_a_month_of_hourly_runs_deploys_about_one_month_of_budget(monkeypatch) -> None:
    simulation = _steady_simulation(monkeypatch, prices={"AAA": 25.0}, plan=_plan(monthly_budget=100.0))

    for hour in range(int(HOURS_IN_MONTH) + 1):
        simulation.run(START + timedelta(hours=hour))

    assert simulation.deployed == pytest.approx(100.0, abs=min_executable(25.0, False))


def test_hourly_and_daily_cadences_deploy_the_same_monthly_total(monkeypatch) -> None:
    hourly = _steady_simulation(monkeypatch, prices={"AAA": 25.0}, plan=_plan(monthly_budget=100.0))
    for hour in range(int(HOURS_IN_MONTH) + 1):
        hourly.run(START + timedelta(hours=hour))

    daily = _steady_simulation(monkeypatch, prices={"AAA": 25.0}, plan=_plan(monthly_budget=100.0))
    for day in range(int(HOURS_IN_MONTH / 24) + 1):
        daily.run(START + timedelta(days=day))

    assert hourly.deployed == pytest.approx(daily.deployed, abs=25.0)
    # ~730 hourly runs against ~31 daily ones: dividing the budget per run would have made
    # these differ by more than 20x.
    assert hourly.deployed == pytest.approx(100.0, abs=25.0)


def test_an_empty_plan_trades_nothing(monkeypatch) -> None:
    """Emptying the plan is the only "off" the algorithm has; the deployment's switch is the other."""
    simulation = _steady_simulation(
        monkeypatch, prices={"AAA": 25.0}, plan={"buy": {"items": []}, "sell": {"items": []}}
    )

    for day in range(31):
        simulation.run(START + timedelta(days=day))

    assert simulation.deployed == 0.0


def test_a_small_budget_against_an_expensive_share_eventually_trades(monkeypatch) -> None:
    """$100/month against a $500 ETF on Schwab: it must accrue ~5 months, then actually trade."""
    simulation = _steady_simulation(monkeypatch, prices={"VOO": 500.0}, plan=_plan("VOO", 100.0))

    for day in range(int(6 * HOURS_IN_MONTH / 24)):
        simulation.run(START + timedelta(days=day))

    assert simulation.trades, "the position must eventually trade rather than never"
    first_trade_months = (simulation.trades[0][0] - START).total_seconds() / 3600 / HOURS_IN_MONTH
    assert 4.5 <= first_trade_months <= 5.5
    assert simulation.deployed == pytest.approx(500.0)


def test_a_fractional_brokerage_trades_the_same_budget_immediately(monkeypatch) -> None:
    simulation = _steady_simulation(
        monkeypatch, prices={"VOO": 500.0}, plan=_plan("VOO", 100.0), fractional=True
    )

    for day in range(31):
        simulation.run(START + timedelta(days=day))

    assert simulation.deployed == pytest.approx(100.0, abs=5.0)


# --------------------------------------------------------------------------------------
# The dip, measured in the fund's own swing
# --------------------------------------------------------------------------------------


def test_a_price_at_its_high_is_no_dip() -> None:
    reading = evaluate_dip(_flat_bars(100.0), price=100.5)

    assert reading["ok"] is True
    assert reading["dip"] == pytest.approx(0.0, abs=0.01)


def test_a_dip_is_the_drop_from_the_high_in_units_of_the_funds_swing() -> None:
    bars = _flat_bars(100.0)
    reading = evaluate_dip(bars, price=90.0)
    swing = reading["detail"]["swing"]

    assert reading["detail"]["below_high"] == pytest.approx((100.5 - 90.0) / 100.5, abs=1e-4)
    assert reading["dip"] == pytest.approx(reading["detail"]["below_high"] / swing, rel=1e-3)


def test_the_same_drop_is_a_smaller_dip_for_a_more_volatile_fund() -> None:
    """The per-fund calibration: 10% is a crash for a calm fund and a wobble for a wild one."""
    calm = _bars([100.0 * (1.005 if i % 2 else 0.995) for i in range(260)])
    wild = _bars([100.0 * (1.03 if i % 2 else 0.97) for i in range(260)])

    assert evaluate_dip(calm, 90.0)["dip"] > 3 * evaluate_dip(wild, 90.0)["dip"]


def test_a_dip_is_capped_so_a_bad_bar_cannot_size_an_order() -> None:
    assert evaluate_dip(_flat_bars(100.0), price=1.0)["dip"] == MAX_DIP


def test_a_series_with_no_movement_reads_as_no_dip_rather_than_refusing() -> None:
    reading = evaluate_dip(_bars([100.0] * 100), price=100.0)

    assert reading["ok"] is True
    assert reading["dip"] == 0.0


def test_too_little_history_is_refused() -> None:
    assert evaluate_dip(_bars([100.0, 101.0, 99.0]), price=100.0)["ok"] is False


def test_a_spike_is_the_mirror_reading_off_the_low() -> None:
    reading = evaluate_dip(_flat_bars(100.0), price=110.0)

    assert reading["dip"] == 0.0
    assert reading["spike"] > 1.0


def test_the_boost_is_squared_so_small_dips_barely_count() -> None:
    assert boost(0.25, SETTINGS) == pytest.approx(1.25)
    assert boost(1.0, SETTINGS) == pytest.approx(5.0)
    assert boost(2.0, SETTINGS) == pytest.approx(17.0)


# --------------------------------------------------------------------------------------
# The reserve
# --------------------------------------------------------------------------------------


def test_near_the_high_a_full_reserve_buys_exactly_the_budget() -> None:
    pending, reserve = allocate_buy(0.0, 300.0, accrual=10.0, dip=0.0, monthly_budget=100.0, settings=SETTINGS)

    assert pending == pytest.approx(10.0)
    assert reserve == pytest.approx(300.0)


def test_a_dip_buys_extra_out_of_the_reserve() -> None:
    pending, reserve = allocate_buy(0.0, 300.0, accrual=10.0, dip=1.0, monthly_budget=100.0, settings=SETTINGS)

    # 1 + 4 x 1^2 = 5x the budget; the 4x extra comes from the reserve.
    assert pending == pytest.approx(50.0)
    assert reserve == pytest.approx(260.0)


def test_a_half_spent_reserve_leans_in_half_as_hard() -> None:
    pending, reserve = allocate_buy(0.0, 150.0, accrual=10.0, dip=1.0, monthly_budget=100.0, settings=SETTINGS)

    assert pending == pytest.approx(30.0)
    assert reserve == pytest.approx(130.0)


def test_an_empty_reserve_still_buys_the_full_budget_in_a_dip() -> None:
    """Refilling during a dip would under-buy at exactly the cheapest moment."""
    pending, reserve = allocate_buy(0.0, 0.0, accrual=10.0, dip=1.0, monthly_budget=100.0, settings=SETTINGS)

    assert pending == pytest.approx(10.0)
    assert reserve == 0.0


def test_back_near_the_high_the_budget_refills_what_is_missing() -> None:
    pending, reserve = allocate_buy(0.0, 0.0, accrual=10.0, dip=0.0, monthly_budget=100.0, settings=SETTINGS)
    assert (pending, reserve) == (pytest.approx(0.0), pytest.approx(10.0))

    pending, reserve = allocate_buy(0.0, 150.0, accrual=10.0, dip=0.0, monthly_budget=100.0, settings=SETTINGS)
    assert (pending, reserve) == (pytest.approx(5.0), pytest.approx(155.0))


def test_the_reserve_never_goes_negative_however_deep_the_dip() -> None:
    _, reserve = allocate_buy(0.0, 5.0, accrual=10.0, dip=MAX_DIP, monthly_budget=100.0, settings=SETTINGS)

    assert reserve >= 0.0


def test_no_reserve_is_plain_dca() -> None:
    plain = DippyConfig(reserve_months=0.0)

    for dip in (0.0, NEAR_HIGH, 1.0, MAX_DIP):
        assert allocate_buy(0.0, 0.0, 10.0, dip, 100.0, plain) == (pytest.approx(10.0), 0.0)


def test_a_lowered_reserve_hands_back_its_surplus_gradually() -> None:
    """Turning reserve_months down invests the surplus a run at a time, not in one lump."""
    smaller = DippyConfig(reserve_months=1.0)
    pending, reserve = allocate_buy(0.0, 300.0, accrual=10.0, dip=0.0, monthly_budget=100.0, settings=smaller)

    assert 10.0 < pending <= 40.0
    assert 100.0 < reserve < 300.0


def test_over_a_dip_and_recovery_the_spend_rate_is_the_plan_rate() -> None:
    """The reserve only moves *when* money goes in: a year with a crash in it spends a year of
    budget, give or take what the reserve is still short at the end."""
    pending = spent = 0.0
    reserve = reserve_capacity(100.0, SETTINGS)
    days = 365
    for day in range(days):
        dip = 2.0 if 60 <= day < 90 else (1.0 if 90 <= day < 120 else 0.0)
        pending, reserve = allocate_buy(pending, reserve, 1200.0 / days, dip, 100.0, SETTINGS)
        spent += pending
        pending = 0.0

    assert spent + reserve == pytest.approx(1200.0 + reserve_capacity(100.0, SETTINGS))


# --------------------------------------------------------------------------------------
# The sell bucket: the mirror, deferring rather than selling ahead
# --------------------------------------------------------------------------------------


def test_a_sale_is_deferred_when_there_is_no_spike() -> None:
    pending, deferred = allocate_sell(0.0, 0.0, accrual=10.0, spike=0.0, monthly_budget=100.0, settings=SETTINGS)

    assert pending == 0.0
    assert deferred == pytest.approx(10.0)


def test_a_spike_releases_deferred_sales() -> None:
    pending, deferred = allocate_sell(0.0, 100.0, accrual=10.0, spike=1.0, monthly_budget=100.0, settings=SETTINGS)

    assert pending == pytest.approx(40.0)
    assert deferred == pytest.approx(70.0)


def test_sales_never_fall_more_than_the_reserve_behind_plan() -> None:
    pending, deferred = allocate_sell(0.0, 300.0, accrual=10.0, spike=0.0, monthly_budget=100.0, settings=SETTINGS)

    assert pending == pytest.approx(10.0)
    assert deferred == pytest.approx(300.0)


def test_with_no_reserve_a_sale_runs_at_plan() -> None:
    plain = DippyConfig(reserve_months=0.0)

    assert allocate_sell(0.0, 0.0, 10.0, 0.0, 100.0, plain) == (pytest.approx(10.0), 0.0)


# --------------------------------------------------------------------------------------
# Starting balances, and the state the old model left behind
# --------------------------------------------------------------------------------------


def test_a_new_buy_starts_with_a_full_reserve_and_a_new_sell_with_nothing_deferred() -> None:
    assert resolve_reserve(SymbolState(), 100.0, SETTINGS).reserve == pytest.approx(300.0)
    assert resolve_reserve(SymbolState(), -100.0, SETTINGS).reserve == 0.0


def test_spending_the_old_model_did_ahead_of_plan_comes_out_of_the_reserve() -> None:
    legacy = SymbolState.from_dict({"accrued": -120.0, "last_run_at": START.isoformat(), "month": "2026-01"})
    resolved = resolve_reserve(legacy, 100.0, SETTINGS)

    assert resolved.reserve == pytest.approx(180.0)
    assert resolved.pending == 0.0
    assert resolved.last_run_at == START.isoformat()


def test_old_overspending_beyond_the_reserve_is_forgiven_not_repaid() -> None:
    legacy = SymbolState.from_dict({"accrued": -1_800.0, "last_run_at": START.isoformat()})

    assert resolve_reserve(legacy, 400.0, SETTINGS).reserve == 0.0


def test_unspent_budget_from_the_old_model_stays_due() -> None:
    legacy = SymbolState.from_dict({"accrued": 45.0, "last_run_at": START.isoformat()})
    resolved = resolve_reserve(legacy, 100.0, SETTINGS)

    assert resolved.pending == pytest.approx(45.0)
    assert resolved.reserve == pytest.approx(300.0)


def test_state_round_trips_in_the_new_shape() -> None:
    state = SymbolState(pending=12.5, reserve=250.0, last_run_at=START.isoformat())

    assert SymbolState.from_dict(state.as_dict()) == state


# --------------------------------------------------------------------------------------
# Through ``plan``: the reserve is spent on a dip and the view says so
# --------------------------------------------------------------------------------------


def _context(config, *, price, bars, state=None, positions=None, now=START) -> AlgorithmContext:
    return AlgorithmContext(
        config=config,
        latest_prices={"AAA": price},
        daily_bars_by_symbol={"AAA": bars},
        positions=positions or {},
        equity=0.0,
        account_id="test",
        state=state or {},
        timestamp=now,
    )


def test_a_dip_spends_the_reserve_and_a_calm_day_does_not(monkeypatch) -> None:
    simulation = _simulation(monkeypatch, prices={"AAA": 100.5}, plan=_plan(monthly_budget=300.0))
    simulation.run(START)
    simulation.run(START + timedelta(days=1))
    calm = simulation.deployed

    simulation.prices["AAA"] = 90.0
    simulation.run(START + timedelta(days=2))
    dip_day = simulation.deployed - calm

    assert calm == pytest.approx(10.0, abs=1.0)
    assert dip_day > 3 * calm
    assert simulation.state["AAA"]["reserve"] < 900.0


def test_plan_signals_expose_the_dip_and_the_reserve(monkeypatch) -> None:
    config = FakeConfig()
    monkeypatch.setattr(DippyDCAAlgorithm, "budget_plan", lambda self, _config: _plan(monthly_budget=25.0))
    monkeypatch.setattr(
        "src.algorithms.dippy_dca.algorithm.broker_supports_fractional_shares", lambda account_id: True
    )

    result = DippyDCAAlgorithm(config).plan(_context(config, price=100.5, bars=_flat_bars(100.0)))

    row = result.signals["AAA"]
    assert row["dip"] == pytest.approx(0.0, abs=0.01)
    assert row["boost"] == pytest.approx(1.0, abs=0.01)
    assert row["reserve"] == pytest.approx(75.0)
    assert row["reserve_capacity"] == pytest.approx(75.0)
    # First run only seeds the clock, so nothing is due yet.
    assert row["pending"] == 0.0


def _row(**overrides: Any) -> dict[str, Any]:
    row = {
        "monthly_budget": 100.0,
        "buying": True,
        "fractional": True,
        "deployed": False,
        "state": SymbolState(reserve=300.0),
        "size": 0.0,
        "floor_dollars": 1.0,
        "reading": {"ok": True, "reason": "Near its 3-month high", "dip": 0.0, "spike": 0.0, "detail": {}},
    }
    return {**row, **overrides}


def test_the_headline_reports_the_order_and_the_dip_behind_it() -> None:
    from src.algorithms.dippy_dca.signals import _headline

    reading = {"ok": True, "reason": "12% below its 3-month high (1.5 swings)", "dip": 1.5, "spike": 0.0, "detail": {}}
    headline = _headline(_row(deployed=True, size=750.0, reading=reading))

    assert headline == "Buying $750 -- 12% below its 3-month high (1.5 swings)"


def test_the_view_says_how_far_off_a_budget_is_from_clearing_one_share() -> None:
    from src.algorithms.dippy_dca.signals import _headline

    headline = _headline(_row(fractional=False, size=100.0, floor_dollars=500.0))

    assert "$100 due against a $500 share" in headline
    assert "~4 months away" in headline


def test_a_priceless_symbol_says_so_rather_than_reporting_a_size() -> None:
    from src.algorithms.dippy_dca.signals import _headline

    reading = {"ok": False, "reason": "No price history", "dip": 0.0, "spike": 0.0, "detail": {}}

    assert _headline(_row(reading=reading)) == "No price history"


def test_a_sell_with_nothing_held_says_so_instead_of_passing_quietly(monkeypatch) -> None:
    """A sell budget clamps to what is actually held, so an empty book zeroes the order. Without
    a gate saying so, the row passed every visible check and still went nowhere."""
    config = FakeConfig()
    monkeypatch.setattr(DippyDCAAlgorithm, "budget_plan", lambda self, _config: _sell_plan())
    monkeypatch.setattr(
        "src.algorithms.dippy_dca.algorithm.broker_supports_fractional_shares", lambda account_id: True
    )
    algorithm = DippyDCAAlgorithm(config)
    due = {"AAA": {"pending": 50.0, "reserve": 0.0, "last_run_at": START.isoformat()}}

    empty = algorithm.plan(_context(config, price=100.0, bars=_flat_bars(100.0), state=due))
    row = empty.signals["AAA"]
    assert empty.intents == []
    assert row["action"] == ACTION_BLOCKED
    assert row["reason"].startswith("Nothing held to sell")
    trim = next(check for check in row["checks"] if check["label"] == "Position to trim")
    assert trim["ok"] is False and trim["blocking"] is True

    # The same due sale against a held position orders it, and the gate passes.
    holding = algorithm.plan(_context(config, price=100.0, bars=_flat_bars(100.0), state=due, positions={"AAA": 3.0}))
    sell = next(intent for intent in holding.intents if intent.symbol == "AAA")
    assert sell.value < 0
    trim = next(check for check in holding.signals["AAA"]["checks"] if check["label"] == "Position to trim")
    assert trim["ok"] is True and trim["blocking"] is False


def test_the_summary_states_how_many_of_the_symbols_are_deploying() -> None:
    """One tile, not two: the count only has a size relative to the total it is drawn from."""
    from src.core.interfaces import ACTION_ENTER, ACTION_IDLE, AlgorithmPlan
    from src.algorithms.dippy_dca.signals import signal_view

    def values(action: str) -> dict[str, Any]:
        return {
            "action": action, "reason": "because", "monthly_budget": 100.0, "checks": [],
            "next_order": 0.0, "reserve": 0.0, "reserve_capacity": 300.0, "price": 1.0,
        }

    plan = AlgorithmPlan(
        strategy="dippy_dca",
        signals={
            symbol: values(action)
            for symbol, action in (
                ("AAA", ACTION_ENTER), ("BBB", ACTION_ENTER), ("CCC", ACTION_IDLE),
                ("DDD", ACTION_IDLE), ("EEE", ACTION_IDLE),
            )
        },
        metadata={"monthly_total": 500, "allocation_mode": "DCA", "dip_aggressiveness": 4, "reserve_months": 3},
    )

    summary = {item["label"]: item["value"] for item in signal_view(plan, unknown=[]).summary}

    assert summary["Deploying"] == "2/5"
    assert summary["Reserve"] == "3 months"
