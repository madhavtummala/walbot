"""Options Maxxing: buy a predicted intraday low, sell into strength, let the exchange hold the stop.

The strategy in one paragraph. Read a multi-day trend per symbol and require this morning's
pre-market to confirm it -- if it does not, that symbol does not trade today. Pick the nearest
contract at least ``min_dte`` out inside a delta band, and rest a limit buy at today's predicted
low -- an absolute price level derived from how far comparable past sessions pulled back before
going the right way. Walk that bid in toward the contract's midpoint as the session runs down, at
a pace ``entry_decay_power`` sets; it never crosses the spread, so a day the market never comes
to simply does not trade. On a fill, two independent resting orders go to the exchange: a profit
limit that concedes ground each session, and (when enabled) a stop struck off the fill that
never moves. Not a broker-side OCO pair -- the lifecycle already re-derives what should be
resting from the broker's own positions every run, which is the invariant an OCO would
otherwise exist to hold. Be flat within ``max_hold_sessions``.

**Why the orders live at the broker.** This runs on a five-minute cron, and the day's low lasts
about ninety seconds. A poller cannot buy it -- it can only ever transact at whatever the mark
happens to be when it wakes. A resting limit order captures a price the algorithm never observes,
which is the entire reason the entry is an order rather than a decision. The same argument holds
harder for the stop: a stop breached at 10:07 and recovered by 10:09 must fire, and only the
exchange is watching. So the cron is a *revision* cadence -- it re-prices a prediction -- and
never an execution cadence. That is also why streaming market data would buy nothing here.

**Everything is re-derived, nothing is remembered that can be observed.** Positions come from the
broker, session extremes come from today's bars, direction is recomputed each run. State carries
only what genuinely cannot be re-read: the fill price the stop is anchored to, the contract's
delta, and how many sessions a position has been held.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, replace
from datetime import date, datetime, time
from typing import Any

import pandas as pd

from ...core.interfaces import (
    MARKET_TZ,
    AlgorithmContext,
    AlgorithmPlan,
    AlgorithmRequirements,
    Check,
    SignalView,
)
from ...core.options import CALL, PUT, black_scholes_delta, is_osi_symbol, parse_osi
from ...data.state_store import algorithm_state_key, save_state
from ..base import BaseAlgorithm
from ..rally_rotation.memory import market_day, sessions_since
from ..reconcile import ORDER_IDS_KEY, reconcile_orders
from ...common.config_utils import raw_plan
from .config import BUCKETS, MAX_ITEM_AMOUNT, OptionsMaxxingConfig, sanitize_plan, symbol_budget
from .contracts import affordable_contracts, fill_missing_deltas, select_contract
from .candidates import scoring_parameters, trend_strength
from .indicators import average_true_range, quote_age_seconds
from .levels import conditional_levels
from .option_band import choose_band, prepare_option_bars
from .pricing import expected_profit, max_debit, scenarios
from .rally import rally_ranks, rally_settings as rally_settings_for, required_daily_bars as rally_daily_bars
from .regime import regime as regime_gates
from .excursion import option_price_for, session_fraction_remaining
from .lifecycle import BIDDING, HELD, plan_symbol
from .signals import signal_view

logger = logging.getLogger(__name__)

#: Trading days a year, for annualising a daily volatility estimate.
TRADING_DAYS_PER_YEAR = 252

REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)


class OptionsMaxxingAlgorithm(BaseAlgorithm):
    """One option contract per symbol, bought at a predicted low and bracketed at the exchange."""

    algorithm_id = "options_maxxing"
    tuning_class = OptionsMaxxingConfig

    #: Per-symbol dollar budgets are a nested structure rather than a list of scalars, so the
    #: Tune screen renders them through the same bubble board Dippy DCA uses. The buckets differ
    #: -- call and put rather than buy and sell -- and the editor keys off ``BUCKETS``.
    tune_editor = "budgets"
    tune_buckets = BUCKETS
    tune_budget_hint = "Dollars per position, per symbol"
    tune_unit = "currency"
    tune_max_amount = float(MAX_ITEM_AMOUNT)
    tune_step = 25.0

    #: Contracts are sized by a per-symbol dollar budget, trimmed by a notional cap, so neither
    #: portfolio floor applies.
    min_trade_dollars = 0.0
    rebalance_threshold = 0.0

    #: The whole strategy is a resting limit that waits for a price the algorithm never observes,
    #: and a stop the exchange watches between runs. The replay's paper book fills at the mark and
    #: holds no orders, so there is nothing here for it to simulate -- and a book that filled
    #: every bid at the mark would report an edge that came entirely from the simulation.
    backtestable = False
    not_backtestable_reason = (
        "Options Maxxing works by leaving orders resting at the broker -- a limit waiting for a "
        "price, and a stop the exchange watches between runs. The backtester fills at the mark "
        "and keeps no resting orders, so it cannot represent either. Simulating it would report "
        "an edge that came from the simulation rather than the strategy."
    )

    #: Every five minutes through the session. Each fire re-prices the resting bid as the walk-in
    #: progresses and the underlying moves; between fires the resting order and the exchange-side
    #: stop are doing the actual work.
    cron = "*/5 9-15 * * 1-5"

    def budget_plan(self, config: Any) -> dict[str, Any]:
        """The board: which symbols this algorithm trades, and how many contracts of each.

        The board is the whole statement now. There is no separate ``symbols`` list and no
        global ``contracts_per_trade`` -- a symbol trades because it has a bubble, and it trades
        the size that bubble carries. Two controls that had to agree became one that cannot
        disagree with itself.
        """
        from ...data.universe import tradable_symbols

        return sanitize_plan(raw_plan(config, self.algorithm_id), tradable_symbols(config))

    def config_fingerprint(self, config: Any) -> dict[str, Any]:
        """The board sizes every position, so editing an amount changes what this algorithm
        would do -- and a cached signal view computed under the old amounts must not be served
        for the new ones. With the rally gate on, Rally Rotation's tuning decides entries too."""
        fingerprint = {**super().config_fingerprint(config), "plan": self.budget_plan(config)}
        if int(self.tuning(config).rally_top_n or 0) > 0:
            fingerprint["rally"] = repr(rally_settings_for(config, self._call_symbols(config)))
        return fingerprint

    def _call_symbols(self, config: Any) -> list[str]:
        """The call board's symbols, funded or not: the universe the rally gate ranks."""
        items = (self.budget_plan(config).get(CALL) or {}).get("items") or []
        return [str(item.get("symbol", "")).upper() for item in items if item.get("symbol")]

    def _symbols(self, config: Any) -> list[str]:
        """Every symbol the board funds, in either direction.

        Read from the board so ``requirements`` and ``plan`` cannot disagree. They used to be
        two lists -- a ``symbols`` knob and the board -- and a symbol on one but not the other
        either loaded bars nothing iterated or iterated with no bars loaded.
        """
        board = self.budget_plan(config)
        found: list[str] = []
        for bucket in board.values():
            for item in bucket.get("items") or []:
                symbol = str(item.get("symbol", "")).upper()
                if symbol and symbol not in found:
                    found.append(symbol)
        return sorted(found)

    def requirements(self, config: Any, current_positions: dict[str, int]) -> AlgorithmRequirements:
        cfg = self.tuning(config)
        daily_bars = cfg.required_daily_bars
        if int(cfg.rally_top_n or 0) > 0:
            # Rally Rotation's score reads a 126-day return and a 100-day average.
            daily_bars = max(daily_bars, rally_daily_bars(config, self._call_symbols(config)))
        return AlgorithmRequirements(
            price_symbols=self._symbols(config),
            daily_lookback_days=daily_bars,
            daily_ma_days=cfg.regime_slow_ma_days,
            intraday_lookback_minutes=cfg.required_intraday_minutes,
            preferred_bar_minutes=cfg.intraday_bar_minutes,
            needs_state=True,
            needs_option_chains=True,
            needs_premarket=True,
            # The exit prices against what the position actually cost, and a limit buy fills at
            # or below its price -- so the bid is an upper bound on the cost, never the cost.
            needs_cost_basis=True,
        )

    def plan(self, context: AlgorithmContext) -> AlgorithmPlan:
        cfg = self.tuning(context.config)
        state = dict(context.state or {})
        symbols_memory = dict(state.get("symbols") or {})
        session = _session_facts(context.timestamp, cfg)
        held = _held_contracts(context.positions)
        held_counts = _held_quantities(context.positions)

        universe = self._symbols(context.config)
        # Resolved once for the whole run rather than per symbol: it is one read of the config
        # document, and every symbol must be sized against the same board.
        plan_board = self.budget_plan(context.config)
        # Each symbol is scored from its own bars inside ``_plan_one``. The one exception is the
        # rally gate, when on: a cross-section by definition, so adding a name to the call board
        # can change another name's rank -- computed once here so every symbol sees the same one.
        rally = (
            rally_ranks(context.config, context.daily_bars_by_symbol,
                        self._call_symbols(context.config), session["market_day"])
            if int(cfg.rally_top_n or 0) > 0 else None
        )
        symbols = sorted({*universe, *held}) if universe else sorted(held)
        orders, signals, memory = [], {}, {}
        for symbol in symbols:
            outcome = self._plan_one(
                symbol, context, cfg, session,
                memory=dict(symbols_memory.get(symbol) or {}),
                held_contract=held.get(symbol, ""),
                held_quantity=held_counts.get(symbol, 0),
                plan_board=plan_board,
                rally=rally,
            )
            orders.extend(outcome.orders)
            signals[symbol] = _signal(outcome)
            if outcome.memory:
                memory[symbol] = outcome.memory

        return AlgorithmPlan(
            desired_orders=orders,
            signals=signals,
            state={**state, "symbols": memory, "last_run_day": session["market_day"]},
            metadata={
                "session": session,
                "reason": _reason(signals),
                "symbols_evaluated": len(symbols),
                "universe": len(universe),
            },
        )

    def _plan_one(self, symbol, context, cfg, session, *, memory, held_contract, held_quantity=0, plan_board=None,
                  rally=None):
        """One symbol, start to finish: direction, contract, budget, orders."""
        daily = context.daily_bars_by_symbol.get(symbol)
        intraday = context.intraday_bars_by_symbol.get(symbol)
        underlying_now = float(context.latest_prices.get(symbol, 0.0) or 0.0)

        # A held position is managed on the memory it was opened with. Re-deriving its direction
        # or contract each run would let a trend that has since turned rewrite the bracket around
        # a position it did not open -- the stop exists precisely for that case.
        if held_contract:
            memory = _refresh_held(memory, held_contract, context, session, cfg)
            mark = float(memory.get("mark", 0.0) or 0.0)
            delta = float(memory.get("delta", 0.0) or 0.0)
            held_direction = str(memory.get("direction") or CALL)
            exit_level = _held_exit_target(
                intraday, session, cfg, underlying_now, daily, direction=held_direction,
            )
            _hist, _today = _split_sessions(intraday, session["market_day"])
            sell_ok = _sell_ok(daily, _today, underlying_now, cfg, direction=held_direction)
            under_translation = (
                {
                    "entry": 0.0,
                    "target": option_price_for(
                        exit_level, underlying_now=underlying_now,
                        option_mark=mark, delta=delta,
                    ),
                }
                if (mark > 0 and exit_level > 0) else None
            )
            band = _option_band_for(
                held_contract, context, cfg, session, under_now=underlying_now,
                delta=delta, mark=mark, under_translation=under_translation,
            )
            outcome = plan_symbol(
                symbol, memory=memory, held_contract=held_contract,
                direction=str(memory.get("direction") or ""), contract=None,
                # The broker's count, not the remembered intent -- see ``_held_quantities``.
                contracts=int(held_quantity or memory.get("contracts", 1) or 1),
                underlying_now=underlying_now,
                entry_target=0.0,
                exit_target=exit_level,
                checks=[], config=cfg, session=session,
                target_premium=float(band.get("target", 0.0)) or None,
                sell_ok=sell_ok,
            )
            # The band re-predicts every run regardless of state, so a held position should not go
            # dark once it fills -- same estimate shape as the flat/bidding case, below.
            # ``outcome.memory`` rather than ``memory``: the resting sell order's price is
            # resolved inside ``plan_symbol`` and written there, so the pre-plan copy has no
            # ``target`` and the band's far end rendered as $0.00.
            return replace(outcome, estimate=_held_estimate_row(
                outcome.memory or memory, band, mark, exit_level, sell_ok,
            ))

        history, today = _split_sessions(intraday, session["market_day"])

        # ── the direction proposal: one signed measure, two thresholds, and the band between ──
        # This is the *only* place a direction is asserted. The regime checks below can veto the
        # proposal but never replace it, which is what keeps "not bullish enough" from silently
        # becoming "bearish": a symbol scoring between the two thresholds proposes nothing, and a
        # gate that refuses a call cannot promote the name into a put.
        strength = trend_strength(daily, scoring_parameters())
        bull_floor = float(cfg.min_trend_strength)
        bear_floor = float(getattr(cfg, "min_bear_trend_strength", bull_floor))
        funded = [side for side in (CALL, PUT) if symbol_budget(plan_board, symbol, side) > 0]
        if strength >= bull_floor:
            proposed = CALL
        elif strength <= -bear_floor:
            proposed = PUT
        else:
            proposed = ""
        # A proposal the board does not fund is not a trade. Priced anyway, against whichever
        # side the board *does* fund, so a stand-down row still names a contract and a reader can
        # see what was being considered rather than an unexplained blank.
        trending = bool(proposed and proposed in funded) or bool(held_contract)
        side = proposed if trending and proposed else (funded[0] if len(funded) == 1 else CALL)

        # ── gate 1: is that thesis intact today? ──────────────────────────────────────
        eligible, regime, checks = regime_gates(
            daily, today, price=underlying_now, config=cfg, direction=side,
        )
        band_text = f"between {-bear_floor:+.2f}σ and {bull_floor:+.2f}σ, nothing is proposed"
        checks = [Check(
            label="Trend strength",
            ok=trending,
            value=(
                f"{strength:+.2f}σ"
                + ("" if trending else (
                    " — not trending enough today" if not proposed
                    else f" — proposes a {proposed}, which this board does not fund"))
            ),
            limit=(
                f"≥ {bull_floor:+.2f}σ for a call, ≤ {-bear_floor:+.2f}σ for a put; "
                f"{band_text}"
            ),
            blocking=not trending,
        )] + checks

        # ── the rally gate: is this one of the names Rally Rotation would be holding? ─────
        rally_ok = True
        if rally is not None and side == CALL:
            top_n = int(cfg.rally_top_n)
            row = rally.get(symbol) or {"rank": 0, "score": 0.0, "reason": "not on the call board"}
            rank = int(row.get("rank") or 0)
            rally_ok = 0 < rank <= top_n
            ranked = sum(1 for other in rally.values() if int(other.get("rank") or 0) > 0)
            checks = checks + [Check(
                label="Rally pick",
                ok=rally_ok,
                value=(
                    f"#{rank} of {ranked} eligible, score {float(row.get('score', 0.0)):+.2f}"
                    if rank else f"not eligible — {row.get('reason') or 'no score'}"
                ),
                limit=f"top {top_n} of the call board by Rally Rotation's score and gates",
                blocking=not rally_ok,
            )]
        atr = float(regime.get("atr", 0.0) or 0.0)

        vol_ok, vol_check, annual_vol = _volatility_gate(daily, cfg)
        checks = checks + [vol_check]

        # ── gate 2: where would we buy and sell, and how often is each reached? ───────
        # Levels are sampled at the minute a decision could still be *made*, not at the clock's
        # current minute. Past the entry cutoff there is no remaining session to travel through,
        # so every past session contributes an empty "after" window and the sample comes back
        # zero -- which reads as "no comparable history" when the truth is "too late to arm one".
        # Outside the session entirely this shows the first fire, so an overnight deck previews
        # the decision tomorrow morning rather than a degenerate one.
        levels = conditional_levels(
            history, minute=_decision_minute(session, cfg), price=underlying_now,
            session_open=_session_open(intraday, session["market_day"], underlying_now),
            atr=atr, config=cfg, direction=side,
        )
        in_time = float(session.get("fraction_remaining", 0.0)) >= float(cfg.entry_cutoff_fraction)
        # The entry is placed *at* the ``entry_reach`` quantile, so its own reach is that
        # number by construction and needs no separate floor. What still has to be checked is the
        # conditional half: of the days that dipped this far, how many then paid.
        # ``exit_reach`` places the target at the reach it asks for, so the only remaining
        # question is whether a sample exists at all, and whether there is session left to work.
        levels_ok = levels["p_target"] > 0.0 and levels["entry"] > 0.0 and in_time
        checks = checks + [Check(
            label="Entry reachable",
            ok=levels["p_touch"] > 0.0,
            value=(
                f"{levels['p_touch']:.0%} of {levels['sample']} comparable sessions reached "
                f"${levels['entry']:,.2f} ({levels['k_entry']:.2f} ATR below)"
                + ("" if levels["conditional"] else " — unconditional sample, bucket was thin")
            ),
            limit=f"placed at the {float(cfg.entry_reach):.0%} reach quantile",
            blocking=levels["p_touch"] <= 0.0,
        ), Check(
            label="Target reachable after entry",
            ok=levels["p_target"] > 0.0,
            value=(
                f"{levels['p_target']:.0%} of those went on to ${levels['target']:,.2f} "
                f"({levels['k_target']:.2f} ATR above the entry)"
            ),
            limit=f"placed at the {float(cfg.exit_reach):.0%} reach quantile of the days that dipped",
            blocking=levels["p_target"] <= 0.0,
        ), Check(
            label="Time to work",
            ok=in_time,
            value=f"{float(session.get('fraction_remaining', 0.0)):.0%} of the session left",
            limit=f"≥ {float(cfg.entry_cutoff_fraction):.0%} to arm a new entry",
            blocking=not in_time,
        )]

        # The contract is priced whatever the gates said, so a stand-down row still names it.
        contract, candidate, contract_checks = _pick_contract(
            context, symbol, side, session,  cfg,
            spot=underlying_now, annual_volatility=annual_vol,
        )
        checks = checks + contract_checks
        priced = contract or candidate

        # ── gate 3: does the base case clear its costs, through the full greeks? ──────
        estimate: dict[str, Any] = {}
        contracts = 0
        if priced is not None and atr > 0 and levels["entry"] > 0:
            outcomes = scenarios(
                priced, entry_underlying=levels["entry"], target_underlying=levels["target"],
                spot=underlying_now, config=cfg,
            )
            ceiling = max_debit(priced, outcomes, config=cfg)
            budget = symbol_budget(plan_board, symbol, side)
            contracts = affordable_contracts(priced, cfg, budget=budget) if contract else 0
            profit = expected_profit(outcomes, contracts or 1, config=cfg)
            worth_it = profit["per_contract"] >= float(cfg.min_profit_per_contract)
            estimate = _estimate_row(
                priced, levels, outcomes, profit, ceiling, contracts, regime, cfg,
                as_of=date.fromisoformat(session["market_day"]),
            )
            # What the board funded, and what that bought at today's ask. Reported because the
            # translation is the one place a budget becomes a position: a symbol funded below
            # one contract's premium opens nothing, and the reader should see that rather than
            # an unexplained "no trade".
            if contract is not None and budget > 0:
                contract_cost = (contract.ask or contract.midpoint) * 100.0
                checks = checks + [Check(
                    label="Affordable",
                    ok=contracts > 0,
                    value=(
                        f"${contract_cost:,.0f}/contract against {symbol}'s ${budget:,.0f} "
                        f"budget — {contracts} contract{'s' if contracts != 1 else ''}"
                    ),
                    limit=f"≤ ${budget:,.0f}, whole contracts only",
                    blocking=contracts <= 0,
                )]
            checks = checks + [Check(
                label="Worth trading",
                ok=worth_it,
                value=(
                    f"${profit['per_contract']:,.0f} per contract base case "
                    f"(bad ${profit['bad']:,.0f}, good ${profit['good']:,.0f})"
                ),
                limit=f"≥ ${float(cfg.min_profit_per_contract):,.0f} per contract, gross",
                blocking=not worth_it,
            )]
            if not worth_it:
                contracts = 0
            age = quote_age_seconds(priced, session.get("now_ms", 0.0))
            if age > float(cfg.max_quote_age_seconds):
                checks = checks + [Check(
                    label="Quote fresh", ok=False, value=f"{age:,.0f}s old",
                    limit=f"≤ {float(cfg.max_quote_age_seconds):,.0f}s", blocking=True,
                )]
                contracts = 0

        if not (eligible and vol_ok and levels_ok and trending and rally_ok):
            contracts = 0
        direction = side if (eligible and vol_ok and levels_ok and trending and rally_ok and contracts > 0) else ""

        # ── option band: the contract's own history, for intra-day prediction ──────────
        # Gates and the entry *level* stay on the underlying -- ``levels["entry"]`` is what
        # decides whether today is worth arming. But the *premium* the resting bid is placed at
        # comes from here when the contract has spoken for itself: the band's own entry, in
        # dollars, feeds ``plan_symbol`` as ``entry_premium`` below, the same input the held
        # branch already trusts on the sell side. Measured on real Sep-18 option history
        # (``tools/options_maxxing_contract_backtest.py --band``), the option band's sell logic beat
        # the static delta translation +5.8pp mean return on the same 21 fills -- the entry side
        # gets the same treatment now rather than staying on the cruder translation alone. An
        # absurd band (thin-sample artifact) falls back to the translation automatically, inside
        # :func:`.option_band.choose_band`, so this is never a regression from the old behaviour.
        band_source = "none"
        band = None
        if priced is not None and levels["entry"] > 0 and levels.get("target", 0.0) > 0:
            under_translation = {
                "entry": option_price_for(
                    levels["entry"], underlying_now=underlying_now,
                    option_mark=priced.midpoint, delta=priced.delta,
                ),
                "target": option_price_for(
                    levels["target"], underlying_now=underlying_now,
                    option_mark=priced.midpoint, delta=priced.delta,
                ),
            }
            band = _option_band_for(
                priced.osi_symbol, context, cfg, session, under_now=underlying_now,
                delta=priced.delta, mark=priced.midpoint,
                under_translation=under_translation,
            )
            band_source = str(band.get("source") or "none")
            if estimate:
                # What the resting bid is actually priced from -- the band's own entry, which is
                # the translation whenever the option's own history was too thin or too absurd to
                # trust (see ``choose_band``'s fallback), and the option's own low the rest of the
                # time. Reporting the translation here regardless of ``band_source`` would show a
                # number the order never used.
                estimate["entry_premium"] = float(band.get("entry", 0.0))
                # The far end as well, so the premium band has both ends. Only the entry was
                # carried, which rendered as "$16.56 -> $0.00".
                estimate["target_premium"] = float(band.get("target", 0.0) or 0.0)
                estimate["band_source"] = band_source
                estimate["band_sample"] = int(band.get("sample", 0))

        outcome = plan_symbol(
            symbol, memory=memory, held_contract="",
            # Momentum gates the order, not the analysis. Passing the *real* direction -- empty
            # when nothing is trending -- is how the state machine is told to stand down, while
            # the deck above keeps the previewed contract and the reasoning that goes with it.
            direction=direction,
            contract=contract, contracts=contracts, underlying_now=underlying_now,
            entry_target=levels["entry"], exit_target=float(levels.get("target", 0.0)),
            checks=checks, config=cfg, session=session,
            entry_premium=(float(band.get("entry", 0.0)) or None) if band is not None else None,
        )
        if estimate and contract is None:
            estimate["tradable"] = False

        if outcome.memory and contract:
            # The delta is the one input the exit needs and cannot re-read: after a fill this
            # symbol's chain is no longer fetched, since the contract is already chosen.
            outcome.memory["delta"] = contract.delta
        return replace(outcome, estimate={
            **estimate,
            "direction": direction,
            "provisional": not direction,
        })

    def execute(self, plan: AlgorithmPlan, config: Any, brokerage: Any, **kwargs: Any) -> dict[str, Any]:
        """Reconcile the resting orders, then save state. Never calls ``place_orders``.

        The base implementation sizes intents into share orders through the funding ladder and
        the rebalance floor, which are statements about a portfolio. This algorithm's output is
        an order book, so it goes to :func:`reconcile_orders` instead.

        **State is written unconditionally**, which is the one deliberate difference from the
        base class. There, state is committed only after orders go out, which is right for an
        algorithm whose memory is its order history. Here the memory includes the fill price the
        stop is anchored to and how long a position has been held -- facts that must survive a
        run which correctly did nothing, and which a cron would otherwise lose on every quiet
        fire. (Rally Rotation has the opposite bug for the same reason: its eligibility window is
        empty because dashboard previews never reach ``execute``.)

        Order ids are written *as the reconciler places them*, not once it returns. A broker
        error partway through leaves the orders it already placed live at the broker, and ids
        that only landed on a clean return would be lost with the exception -- so the next run
        would read empty state and submit the whole book again.
        """
        state = dict(plan.state or {})
        state_key = algorithm_state_key(self.algorithm_id, getattr(config, "account_id", ""))

        def persist(order_ids: dict[str, str]) -> None:
            state[ORDER_IDS_KEY] = order_ids
            save_state(state_key, state)

        try:
            outcome = reconcile_orders(
                plan.desired_orders,
                brokerage,
                dict(state.get(ORDER_IDS_KEY) or {}),
                persist=persist,
                # An order cannot outlive the contract under it, and every contract this chooses
                # is at most ``max_dte`` out -- so anything entered longer ago than that is on an
                # expired option and cannot still be working.
                order_window_days=self.tuning(config).max_dte,
            )
        except Exception:
            # Whatever ``persist`` last wrote stands: it names every order that reached the
            # broker before the failure, which is exactly what the next run needs to pick up.
            logger.exception("Order reconciliation failed; recorded order ids are up to date")
            raise
        state[ORDER_IDS_KEY] = outcome["order_ids"]
        save_state(state_key, state)
        return {
            "strategy": plan.strategy,
            "mode": "lifecycle",
            "status": "ok",
            "equity": 0.0,
            "final_weights": {},
            "order_results": outcome["results"],
            "working_orders": outcome["working"],
            "state": state,
        }

    def signal_view(self, plan: AlgorithmPlan) -> SignalView:
        return signal_view(plan)


def _session_facts(now: datetime, cfg: OptionsMaxxingConfig) -> dict[str, Any]:
    """The run's market-time facts, so nothing downstream needs a clock."""
    moment = now.astimezone(MARKET_TZ) if now.tzinfo else now.replace(tzinfo=MARKET_TZ)
    today = moment.date()
    open_at = pd.Timestamp(datetime.combine(today, REGULAR_OPEN, tzinfo=MARKET_TZ))
    close_at = pd.Timestamp(datetime.combine(today, REGULAR_CLOSE, tzinfo=MARKET_TZ))
    open_minute = open_at.hour * 60 + open_at.minute
    close_minute = close_at.hour * 60 + close_at.minute
    raw_minute = moment.hour * 60 + moment.minute
    in_session = open_minute <= raw_minute <= close_minute
    return {
        "market_day": market_day(now),
        # Minute of the market day, **clamped into session hours**. The band is keyed on it,
        # because intraday volatility is a function of the clock -- large at the open, small at
        # midday -- not of elapsed time.
        #
        # Clamped because the raw clock is meaningless outside the session and silently emptied
        # the sample: at 00:21 the minute is 21, ``session_sigma`` keeps bars at or before minute
        # 21, every bar sits between 570 and 960, and so sixteen sessions of history produced a
        # sample of zero and the deck reported "no band" while the data sat right there. Outside
        # the session the band is shown as of the last close, which is the most recent complete
        # picture rather than a degenerate one.
        "minute": raw_minute if in_session else close_minute,
        # So the deck can say the band is a review of the last close rather than a live reading.
        "in_session": in_session,
        #: Epoch milliseconds, for comparing against a chain quote's own stamp.
        "now_ms": pd.Timestamp(moment).timestamp() * 1000.0,
        "fraction_remaining": session_fraction_remaining(
            pd.Timestamp(moment), open_time=open_at, close_time=close_at
        ),
    }


def _parse_time(value: str) -> time:
    hour, _, minute = str(value or "").partition(":")
    return time(int(hour or 0), int(minute or 0))


def _held_quantities(positions: dict[str, Any]) -> dict[str, int]:
    """Contracts actually held, keyed by underlying.

    The broker's own count, which is the only number an exit may be sized from: a partial fill,
    a hand-trimmed position or one opened outside this algorithm all leave the remembered
    intent saying something the account does not hold. Sizing the sell from memory produced an
    order the broker rejects -- and a rejected exit is an open position with no protection
    resting against it at all.
    """
    held: dict[str, int] = {}
    for symbol, quantity in (positions or {}).items():
        count = int(float(quantity or 0))
        if count <= 0 or not is_osi_symbol(symbol):
            continue
        try:
            held[parse_osi(symbol)["underlying"]] = count
        except ValueError:
            continue
    return held


def _held_contracts(positions: dict[str, Any]) -> dict[str, str]:
    """Option positions keyed by their underlying.

    Schwab reports options and equities in one map keyed by symbol, with nothing else marking
    the difference -- the shape of an OSI string is the only signal, which is why
    :func:`is_osi_symbol` exists.
    """
    held: dict[str, str] = {}
    for symbol, quantity in (positions or {}).items():
        if float(quantity or 0) <= 0 or not is_osi_symbol(symbol):
            continue
        try:
            held[parse_osi(symbol)["underlying"]] = str(symbol).upper()
        except ValueError:
            logger.warning("Options Maxxing ignoring unparseable position symbol %r", symbol)
    return held


def _volatility_gate(daily: pd.DataFrame, cfg: OptionsMaxxingConfig) -> tuple[bool, Check, float]:
    """This strategy needs movement, and not too much of it.

    Below the floor there is no excursion to predict and the premium is pure theta. Above the
    ceiling the premium already prices in a bigger move than the model is forecasting, so a
    correct prediction still loses.
    """
    annual = 0.0
    if daily is not None and len(daily) > cfg.volatility_window:
        returns = daily["close"].astype(float).pct_change().dropna().tail(cfg.volatility_window)
        annual = float(returns.std() * (252 ** 0.5)) if len(returns) >= 2 else 0.0
    ok = annual <= float(cfg.max_annual_volatility)
    return ok, Check(
        label="Volatility not excessive",
        ok=ok,
        value=f"{annual:.0%} annualised",
        limit=f"≤ {float(cfg.max_annual_volatility):.0%}",
        blocking=not ok,
    ), annual


def _premarket(context: AlgorithmContext, symbol: str) -> dict[str, Any] | None:
    """This morning's pre-market for one symbol, or ``None`` if it could not be read.

    Failure is not fatal and not silent: a symbol whose pre-market cannot be read simply does not
    trade today, because confirmation is required and absent confirmation is not confirmation.
    """
    reader = (context.extra or {}).get("premarket")
    if reader is None:
        return None
    try:
        return reader(symbol)
    except Exception as exc:
        logger.warning("Options Maxxing could not read pre-market for %s: %s", symbol, exc)
        return None


def _pick_contract(context, symbol, direction, session, cfg, spot=0.0, annual_volatility=0.0):
    reader = (context.extra or {}).get("option_chain")
    if reader is None:
        return None, None, [Check(
            label="Option chain available",
            ok=False,
            value="no chain provider bound",
            limit="a chain to choose a contract from",
            blocking=True,
        )]
    try:
        chain = reader(symbol, option_type=direction, min_dte=cfg.min_dte, max_dte=cfg.max_dte)
    except Exception as exc:
        logger.warning("Options Maxxing could not read the chain for %s: %s", symbol, exc)
        return None, None, [Check(
            label="Option chain available",
            ok=False, value=str(exc)[:80], limit="a chain the provider could return", blocking=True,
        )]
    as_of = datetime.fromisoformat(session["market_day"]).date()
    chain, estimated = fill_missing_deltas(
        chain, spot=spot, annual_volatility=annual_volatility, as_of=as_of,
    )
    best, candidate, checks = select_contract(chain, direction=direction, as_of=as_of, config=cfg)
    if estimated:
        # Said out loud, because it changes how much the chosen strike should be trusted.
        checks = [Check(
            label="Greeks estimated",
            ok=True,
            value=(
                "the chain returned none; delta computed from realised volatility "
                "(a provider greek is preferred when one is quoted)"
            ),
            gate=False,
        )] + checks
    return best, candidate, checks


def _estimate(
    contract, direction: str, underlying_now: float, levels: dict[str, float], exit_target: float,
    cfg, as_of: date, contracts: int = 1,
) -> dict[str, Any]:
    """The contract, its cost, and the price band this run expects to transact in.

    The whole point of reporting it is the last line: ``edge`` is the gap between the estimated
    exit and the estimated entry, and ``spread`` is what the market charges to make the round
    trip. If the spread is the larger of the two the strategy cannot pay for itself on that
    contract however well the direction is called, and no other number on the deck says so.
    """
    if contract is None or underlying_now <= 0:
        return {}

    units = max(int(contracts), 1)
    # The band's low is the *predicted* low, not the walk-in's current position. The band is a
    # statement about the session -- "this is the range the model expects" -- and it should not
    # collapse to the current price simply because the session is nearly over or has not started.
    # Where the bid actually sits is reported separately, on the Entry bid gate.
    entry = option_price_for(
        levels.get("predicted") or underlying_now,
        underlying_now=underlying_now, option_mark=contract.midpoint, delta=contract.delta,
    )
    bid_now = option_price_for(
        levels.get("bid") or underlying_now,
        underlying_now=underlying_now, option_mark=contract.midpoint, delta=contract.delta,
    )
    exit_underlying = (
        underlying_now * (1.0 + exit_target) if direction == CALL
        else underlying_now * (1.0 - exit_target)
    )
    exit_price = option_price_for(
        exit_underlying, underlying_now=underlying_now,
        option_mark=contract.midpoint, delta=contract.delta,
    )
    low, high = round(entry, 2), round(exit_price, 2)
    return {
        "contract": contract.osi_symbol,
        "contract_label": _contract_label(
            contract.strike, contract.option_type, contract.expiry, contract.delta
        ),
        "strike": contract.strike,
        "expiry": contract.expiry.isoformat(),
        "delta": contract.delta,
        "units": units,
        "mark": round(contract.midpoint, 2),
        "bid": contract.bid,
        "ask": contract.ask,
        "spread_pct": contract.spread_pct,
        "cost_per_contract": round(contract.midpoint * 100.0, 2),
        "cost_total": round(contract.midpoint * 100.0 * units, 2),
        "estimated_low": low,
        "estimated_high": high,
        "estimated_low_total": round(entry * 100.0 * units, 2),
        "estimated_high_total": round(exit_price * 100.0 * units, 2),
        # Derived from the *rounded* band, so "Est Profit" is always exactly the displayed band
        # times 100. Computing it from the unrounded prices left the two disagreeing by up to a
        # dollar, which invites the reader to go looking for a difference that is not there.
        "edge": round(high - low, 2),
        #: Gross, per the whole position. Commissions are not modelled anywhere in this codebase,
        #: so netting them here would have been the one place claiming a precision the rest of
        #: the system does not have.
        "expected_profit": round((high - low) * 100.0 * units, 2),
        #: The same figure for a single contract. This is what the economics of the *setup* are
        #: judged on -- see the "Worth trading" gate.
        "expected_profit_per_contract": round((high - low) * 100.0, 2),
        "spread": round(max(contract.ask - contract.bid, 0.0), 2),
        "predicted_underlying": round(float(levels.get("predicted") or 0.0), 4),
        "bid_underlying": round(float(levels.get("bid") or 0.0), 4),
        "bid_now": round(bid_now, 2),
        "exit_target": exit_target,
    }


def _session_open(intraday, market_day: str, fallback: float) -> float:
    """Today's opening price, from today's bars only.

    The lookback is stated in market minutes, so a 390-minute window at 09:35 spans yesterday's
    afternoon as well as this morning -- and ``bars.iloc[0]`` is then *yesterday's* open. Anchoring
    a prediction about today to that is not a rounding error: on a gap it moves the predicted low
    by the size of the gap.

    Falls back to the current price when today has no bars yet, which is right at the open: the
    first print of the session is the open.
    """
    if intraday is None or intraday.empty:
        return fallback
    stamps = pd.to_datetime(intraday["timestamp"], utc=True).dt.tz_convert(MARKET_TZ)
    today = intraday[stamps.dt.date.astype(str) == market_day]
    if today.empty:
        return fallback
    return float(today["open"].astype(float).iloc[0])


def _decision_minute(session: dict[str, Any], cfg: Any) -> int:
    """The minute the level sample is drawn at: never past the entry cutoff, never before 10:00."""
    close_minute = 16 * 60
    first_fire = 10 * 60
    cutoff = int(close_minute - float(cfg.entry_cutoff_fraction) * 390)
    if not session.get("in_session", True):
        return first_fire
    return max(min(int(session.get("minute") or first_fire), cutoff), first_fire)


def _estimate_row(
    contract, levels, outcomes, profit, ceiling, contracts, regime, cfg, *, as_of: date,
) -> dict[str, Any]:
    """What the deck needs to judge the setup, on the days it trades and the days it does not.

    Every field is reported whether or not an order goes out. "No trade today" says nothing about
    whether the setup was close or hopeless; the contract, its price, the levels it would have
    transacted between and the modelled profit say which.
    """
    return {
        "contract": contract.osi_symbol,
        # Built by the shared helper so a candidate and a held position read identically.
        # Open interest and the quoted spread are deliberately absent: they are the *gates*
        # "Liquid enough to trade" measures, and the panel already reports both against their
        # thresholds. Repeating them on the row said the same thing without the threshold.
        "contract_label": _contract_label(
            contract.strike, contract.option_type, contract.expiry, contract.delta
        ),
        "mark": contract.midpoint,
        "spread_pct": contract.spread_pct,
        "entry_underlying": levels["entry"],
        "target_underlying": levels["target"],
        "p_touch": levels["p_touch"],
        "p_target": levels["p_target"],
        "max_debit": ceiling,
        "expected_profit_per_contract": profit["per_contract"],
        "expected_profit": profit["total"],
        "bad_case": profit["bad"],
        "good_case": profit["good"],
        "contracts": contracts,
        "atr": regime.get("atr", 0.0),
        "vwap": regime.get("vwap", 0.0),
        "gap_atr": regime.get("gap_atr", 0.0),
        "volume_imbalance": regime.get("volume_imbalance", 0.0),
    }


def _contract_label(strike: float, option_type: str, expiry, delta: float) -> str:
    """One contract's name, in the terms a reader judges it by rather than as an OSI string.

    Shared so a held position and a candidate read identically. A held row used to print the
    raw ``USO   260916C00142000`` because its contract object is gone once the chain stops
    being fetched -- but every field in the label is recoverable from the symbol itself, and
    the delta is re-derived each run anyway.
    """
    label = f"${strike:g} {option_type} · {expiry:%d %b}"
    return f"{label} · delta {delta:+.2f}" if delta else label


def _held_estimate_row(memory, band, mark: float, exit_level: float, sell_ok: bool) -> dict[str, Any]:
    """What the deck needs to judge a held position, refreshed every run like the flat estimate.

    Two bands, because a held position is priced in two currencies and the reader needs both.
    The *premium* band is what the position is actually doing -- what it cost and what the
    resting sell order is asking right now -- and it is the one that belongs beside the mark.
    The *underlying* band is where that ask comes from: the level model's target for the stock,
    translated into premium through delta.

    This used to report the underlying band alone, against an entry hardcoded to zero because a
    held position has no entry left to make. That rendered as "$0.00 -> $161.01" next to a
    $7.20 mark -- an underlying-scale number in a field the reader reads as premium, with a
    placeholder for its other end.
    """
    fill_price = float(memory.get("fill_price", 0.0) or 0.0)
    # The resting sell order's price, as this run resolved it -- not the modelled ceiling. That
    # is what the position is asking, so it is what the band's far end should say.
    asking = float(memory.get("target", 0.0) or 0.0)
    contracts = max(int(memory.get("contracts", 1) or 1), 1)
    return {
        "contract": str(memory.get("contract", "")),
        "contract_label": _held_contract_label(memory),
        "fill_price": fill_price,
        "mark": mark,
        "unrealised_pct": (mark / fill_price - 1.0) if fill_price > 0 and mark > 0 else 0.0,
        # The premium band: what it cost, and what it is asking.
        "entry_premium": fill_price,
        "target_premium": asking or float(band.get("target", 0.0) or 0.0),
        # The underlying band behind it. ``entry_underlying`` is deliberately the price now
        # rather than zero: for a held position the interesting span is from here to the target.
        "entry_underlying": float(memory.get("underlying_now", 0.0) or 0.0),
        "target_underlying": exit_level,
        # What the resting sell order is worth against what the position cost, gross, for the
        # whole position -- the same reading as the flat row's, which prices the modelled move
        # for the contracts it would open. Reported rather than omitted: "what do I make if
        # this target fills" is the question a held row exists to answer.
        "expected_profit": max(asking - fill_price, 0.0) * 100.0 * contracts,
        "band_source": str(band.get("source") or "none"),
        "band_sample": int(band.get("sample", 0)),
        "sell_ok": sell_ok,
        "sessions_held": int(memory.get("sessions_held", 0) or 0),
        "gate_failed_streak": int(memory.get("gate_failed_streak", 0) or 0),
    }


def _split_sessions(intraday, market_day: str):
    """``(history, today)`` -- past sessions and this one, in the shape :mod:`.band` wants.

    Sigma is a claim about *other* sessions. Leaving today in the history measures the day
    against itself, which drags the band toward whatever has already happened this morning and
    makes a genuine breakout read as ordinary.
    """
    if intraday is None or intraday.empty:
        empty = pd.DataFrame(columns=["ts", "open", "close", "day", "minute"])
        return empty, empty
    frame = intraday.copy()
    stamps = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(MARKET_TZ)
    frame["ts"] = stamps
    frame["day"] = stamps.dt.date
    frame["minute"] = stamps.dt.hour * 60 + stamps.dt.minute
    today_key = date.fromisoformat(market_day)
    return frame[frame["day"] < today_key], frame[frame["day"] == today_key]


def _previous_close(history) -> float:
    """The last print of the most recent completed session, for the gap."""
    if history is None or history.empty:
        return 0.0
    last_day = history["day"].max()
    session = history[history["day"] == last_day].sort_values("ts")
    return float(session.iloc[-1]["close"]) if len(session) else 0.0


def _held_exit_target(intraday, session, cfg, underlying_now: float, daily,
                      *, direction: str = CALL) -> float:
    """The target *level* for a position already open, from the same model that opened it.

    Recomputed each run rather than remembered, so a position taken in a quiet session is not
    still asking a quiet session's price two days later. It reuses ``conditional_levels`` for the
    same reason the entry does: one model, one set of quantiles, and no second definition of
    "how far can this travel" that could drift away from the first.

    ``direction`` comes from the position's own memory. Defaulting it would put a held put's
    target *above* spot -- the level it was bought to profit from falling away from -- and the
    exit would then ratchet toward a price that means the trade lost.
    """
    history, _today = _split_sessions(intraday, session["market_day"])
    atr = average_true_range(daily, int(cfg.atr_days)) if daily is not None else 0.0
    if atr <= 0:
        return 0.0
    levels = conditional_levels(
        history, minute=_decision_minute(session, cfg), price=underlying_now,
        session_open=_session_open(intraday, session["market_day"], underlying_now),
        atr=atr, config=cfg, direction=direction,
    )
    return float(levels.get("target", 0.0))


def _option_band_for(
    osi, context, cfg, session,
    *, under_now: float, delta: float, mark: float, under_translation,
):
    """The entry/target band for a chosen contract, in premium, from its own price history.

    Graceful by construction: if the ``option_history`` capability is missing, the fetch fails,
    or the sample is too thin, :func:`.option_band.choose_band` falls back to the underlying-delta
    translation (``under_translation``), so band prediction never takes the entry or exit down
    with it. ``mark`` doubles as the option's session-open proxy when its own bars have no print
    for today yet -- that only affects the ``distance_from_open`` state, never the order price.
    """
    reader = (context.extra or {}).get("option_history")
    option_bars = None
    if reader is not None:
        try:
            raw = reader(str(osi).upper())
            option_bars = prepare_option_bars(raw) if raw is not None and not raw.empty else None
        except Exception as exc:  # noqa: BLE001 - band prediction must never break the plan
            logger.warning("Options Maxxing could not read option history for %s: %s", osi, exc)
    if option_bars is not None and not option_bars.empty:
        option_bars["tmp_day"] = pd.to_datetime(option_bars["ts"]).dt.date
        session_open = mark
        today_open = option_bars[option_bars["tmp_day"] == date.fromisoformat(session["market_day"])]
        if not today_open.empty:
            session_open = float(today_open.iloc[0]["open"]) or mark
        option_bars = option_bars.drop(columns=["tmp_day"])
    else:
        session_open = mark
    proxy = type("_C", (), {"delta": delta, "midpoint": mark})()
    return choose_band(
        option_bars, minute=_decision_minute(session, cfg), option_mark=mark,
        session_open=session_open, config=cfg, max_hold=int(cfg.max_hold_sessions) or 1,
        underlying_translation=under_translation, contract=proxy, underlying_now=under_now,
    )


def _sell_ok(daily, today, price: float, cfg, *, direction: str = CALL) -> bool:
    """Whether the run gate is still open, re-read on the sales side of a held position.

    ``_plan_one`` short-circuits before the entry gates for a held position, so the regime has to
    be checked here rather than assumed -- a position's bracket must not keep asking a premium
    target the market is no longer expected to pay.

    ``direction`` is the one the position was *opened* on, read from memory rather than
    re-proposed: a held put whose symbol has since turned bullish has not become a call, it has
    become wrong, and that is the stop's business rather than the gate's.

    ``for_exit=True`` -- only the multi-day trend (``Above/Below the trend``) can close this gate
    here; same-day noise (VWAP, the opening gap) is reported but not acted on. See ``regime``'s
    docstring for the measured reason.
    """
    eligible, _, _ = regime_gates(
        daily, today, price=price, config=cfg, direction=direction, for_exit=True,
    )
    return bool(eligible)


def _refresh_held(memory, held_contract, context, session, cfg) -> dict[str, Any]:
    """Bring a held position's memory up to date: its mark, and how long it has been held.

    ``sessions_held`` is counted in market days from the fill rather than in runs, for the same
    reason every other clock in this codebase is: a run count makes the deadline a function of
    the cron expression, so editing the schedule would silently redefine "two sessions".
    """
    memory = dict(memory)
    memory.setdefault("contract", held_contract)
    memory.setdefault("contracts", 1)
    mark = float(context.latest_prices.get(held_contract, 0.0) or 0.0)
    if mark > 0:
        memory["mark"] = mark
    # The broker's own average entry price, which is the only account of what this position
    # actually cost. Recorded on every run rather than only when missing, so a partial fill or a
    # second lot -- both of which move the average -- are picked up rather than frozen at
    # whatever the first run saw.
    broker_cost = float((context.cost_basis or {}).get(held_contract, 0.0) or 0.0)
    if broker_cost > 0:
        memory["fill_price"] = broker_cost
    elif not memory.get("fill_price"):
        # No cost basis and nothing remembered: opened outside this algorithm, state was lost, or
        # the brokerage cannot report one. The mark is the only anchor left, and anchoring the
        # stop to it is conservative only while the mark sits below the true cost -- so this is a
        # fallback worth seeing in the log rather than a normal path.
        memory["fill_price"] = mark
        memory.setdefault("filled_day", session["market_day"])
        logger.warning(
            "Options Maxxing found %s held with no cost basis from the broker and no recorded "
            "fill; anchoring the stop to the mark instead",
            held_contract,
        )
    filled_day = str(memory.get("filled_day") or session["market_day"])
    memory["filled_day"] = filled_day
    try:
        memory["sessions_held"] = sessions_since(filled_day, datetime.fromisoformat(session["market_day"]))
    except ValueError:
        memory["sessions_held"] = 0
    # Delta is re-derived every run, not carried from the fill.
    #
    # It translates an underlying target into a premium one, and it is not a property of the
    # trade -- it is a property of where the underlying sits *now*. A USO 142 call six days out
    # is delta 0.90 at spot 150 and delta 0.10 at spot 134, so a delta frozen at entry
    # overstates the target premium by 4% while the trade works and by 373% once it has gone
    # badly wrong. That error runs the dangerous way: the position asks an impossible price
    # exactly when it should be conceding, and the deadline is then the only thing that closes
    # it. Derived from the contract's terms and the underlying's realised volatility -- the
    # same Black-Scholes fallback ``fill_missing_deltas`` uses when Schwab will not quote one,
    # and the only route available here, since a held symbol's chain is no longer fetched.
    previous = float(memory.get("delta", 0.0) or 0.0)
    current = _recover_delta(held_contract, context, session, cfg)
    if current:
        memory["delta"] = current
        if previous and abs(current - previous) > 0.05:
            logger.info(
                "Options Maxxing re-priced %s delta %.3f -> %.3f as the underlying moved",
                held_contract, previous, current,
            )
    elif not previous:
        logger.warning(
            "Options Maxxing has no delta for %s and could not derive one; its exit target will "
            "sit at the mark until the underlying can be priced",
            held_contract,
        )
    memory["underlying_now"] = _underlying_price(held_contract, context)
    memory["state"] = HELD
    return memory


def _held_contract_label(memory: dict[str, Any]) -> str:
    """The held contract's label, rebuilt from its OSI symbol when the chain is long gone."""
    osi = str(memory.get("contract", ""))
    try:
        parsed = parse_osi(osi)
    except Exception:  # noqa: BLE001 - an unreadable symbol is its own best label
        return osi
    return _contract_label(
        float(parsed["strike"]), str(parsed["option_type"]), parsed["expiry"],
        float(memory.get("delta", 0.0) or 0.0),
    )


def _underlying_price(osi: str, context) -> float:
    """The held contract's underlying price, for the deck's underlying band."""
    try:
        underlying = str(parse_osi(osi)["underlying"]).upper()
    except Exception:  # noqa: BLE001 - an unreadable symbol has no underlying to price
        return 0.0
    return float((getattr(context, "latest_prices", None) or {}).get(underlying, 0.0) or 0.0)


def _recover_delta(osi: str, context, session, cfg) -> float:
    """Black-Scholes delta for a held contract whose stored one is missing.

    Priced off the underlying's own realised volatility over ``volatility_window`` sessions,
    which is what the contract-selection path falls back to as well, so a recovered delta and a
    freshly quoted one mean the same thing.
    """
    try:
        parsed = parse_osi(osi)
    except Exception:  # noqa: BLE001 - an unreadable symbol simply has no delta to recover
        return 0.0
    underlying = str(parsed["underlying"]).upper()
    # Read defensively: recovery is a best-effort repair, so a context that cannot answer
    # leaves the delta missing rather than failing the run.
    spot = float((getattr(context, "latest_prices", None) or {}).get(underlying, 0.0) or 0.0)
    daily = (getattr(context, "daily_bars_by_symbol", None) or {}).get(underlying)
    if spot <= 0 or daily is None or getattr(daily, "empty", True):
        return 0.0
    closes = daily["close"].astype(float)
    window = max(int(cfg.volatility_window), 2)
    returns = closes.pct_change().dropna().tail(window)
    if returns.empty:
        return 0.0
    annual_vol = float(returns.std()) * math.sqrt(TRADING_DAYS_PER_YEAR)
    if annual_vol <= 0:
        return 0.0
    market_day = date.fromisoformat(session["market_day"])
    years = max((parsed["expiry"] - market_day).days, 0) / 365.0
    if years <= 0:
        return 0.0
    return float(black_scholes_delta(
        spot, float(parsed["strike"]), years, annual_vol, str(parsed["option_type"])
    ))


def _signal(outcome) -> dict[str, Any]:
    """One symbol's row, as JSON-able plain data -- the plan is persisted and rendered."""
    memory = outcome.memory or {}
    estimate = outcome.estimate or {}
    return {
        "state": outcome.state,
        "headline": outcome.headline,
        "checks": [asdict(check) for check in outcome.checks],
        "direction": estimate.get("direction") or memory.get("direction", ""),
        "contract": estimate.get("contract") or memory.get("contract", ""),
        "fill_price": memory.get("fill_price", 0.0),
        "mark": memory.get("mark") or estimate.get("mark", 0.0),
        "premarket_change": estimate.get("premarket_change"),
        "estimate": estimate,
    }


def _reason(signals: dict[str, dict[str, Any]]) -> str:
    """Why nothing happened, when nothing did -- the first blocking gate across the symbols."""
    if any(signal.get("state") in (BIDDING, HELD) for signal in signals.values()):
        return ""
    for signal in signals.values():
        for check in signal.get("checks") or []:
            if check.get("blocking"):
                # The measurement, not just the gate's name. A bare label reads as a statement
                # of fact -- "Pre-market has enough prints" -- when it is the thing that failed.
                label, value = str(check.get("label", "")), str(check.get("value", ""))
                return f"{label}: {value}" if value else label
    return "no symbol confirmed a direction"
