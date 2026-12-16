"""Tuning for Options Maxxing.

A bull-regime, pullback-entry, rebound-exit long-call strategy. Three gates decide whether a
candidate trades: is the bull thesis intact, are the entry and target levels ones comparable
sessions actually reached, and does the base case pay through the full greeks.

Everything not here is a constant below -- window lengths, tolerances, the ATR period -- because
none of those is a decision anyone would make differently. The measurements behind these defaults
are in ``docs/options-maxxing.md``; the reasoning is on each field.

Two pairs read together and should be set together. ``entry_reach`` and ``exit_reach`` are both
"the share of comparable sessions that reached this level", so they are probabilities you can
reason about rather than offsets. ``entry_patience`` and ``exit_patience`` are both "how
stubbornly this side holds its price as its clock runs out", higher being more patient -- and they
are deliberately asymmetric, because an unfilled entry costs only the opportunity while an unsold
position at the deadline is sold at whatever is offered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...common.config_utils import as_float

VOLATILITY_WINDOW = 20
INTRADAY_BAR_MINUTES = 5

#: Anti-churn on re-pricing a resting order, as a fraction of the wanted price and of the spread.
#: The larger applies. The spread term is what makes this work on an illiquid contract: 2% of a
#: $1.27 option is 2.5 cents, which on a market quoted 1.20/1.35 is a sixth of the spread -- a
#: move the market cannot distinguish, and re-placing for it is a round trip that buys nothing.
REPRICE_MIN_PRICE_FRACTION = 0.02
REPRICE_MIN_SPREAD_FRACTION = 0.25

#: How far from ``target_delta`` a strike may sit and still be considered.
DELTA_TOLERANCE = 0.08
#: Delta distances compete in buckets of this size, so strikes equally close to the target are
#: decided on liquidity rather than on a third decimal place.
DELTA_BUCKET = 0.05

#: Largest fraction the resting entry bid may move in one run. ``entry_patience`` bounds the
#: *session-long* curve, but the ceiling it walks toward is the contract's own quoted mid, and
#: on a thin contract that can itself jump between runs -- a stale print catching up, not a real
#: repricing. Verified live on USO: the ratchet's own ``given_up`` moved from 0.141 to 0.151
#: between two runs, a smooth step, while the resting bid jumped $8.07 to $10.27, which
#: given_up alone cannot explain. A real gap still gets there, just over more than one run.
ENTRY_MAX_REPRICE_PCT = 0.15

#: Per consecutive run the sell-side bull-regime re-check reads closed, the fraction of the
#: remaining gap to the mark given up -- ``_held`` treats a closed gate as a fast-forwarded
#: deadline, reusing that same converge-to-the-mark step rather than a separate branch. A
#: geometric decay, so it only ever gets arbitrarily close, never snaps, and resets to zero the
#: moment the gate reopens: a brief flicker nudges the price a little rather than pricing the
#: exit as if the thesis had already failed. Set to match the old run-counted version's walk
#: speed (five sixths of the gap survives each run), verified live on GLD and USO.
SELL_GATE_CONCESSION_RATE = 1.0 / 6.0

#: How far past ``min_dte`` to ask the chain for.
#:
#: A monthly expiry inside the search lands in the same delta bucket as the weekly and then wins
#: the liquidity tiebreak on parked open interest -- and it is the worse contract. Measured live
#: at delta 0.75 on a $1,500 cap: IBIT's 10-day expiry bought 5 contracts for $174 of edge per 1%
#: move against $51 of two-day theta, while the 24-day monthly bought 3 for $100 against $20. At
#: a fixed dollar cap the same delta costs more premium the further out you go, so every dollar
#: controls less underlying.
CHAIN_DTE_SPAN = 11

#: The trend stack, and the ATR window. Conventional values, and none of them is a decision
#: anyone made differently on purpose -- 20/50 is the standard pair and 14 is Wilder's.
REGIME_FAST_MA_DAYS = 20
REGIME_SLOW_MA_DAYS = 50
ATR_DAYS = 14
#: Minutes that define the opening range.
OPENING_RANGE_MINUTES = 30
#: How close a past session's position-versus-open must be to today's to count as comparable,
#: and how many sessions of intraday history the samples are drawn from.
BUCKET_TOLERANCE = 0.01
#: Latest an entry may still be armed, as a share of the session remaining. An entry that fills
#: at the close has no session left to rebound in.
ENTRY_CUTOFF_FRACTION = 0.25
#: Oldest a chain quote may be. This codebase has already been burned by a stale one.
MAX_QUOTE_AGE_SECONDS = 300.0
#: Implied-volatility assumptions, in points. The base case eases as a move plays out; the bad
#: case firms, which is how a correct-looking entry still loses.
IV_EASE_BASE = -1.0
IV_FIRM_BAD = 1.0


@dataclass(frozen=True)
class OptionsMaxxingConfig:
    # Ordered by how much each one moves the outcome, most consequential first. Related knobs
    # stay adjacent where their importance is comparable.

    #: Loss cap as a fraction of the debit. Zero disables the stop entirely, and the bracket
    #: becomes a lone profit target -- the earlier default here, on the reasoning that premium
    #: falls on theta and implied volatility with the directional case still intact, so a stop
    #: struck off the fill can cut a winner for reasons unrelated to the thesis. A hard floor is
    #: worth the tradeoff anyway: with the stop disabled, a held position's only defense is the
    #: deadline's converge-to-market, which does not fire until ``max_hold_sessions`` is up --
    #: a real reversal inside that window otherwise rides all the way down unchecked. 50% is
    #: loose enough to survive ordinary theta/IV drift without acting as a tight trailing stop.
    stop_loss_pct: float = 0.5

    #: Sessions to hold before the deadline exit takes over. It also sets the horizon the target
    #: is priced over -- the run available grows with the hold -- so the two cannot be set apart.
    #: Tried at 4 on the full-August walk-forward after the sell-side regime-gate fix: worse than
    #: 6 on that data (77.8% win / +$125 vs 92.9% win / +$1,215), driven by one GLD position that
    #: landed on a real one-day drop and hit its stop under the shorter horizon's different entry
    #: timing. One month is not enough to call either value "correct" -- back to 6 pending a
    #: proper sweep across hold lengths.
    max_hold_sessions: int = 6

    #: The delta to aim the strike at. Higher earns more per point of underlying move, costs
    #: premium that is mostly intrinsic, and buys a contract fewer people trade.
    target_delta: float = 0.8

    #: Where the entry sits, as the share of comparable sessions that reached it. Lower is a
    #: deeper, cheaper entry that fills less often. Lowered from 0.55: the sweep found a
    #: shallower entry (0.35) beat a deeper one (0.75) on total P/L ($259 vs $184); 0.40 leans
    #: the same direction.
    entry_reach: float = 0.40

    #: Where the exit sits, as the share of comparable *pulled-back* sessions that reached it.
    #: Lower is more ambitious and reached less often. Lowered from 0.42: the single-knob sweep
    #: found an easier target (0.30) beat a harder one (0.70) on total P/L ($134 vs -$24); 0.35
    #: leans the same direction without the smaller sample the extreme carried.
    exit_reach: float = 0.35

    #: How stubbornly the buy holds its price as the session runs out; higher is more patient.
    #: The patient side by design: chasing a rising ask turns a pullback trade into a momentum
    #: one, and an unfilled entry costs only the opportunity. It never crosses the mark. Raised
    #: from 1.5: the sweep found more patience (3.0) beat less (0.5) on total P/L ($144 vs -$60);
    #: 2.0 leans the same direction without the smaller trade count the extreme carried.
    entry_patience: float = 2.0

    #: How stubbornly the sell holds its ask as the deadline approaches; higher is more patient.
    #: The impatient side by design: a position reaching its deadline unsold is sold at whatever
    #: is offered, so conceding early is cheaper than conceding at gunpoint. Raised from 0.7:
    #: this was the single biggest reliable lever in both sweeps -- holding firmer (1.5) more
    #: than doubled total P/L over the impatient default ($230 vs $89 solo; the combo that raised
    #: only this, hold-length and reach -- leaving delta untouched -- was the best-supported
    #: result of the whole combo sweep at $484 on a real 17-trade sample, not one lucky fill).
    exit_patience: float = 1.5

    #: Share of the modelled gain the sell limit asks for on the day of entry. Asking for part
    #: of the move is what makes the exit executable rather than theoretical.
    exit_gain_share: float = 0.70

    #: Smallest predicted move worth opening for, in dollars per contract, gross of commission.
    #: The strictest gate in the set, and the one that decides how often this trades at all.
    min_profit_per_contract: float = 15.0

    #: Sessions the dip and run quantiles are learned from. Long enough that one exceptional
    #: stretch cannot set the tail, since a short window is read back out as a forecast.
    level_lookback_days: int = 80

    #: Smallest trend strength a candidate must carry, in the symbol's own sigma. A threshold,
    #: not a rank: it means the same on a quiet symbol as on a violent one.
    min_trend_strength: float = 0.50

    #: The same threshold on the short side, and deliberately not the mirror of it. Direction is
    #: proposed by this one signed measure and nothing else, so the two thresholds are the whole
    #: neutral band: a symbol scoring between ``-min_bear_trend_strength`` and
    #: ``+min_trend_strength`` proposes no direction and arms nothing. Failing the bull test is
    #: therefore never the same statement as passing the bear one.
    #:
    #: Deeper than the long side by default, for three measured reasons. Pooled over 9 ETFs and
    #: 25,326 sessions, a trend score at or below -0.5σ bought only 0.25--0.69pp of extra
    #: downside excursion over the same symbol's baseline while the *upside* excursion grew just
    #: as fast -- the ratio of mean adverse-to-favourable excursion never clears 1.14 anywhere on
    #: the short side. Equity drift is positive, so a bear reading fights the baseline rather
    #: than riding it. And put skew makes the contract richer at the same delta, so the same
    #: predicted move clears ``min_profit_per_contract`` less often. Only past roughly -1.5σ does
    #: P(adverse move > 4%) separate from the unconditional rate (37--39% against 24%).
    min_bear_trend_strength: float = 1.50

    #: A call may only open on a symbol Rally Rotation ranks in its top N among the call board,
    #: by Rally Rotation's own score and gates (see :mod:`.rally`). Zero turns the gate off.
    #: Entry only: a held position keeps its own exit logic whatever the ranking does next, and
    #: puts are never gated by it -- a rally ranking says nothing about a short.
    rally_top_n: int = 0

    #: Nearest expiry to trade. Under a week the theta curve is steepest.
    min_dte: int = 10

    #: Open interest floor -- whether a resting order finds a counterparty at all. It does not
    #: catch cost; that is ``max_spread_pct``.
    min_open_interest: int = 100

    #: Ceiling on the quoted spread, as a fraction of the mid. The entry rests and never
    #: crosses, but the exit has to get out and the stop is denominated in premium.
    max_spread_pct: float = 0.06

    #: Largest opening gap *against the thesis* still an ordinary session, in ATR. One knob for
    #: both sides: it is read as a floor on gap-down for a call and a ceiling on gap-up for a put,
    #: because "adverse" is what the gate actually means and which end that is follows from the
    #: direction. The favourable end stays unguarded either way -- for a call an up-gap predicts a
    #: *smaller* subsequent pullback (corr -0.156 IBIT, -0.118 GLD), so it is merely harder to fill
    #: into, which the touch probability already prices.
    #:
    #: It briefly had a separate ``max_gap_up_atr`` twin for the put side. Measured across 6,336
    #: SMH ticks the put-side reading blocked 2% of them and was the *only* blocker on 0 -- every
    #: session it refused was already refused by the trend gates, which is two names for one
    #: filter.
    gap_atr: float = 1.0

    #: Ceiling on annualised realised volatility. Past it the premium already prices a bigger
    #: move than the model forecasts, so a correct call still loses.
    max_annual_volatility: float = 0.80

    #: How far the wrong way price must travel past the fast average before a held position's
    #: thesis counts as broken, in ATR. Zero is a strict crossing, which is what this gate has
    #: always been on the way out.
    #:
    #: Exit only. An entry-side twin was tried and cut: the crossing would partition the space if
    #: it were proposing a direction, but it is a veto on a direction ``trend_strength`` has
    #: already proposed, and the two disagree on about 1% of sessions -- so a band there guarded
    #: against a case that cannot arise. On the way out it guards a real one. SMH on 2026-08-27
    #: closed 0.80% (+0.30 ATR) above its 20d average on a single bounce session, closed the gate,
    #: and forced a put out at -41% that was -18% the next session and -4% three later; the same
    #: contract was bought back four sessions on, 16% cheaper. A downtrend crossing back over its
    #: own average is that trend's ordinary behaviour, not evidence against it.
    #:
    #: Zero by default because it changes the long side too, and that side has measured thresholds
    #: this has not earned yet. Swept, not assumed.
    exit_trend_band_atr: float = 0.0

    # ── derived ──────────────────────────────────────────────────────
    # Views of the fields above, exposed as properties so call sites read exactly as they did
    # while the configurable surface stays small. None of these is read from saved config:
    # ``load_tuning`` walks dataclass fields, and a property is not one.

    @property
    def regime_fast_ma_days(self) -> int:
        return REGIME_FAST_MA_DAYS

    @property
    def regime_slow_ma_days(self) -> int:
        return REGIME_SLOW_MA_DAYS

    @property
    def atr_days(self) -> int:
        return ATR_DAYS

    @property
    def opening_range_minutes(self) -> int:
        return OPENING_RANGE_MINUTES

    @property
    def bucket_tolerance(self) -> float:
        return BUCKET_TOLERANCE

    @property
    def entry_cutoff_fraction(self) -> float:
        return ENTRY_CUTOFF_FRACTION

    @property
    def max_quote_age_seconds(self) -> float:
        return MAX_QUOTE_AGE_SECONDS

    @property
    def iv_change_base(self) -> float:
        return IV_EASE_BASE

    @property
    def iv_change_bad(self) -> float:
        return IV_FIRM_BAD

    @property
    def max_dte(self) -> int:
        return self.min_dte + CHAIN_DTE_SPAN

    @property
    def volatility_window(self) -> int:
        return VOLATILITY_WINDOW

    @property
    def intraday_bar_minutes(self) -> int:
        return INTRADAY_BAR_MINUTES

    @property
    def required_daily_bars(self) -> int:
        """Enough history for the slowest of the daily measures, plus room for short months."""
        return max(self.regime_slow_ma_days, self.atr_days, VOLATILITY_WINDOW) + 10

    @property
    def required_intraday_minutes(self) -> int:
        """Enough sessions to build the band, not one.

        One session was right when the only intraday reading was today's open. The band averages
        the same minute-of-day across ``level_lookback_days`` past sessions, so a 390-minute
        window leaves it with a sample of one. Found in a live run that priced a signal from a
        one-session sample.
        """
        return 390 * (max(int(self.level_lookback_days), 1) + 1)


# =========================================================================================
# Per-symbol budgets: what each name may spend, rather than one number for all of them.
# =========================================================================================

#: Where the budget board lives inside this algorithm's config section --
#: ``algorithms.options_maxxing.plan``, read and written through ``/api/algorithm-config`` like
#: every other knob. Same key Dippy DCA uses for the same reason: a nested structure needs its
#: own reader, and the Tune screen renders it through a purpose-built editor.

#: Ceiling on one symbol's budget, in dollars per position -- and the amount a full-size
#: bubble on the Tune board represents, since a bubble's radius goes as
#: ``sqrt(amount / MAX_ITEM_AMOUNT)``. Those are the same number on purpose: a ceiling set far
#: above the values actually used renders every one of them as a dot, which is what a $25,000
#: ceiling did to an ordinary $1,000 position. Measured against the deployed config -- at delta
#: 0.8 a GLD contract runs $1,300-$1,900, so a few contracts is $2,000-$8,000 and $5,000 puts a
#: real position in the middle of the scale.
MAX_ITEM_AMOUNT = 5_000.0

#: The directions a budget can be set for. ``put`` is declared but not yet tradable -- the
#: level model measures a dip-then-rebound and the regime gate is one-sided, so nothing can act
#: on a put budget until both are mirrored. Declared anyway because the *shape* is what makes
#: adding them config rather than a rewrite: every consumer already keys on direction, so the
#: put side arrives as a populated bucket instead of a new code path.
BUCKETS = ("call", "put")


def sanitize_plan(plan: dict[str, Any] | None, universe: set[str]) -> dict[str, Any]:
    """Normalize a budget board and keep only symbols present in the configured universe.

    An absent or empty plan sanitizes to empty buckets -- never a built-in default, which would
    let clearing the board leave the algorithm still trading. A symbol with no budget is a
    symbol that does not trade, which is what makes the board the whole statement of what this
    algorithm may do rather than a filter layered over a separate list.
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
                "amount": min(max(as_float(item.get("amount"), default=0.0), 0.0), MAX_ITEM_AMOUNT),
            })
        sanitized[bucket] = {"amount": sum(item["amount"] for item in items), "items": items}

    return sanitized


def symbol_budget(plan: dict[str, Any] | None, symbol: str, direction: str) -> float:
    """This symbol's budget for one direction, in dollars. 0.0 when the board omits it.

    Dollars rather than a contract count because dollars are what a long option actually risks:
    it cannot lose more than its premium, so the budget *is* the loss cap, and it means the same
    thing on a $17 premium as on a $2.50 one. A contract count does not -- the same unit on two
    symbols is a six-fold difference in money at risk, and it drifts again as premium moves.
    That is also why there is no separate notional ceiling: a per-symbol dollar budget already
    says everything a global dollar cap could, per symbol rather than once for all of them.

    Zero is meaningful rather than a missing value: a symbol absent from the board is one this
    algorithm may not open a position in.
    """
    bucket = (plan or {}).get(str(direction).strip().lower()) or {}
    wanted = str(symbol).strip().upper()
    for item in bucket.get("items") or []:
        if str(item.get("symbol", "")).strip().upper() == wanted:
            return max(as_float(item.get("amount"), default=0.0), 0.0)
    return 0.0
