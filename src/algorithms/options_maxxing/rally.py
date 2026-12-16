"""Which call-board symbols Rally Rotation would hold today, by Rally Rotation's own score.

A call is only worth buying on a name that is actually leading. Rather than a second momentum
model, this asks Rally Rotation's: the same features, the same cross-sectional score and the
same absolute-momentum gates, read from Rally Rotation's own saved tuning so the two cannot
drift apart. Only the universe differs -- it is the call board here, since those are the names
this algorithm can trade options on.

Ranked on *completed* sessions only. Rally Rotation decides once a day; a ranking recomputed
from a half-formed bar every five minutes would let a name flicker in and out of the top on
intraday noise, which is exactly the start-date sensitivity that score was rebuilt to remove.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Any

import pandas as pd

from ...core.interfaces import MARKET_TZ
from ..rally_rotation.algorithm import RallyRotationAlgorithm
from ..rally_rotation.config import MIN_ENTRY_SCORE, RallyRotationConfig
from ..rally_rotation.gates import blocking, entry_checks
from ..rally_rotation.scoring import base_scores, compute_features


def rally_settings(config: Any, symbols: list[str]) -> RallyRotationConfig:
    """Rally Rotation's saved tuning, pointed at ``symbols`` instead of its own universe.

    No defensive sleeve: it only matters to Rally Rotation for where idle money goes, and here
    there is no idle money -- a name either qualifies for a call or it does not.
    """
    settings = RallyRotationAlgorithm(config).tuning(config)
    return replace(settings, risk_on_universe=list(symbols), defensive_universe=[])


def _completed(bars: Any, market_day: str) -> pd.DataFrame:
    """Daily bars from sessions before ``market_day`` -- today's bar is still forming."""
    if not isinstance(bars, pd.DataFrame) or bars.empty or "timestamp" not in bars:
        return pd.DataFrame()
    days = pd.to_datetime(bars["timestamp"], utc=True).dt.tz_convert(MARKET_TZ).dt.date
    return bars[days < date.fromisoformat(market_day)]


def rally_ranks(
    config: Any,
    daily_bars_by_symbol: dict[str, Any],
    symbols: list[str],
    market_day: str,
) -> dict[str, dict[str, Any]]:
    """Per symbol: its rank among the eligible names (0 when ineligible), score, and why not.

    Eligibility is Rally Rotation's ``entry_checks`` plus its entry floor (a score at or above
    the universe median), so "rank 2" here means what it would mean in Rally Rotation itself.
    """
    if not symbols:
        return {}
    settings = rally_settings(config, symbols)
    features = {
        symbol: compute_features(symbol, _completed(daily_bars_by_symbol.get(symbol), market_day), settings)
        for symbol in symbols
    }
    scored = base_scores(features, settings)

    rows: dict[str, dict[str, Any]] = {}
    for symbol in symbols:
        row = scored.get(symbol, {})
        score = float(row.get("base_score", 0.0))
        failed = blocking(entry_checks(row, settings))
        reason = ""
        if failed is not None:
            reason = f"{failed.label}: {failed.value}"
        elif score < MIN_ENTRY_SCORE:
            reason = f"score {score:+.2f} below the universe median"
        rows[symbol] = {"score": score, "eligible": not reason, "reason": reason, "rank": 0}

    eligible = sorted((s for s in symbols if rows[s]["eligible"]), key=lambda s: -rows[s]["score"])
    for position, symbol in enumerate(eligible, start=1):
        rows[symbol]["rank"] = position
    return rows


def required_daily_bars(config: Any, symbols: list[str]) -> int:
    """Daily depth the ranking needs -- one more than Rally Rotation's, for today's partial bar."""
    return rally_settings(config, symbols).required_daily_bars + 1
