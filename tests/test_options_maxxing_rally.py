"""Options Maxxing's rally gate: Rally Rotation's own ranking, applied to the call board."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.algorithms.options_maxxing.config import OptionsMaxxingConfig
from src.algorithms.options_maxxing.rally import rally_ranks, rally_settings, required_daily_bars

MARKET_DAY = "2026-07-01"


def daily(drift: float, n: int = 160, end: str = "2026-06-30", wobble: float = 0.004) -> pd.DataFrame:
    """``n`` completed sessions ending the day before ``MARKET_DAY``, compounding at ``drift``.

    A small alternating wobble keeps the volatility estimate off zero without changing the trend.
    """
    steps = np.full(n, drift) + wobble * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    close = 100.0 * np.cumprod(1.0 + steps)
    stamps = pd.bdate_range(end=end, periods=n, tz="UTC") + pd.Timedelta(hours=21)
    return pd.DataFrame({
        "timestamp": stamps, "open": close, "high": close, "low": close, "close": close,
        "volume": 1_000_000.0,
    })


def config(**rally_tuning) -> SimpleNamespace:
    """Rally Rotation tuned the way it is deployed: one 20-day horizon, smoothed over 5 days."""
    tuning = {"w_nano": 0, "w_micro": 0, "w_meso": 0, "w_macro": 1, "macro_days": 20,
              "score_ema_days": 5, "vol_ceiling": 0.5, **rally_tuning}
    return SimpleNamespace(algorithm_configs={"rally_rotation": tuning})


def test_the_strongest_eligible_names_rank_first() -> None:
    bars = {"FAST": daily(0.004), "MID": daily(0.002), "SLOW": daily(0.0008), "DOWN": daily(-0.002)}
    ranks = rally_ranks(config(), bars, list(bars), MARKET_DAY)

    assert [ranks[s]["rank"] for s in ("FAST", "MID")] == [1, 2]
    assert ranks["FAST"]["score"] > ranks["MID"]["score"] > ranks["SLOW"]["score"]
    # Rally Rotation's own entry floor: rising, but below the universe median, so not a pick.
    assert ranks["SLOW"]["rank"] == 0
    assert "median" in ranks["SLOW"]["reason"]


def test_a_falling_name_is_unranked_and_says_why() -> None:
    bars = {"UP": daily(0.003), "DOWN": daily(-0.002)}
    ranks = rally_ranks(config(), bars, list(bars), MARKET_DAY)

    assert ranks["DOWN"]["rank"] == 0
    assert ranks["DOWN"]["eligible"] is False
    # The first gate a falling name fails is the trend line, and the reason names it.
    assert "average" in ranks["DOWN"]["reason"]


def test_todays_forming_bar_cannot_reorder_the_ranking() -> None:
    bars = {"FAST": daily(0.004), "MID": daily(0.002), "SLOW": daily(0.0008)}
    before = rally_ranks(config(), bars, list(bars), MARKET_DAY)

    # A +40% print on the session still in progress -- the kind of half-formed bar a 5-minute
    # cron sees. Rally Rotation decides on closes, so this must not move SLOW anywhere.
    spike = bars["SLOW"].iloc[[-1]].copy()
    spike["timestamp"] = pd.Timestamp(f"{MARKET_DAY} 15:00", tz="UTC")
    spike[["open", "high", "low", "close"]] = float(bars["SLOW"]["close"].iloc[-1]) * 1.4
    bars["SLOW"] = pd.concat([bars["SLOW"], spike], ignore_index=True)

    after = rally_ranks(config(), bars, list(bars), MARKET_DAY)
    assert {s: r["rank"] for s, r in after.items()} == {s: r["rank"] for s, r in before.items()}


def test_too_little_history_is_ineligible_rather_than_ranked() -> None:
    bars = {"OLD": daily(0.003), "WEAK1": daily(0.0005), "WEAK2": daily(0.0004), "NEW": daily(0.01, n=40)}
    ranks = rally_ranks(config(), bars, list(bars), MARKET_DAY)

    assert ranks["NEW"]["rank"] == 0
    assert ranks["OLD"]["rank"] == 1


def test_the_ranking_uses_rally_rotations_saved_tuning_on_the_call_board() -> None:
    settings = rally_settings(config(macro_days=15), ["GLD", "QQQ"])

    assert settings.macro_days == 15
    assert settings.risk_on_universe == ["GLD", "QQQ"]
    assert settings.defensive_universe == []
    # One bar deeper than Rally Rotation's own need, for today's partial bar that is dropped.
    assert required_daily_bars(config(), ["GLD"]) == rally_settings(config(), ["GLD"]).required_daily_bars + 1


def test_the_gate_is_off_unless_configured() -> None:
    assert OptionsMaxxingConfig().rally_top_n == 0
