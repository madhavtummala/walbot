"""Build the ``tools/_optcache`` files the Options Maxxing backtest tools read.

The cache itself is data and stays gitignored; this script is what regenerates it. It replaces the
earlier ``_optcache/fetch.py`` + ``fetch_options.py``, which lived inside the ignored directory and
were lost with it.

Schwab serves no historical option *chains*, but it does serve a contract's own price history by
OSI symbol, for as long as that contract has traded -- in practice a few months, and only for the
minutes a trade printed. So the cache pins one expiry per underlying and fetches every strike in a
wide in-the-money band around today's spot, which is where the ratchet's delta target lands as the
underlying moves through the window.

Writes, per symbol, into ``--out``:

* ``{SYM}_daily.csv``      -- two years of daily bars (for gates, ATR and the rally ranking)
* ``{SYM}_intraday5.csv``  -- as many 5-minute bars as Schwab serves (about seven months)
* ``{SYM}_optstrikes.csv`` -- ``strike, oi, file`` for each cached call strike (``--expiry`` only)
* ``{SYM}_C_{strike}.csv`` -- that strike's 5-minute bars

Every intraday timestamp is the bar's *end*, matching the bar store, because the backtest merges
these files with stored bars and a five-minute offset would never dedupe.

Needs a Schwab token, so it runs where the deployment's credentials are -- the container:

    docker exec -i walbot python - --out /data/optcache --expiry 2026-12-18 \\
        --options QQQ XBI --daily QQQ GLD USO SLV XBI KRE XRT IBIT XSD < tools/options_maxxing_fetch.py
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from src.connectors.http import _bearer_auth_header, _request_json
from src.connectors.market.schwab import PRICE_HISTORY_URL, _candles_to_bars
from src.connectors.market.schwab_options import fetch_option_chain
from src.connectors.sources import MARKET_CATEGORY, _schwab_token
from src.core.config import get_config
from src.core.options import CALL

logger = logging.getLogger("optcache_fetch")

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def _history(token: str, symbol: str, params: dict) -> pd.DataFrame:
    payload = _request_json(
        "schwab", MARKET_CATEGORY, PRICE_HISTORY_URL,
        {"symbol": symbol, "needExtendedHoursData": "false", "needPreviousClose": "false", **params},
        headers=_bearer_auth_header(token),
    )
    return _candles_to_bars(payload)


def _minute_bars(token: str, symbol: str, days: int, interval: int = 5) -> pd.DataFrame:
    end = datetime.now(timezone.utc)
    bars = _history(token, symbol, {
        "frequencyType": "minute", "frequency": interval,
        "startDate": int((end - timedelta(days=days)).timestamp() * 1000),
        "endDate": int(end.timestamp() * 1000),
    })
    if bars.empty:
        return bars
    bars = bars.copy()
    # Schwab stamps a bar at its start; the store (and so the backtest) keys it by its end.
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True) + pd.Timedelta(minutes=interval)
    return bars[COLUMNS]


def _daily_bars(token: str, symbol: str) -> pd.DataFrame:
    bars = _history(token, symbol, {
        "periodType": "year", "period": 2, "frequencyType": "daily", "frequency": 1,
    })
    return bars[COLUMNS] if not bars.empty else bars


def fetch(config, out: str, *, daily: list[str], options: list[str], expiry: date | None,
          intraday_days: int, band: tuple[float, float]) -> None:
    os.makedirs(out, exist_ok=True)
    token = _schwab_token(config, MARKET_CATEGORY)
    if not token:
        raise SystemExit("No Schwab token configured -- run this where the deployment's credentials are.")

    for symbol in sorted(set(daily) | set(options)):
        frame = _daily_bars(token, symbol)
        frame.to_csv(os.path.join(out, f"{symbol}_daily.csv"), index=False)
        print(f"{symbol}: {len(frame)} daily bars")

    for symbol in options:
        intraday = _minute_bars(token, symbol, intraday_days)
        intraday.to_csv(os.path.join(out, f"{symbol}_intraday5.csv"), index=False)
        print(f"{symbol}: {len(intraday)} 5m bars since {intraday['timestamp'].min() if len(intraday) else '-'}")
        if expiry is None:
            continue

        # Only the one expiry's date: a whole chain for a liquid ETF overflows Schwab's response.
        dte = max((expiry - date.today()).days, 0)
        chain = [
            c for c in fetch_option_chain(config, symbol, option_type=CALL, min_dte=max(dte - 1, 0), max_dte=dte + 1)
            # Filtered here as well as in the request: a put at the same strike would otherwise
            # be written over the call's file under the same name.
            if c.expiry == expiry and c.option_type == CALL
        ]
        if not chain:
            print(f"{symbol}: no {expiry} calls listed")
            continue
        spot = float(intraday["close"].iloc[-1]) if len(intraday) else 0.0
        low, high = band
        picked = [c for c in chain if spot and low * spot <= c.strike <= high * spot]
        rows = []
        for contract in picked:
            bars = _minute_bars(token, contract.osi_symbol, intraday_days)
            if bars.empty:
                continue
            name = f"{symbol}_C_{contract.strike:g}.csv"
            bars.to_csv(os.path.join(out, name), index=False)
            rows.append({"strike": contract.strike, "oi": int(contract.open_interest or 0), "file": name})
        pd.DataFrame(rows, columns=["strike", "oi", "file"]).to_csv(
            os.path.join(out, f"{symbol}_optstrikes.csv"), index=False,
        )
        bars_total = sum(len(pd.read_csv(os.path.join(out, r["file"]))) for r in rows)
        print(f"{symbol}: {len(rows)} of {len(picked)} {expiry} call strikes have history, {bars_total} bars")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "_optcache"))
    parser.add_argument("--expiry", type=date.fromisoformat, default=None,
                        help="Option expiry to cache, e.g. 2026-12-18. Omit to fetch bars only.")
    parser.add_argument("--options", nargs="*", default=[], help="Underlyings to cache 5m bars and options for.")
    parser.add_argument("--daily", nargs="*", default=[], help="Extra symbols needing daily bars only (the rally universe).")
    parser.add_argument("--intraday-days", type=int, default=220)
    parser.add_argument("--band", nargs=2, type=float, default=(0.70, 1.02),
                        help="Strike range as fractions of spot. Wide and in the money: delta targets drift as spot moves.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    fetch(get_config(), args.out, daily=args.daily, options=args.options, expiry=args.expiry,
          intraday_days=args.intraday_days, band=tuple(args.band))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
