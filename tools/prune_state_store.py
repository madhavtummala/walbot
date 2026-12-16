"""Drop cached rows the current config can no longer use.

Every section here is a cache, so nothing it deletes is lost: an entry is dropped when the
thing that would serve or regenerate it is gone -- a provider no longer in the config, a symbol
no longer in the universe, a backtest whose config fingerprint can no longer be produced.

Idempotent: running it twice is a no-op, because every step is expressed as "make the store
look like this" rather than "apply this change". ``--dry-run`` prints the plan and writes
nothing. Take a copy of the file first regardless; this deletes rows.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import duckdb

from src.core.config import get_config
from src.data.state_store import STATE_DUCKDB_PATH


def prune(connection: Any, *, dry_run: bool) -> list[str]:
    config = get_config()
    universe = sorted(set(config.symbols))
    report: list[str] = []

    def run(sql: str, params: list[Any] | None = None) -> int:
        if dry_run:
            return 0
        connection.execute(sql, params or [])
        return 0

    # -- backtest_cache: a cache with no eviction ---------------------------------------
    # Every entry is keyed by a hash of the config it was computed under, so an entry whose
    # config has changed is not stale -- it is unreachable, and will sit there forever.
    row = connection.execute("select value from app_state where key = 'backtest_cache'").fetchone()
    if row:
        cache = json.loads(row[0])
        items = cache.get("items") or {}
        if items:
            report.append(f"  clear   backtest_cache  ({len(items)} items, {len(row[0]) / 1e6:.1f} MB)")
            cache["items"] = {}
            run(
                "update app_state set value = ?, updated_at = now() where key = 'backtest_cache'",
                [json.dumps(cache, sort_keys=True)],
            )

    # -- market_bars: symbols outside the tradable universe ------------------------------
    stale = connection.execute(
        "select symbol, count(*) from market_bars where symbol not in (select unnest(?)) "
        "group by 1 order by 1", [universe]).fetchall()
    if stale:
        total = sum(count for _, count in stale)
        report.append(f"  delete  market_bars  {total:,} rows for {[s for s, _ in stale]}")
        run("delete from market_bars where symbol not in (select unnest(?))", [universe])

    # -- api_cache: providers the config no longer names ---------------------------------
    # The provider order is the authority on who gets asked; a cached payload from anyone else
    # can never be served, because the lookup is keyed by provider.
    live = {p.lower() for p in (
        list(config.eod_market_data_provider_order or [])
        + list(config.intraday_market_data_provider_order or [])
    )}
    dead = connection.execute(
        "select provider, count(*) from api_cache where lower(provider) not in (select unnest(?)) "
        "group by 1 order by 1", [sorted(live)]).fetchall()
    if dead:
        report.append(f"  delete  api_cache  {sum(n for _, n in dead):,} rows from {[p for p, _ in dead]} "
                      f"(configured: {sorted(live)})")
        run("delete from api_cache where lower(provider) not in (select unnest(?))", [sorted(live)])

    # -- sentiment_records: no configured provider to refresh them -----------------------
    if not (config.sentiment_data_provider_order or []):
        count = connection.execute("select count(*) from sentiment_records").fetchone()[0]
        if count:
            report.append(f"  delete  sentiment_records  {count} rows (no sentiment provider configured)")
            run("delete from sentiment_records")

    # -- dividends: symbols outside the universe -----------------------------------------
    count = connection.execute(
        "select count(*) from dividends where symbol not in (select unnest(?))", [universe]).fetchone()[0]
    if count:
        report.append(f"  delete  dividends  {count} rows outside the universe")
        run("delete from dividends where symbol not in (select unnest(?))", [universe])

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and write nothing.")
    parser.add_argument("--no-compact", action="store_true",
                        help="Skip the CHECKPOINT that reclaims freed pages on disk.")
    args = parser.parse_args()

    connection = duckdb.connect(str(STATE_DUCKDB_PATH), read_only=args.dry_run)
    report = prune(connection, dry_run=args.dry_run)

    print(f"{'PLAN (nothing written)' if args.dry_run else 'APPLIED'} -- {STATE_DUCKDB_PATH}")
    print("\n".join(report) if report else "  nothing to do")

    if not args.dry_run and not args.no_compact:
        # DuckDB does not return freed pages to the filesystem on DELETE alone.
        connection.execute("CHECKPOINT")
    connection.close()


if __name__ == "__main__":
    main()
