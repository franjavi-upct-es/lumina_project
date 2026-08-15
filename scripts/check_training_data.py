# scripts/check_training_data.py
"""Pre-flight: verify TimescaleDB actually has data before a historical run.

The Spartan curriculum's ``--use-historical`` mode silently falls back to
synthetic episodes when the store is empty or the configured tickers have no
bars (``HistoricalEpisodeGenerator._real_episode`` retries a few times and then
yields a synthetic random walk). A run started against an empty DB therefore
*succeeds* but trains on noise. This script makes that failure mode loud:

* exits 0 when ``ohlcv_1m`` is reachable and non-empty (and, if ``--tickers``
  is given, every requested ticker is present), and
* exits 1 with an actionable message otherwise.

Usage
-----
    python -m scripts.check_training_data
    python -m scripts.check_training_data --tickers ^GSPC SPY

Exit codes
----------
0 — DB reachable and has bars for the requested tickers
1 — DB unreachable, empty, or missing one of the requested tickers
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from loguru import logger

from backend.config.logging import configure_logging
from backend.data_engine.storage.timescale import get_timescale_store


async def _check(tickers: list[str] | None) -> int:
    store = get_timescale_store()
    try:
        available = await store.list_tickers()
    except Exception as exc:  # connection refused, missing table, etc.
        logger.error(
            "Cannot reach TimescaleDB to verify training data: {}. "
            "Is the database up and migrated? (`make up` / `make migrate`)",
            exc,
        )
        return 1
    finally:
        await store.disconnect()

    if not available:
        logger.error(
            "TimescaleDB is reachable but ohlcv_1m is empty. Backfill price "
            "history first, e.g. `make backfill-yfinance`, before a historical run."
        )
        return 1

    if tickers:
        missing = [t for t in tickers if t not in available]
        if missing:
            logger.error(
                "Requested ticker(s) {} have no bars in ohlcv_1m. "
                "Available (top {}): {}. Backfill the missing tickers or adjust "
                "TICKERS before running the encoder stage.",
                missing,
                len(available),
                available,
            )
            return 1

    logger.success(
        "Training data OK: {} ticker(s) present in ohlcv_1m{}.",
        len(available),
        f"; requested {tickers} all present" if tickers else "",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Verify TimescaleDB has training data."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="If given, require each of these tickers to be present in ohlcv_1m.",
    )
    args = parser.parse_args(argv)
    return asyncio.run(_check(args.tickers))


if __name__ == "__main__":
    sys.exit(main())
