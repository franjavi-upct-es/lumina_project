"""Seed a deterministic "house account" demo narrative into the real stores.

Run with::

    uv run python -m scripts.seed_demo            # seed
    uv run python -m scripts.seed_demo --reset    # wipe demo rows first (default)

The story mirrors the frontend demo layer (frontend/src/api/demo/dataset.ts):
an account opened on 1972-01-03 with $10,000, compounding through every major
market regime to a multi-million-dollar book today, plus a trained-agent
snapshot and a handful of completed backtests. After seeding, the live API
serves this narrative:

  * GET /api/portfolio/history  → the decades-long equity curve (Timescale)
  * GET /api/agent/status       → a confident, ungated decision + attention
  * GET /api/agent/history      → recent decisions
  * GET /api/backtest/runs      → completed runs (Timescale)
  * GET /api/backtest/results/<id> → run result incl. equity_curve (Redis)
  * GET /api/data/ohlcv/<tkr>   → recent bars (Timescale)

Note: /api/portfolio reads the broker (not Timescale), so the live snapshot
stays at the paper-broker default; the dashboard's demo layer fills the
position book. That is the intended "real history + synthetic positions" blend.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
from datetime import UTC, datetime, timedelta

import numpy as np

from backend.data_engine.storage.redis_cache import get_redis_cache
from backend.data_engine.storage.timescale import OHLCVRow, get_timescale_store

# ── Narrative constants (kept in step with the frontend dataset) ────────────
INCEPTION = datetime(1972, 1, 3, tzinfo=UTC)
INITIAL_CAPITAL = 10_000.0
MONTHLY_DRIFT = 1.0132
MONTHLY_VOL = 0.052
CASH_FRACTION = 0.06
SEED = 0x1972

BOOK = [
    ("SPY", 548.0, 0.30),
    ("AAPL", 229.0, 0.16),
    ("MSFT", 430.0, 0.14),
    ("NVDA", 126.0, 0.13),
    ("GOOGL", 178.0, 0.10),
    ("AMZN", 188.0, 0.09),
    ("QQQ", 480.0, 0.08),
]

# (start, end, monthly_shock) crisis windows layered onto the drift.
CRISES = [
    (
        datetime(1973, 1, 1, tzinfo=UTC),
        datetime(1974, 10, 1, tzinfo=UTC),
        -0.06,
    ),
    (
        datetime(1987, 10, 1, tzinfo=UTC),
        datetime(1987, 12, 1, tzinfo=UTC),
        -0.18,
    ),
    (
        datetime(2000, 3, 1, tzinfo=UTC),
        datetime(2002, 10, 1, tzinfo=UTC),
        -0.035,
    ),
    (
        datetime(2008, 9, 1, tzinfo=UTC),
        datetime(2009, 3, 1, tzinfo=UTC),
        -0.085,
    ),
    (datetime(2020, 2, 1, tzinfo=UTC), datetime(2020, 4, 1, tzinfo=UTC), -0.15),
    (
        datetime(2022, 1, 1, tzinfo=UTC),
        datetime(2022, 10, 1, tzinfo=UTC),
        -0.03,
    ),
]


def _shock(ts: datetime) -> float:
    return sum(s for start, end, s in CRISES if start <= ts <= end)


def _add_month(ts: datetime) -> datetime:
    year, month = ts.year + (ts.month // 12), (ts.month % 12) + 1
    return ts.replace(year=year, month=month)


def build_equity_series() -> list[tuple[datetime, float]]:
    """Monthly equity points 1972 → now (deterministic)."""
    rng = random.Random(SEED)
    now = datetime.now(UTC)
    series: list[tuple[datetime, float]] = []
    value = INITIAL_CAPITAL
    ts = INCEPTION
    while ts <= now:
        step = MONTHLY_DRIFT + _shock(ts) + rng.gauss(0, 1) * MONTHLY_VOL
        value = max(INITIAL_CAPITAL * 0.4, value * step)
        series.append((ts, round(value, 2)))
        ts = _add_month(ts)
    return series


def daily_tail(
    series: list[tuple[datetime, float]], days: int = 400
) -> list[tuple[datetime, float]]:
    """Densify the final stretch to daily points so short ranges look live."""
    rng = random.Random(SEED ^ 0xDA17)
    end_val = series[-1][1]
    start_val = end_val / 1.18
    now = datetime.now(UTC)
    out: list[tuple[datetime, float]] = []
    # geometric path landing exactly on end_val
    raw = [math.exp(rng.gauss(0, 1) * 0.011) for _ in range(days - 1)]
    growth = math.prod(raw)
    adjust = (end_val / start_val / growth) ** (1 / (days - 1))
    v = start_val
    for i in range(days):
        ts = now - timedelta(days=days - i)
        out.append((ts, round(v, 2)))
        if i < days - 1:
            v *= raw[i] * adjust
    out[-1] = (now, end_val)
    return out


async def seed_portfolio_history(store, reset: bool) -> tuple[float, float]:
    monthly = build_equity_series()
    daily = daily_tail(monthly)
    if reset:
        async with store._conn() as conn:
            await conn.execute("DELETE FROM portfolio_history")
    for ts, equity in [*monthly[:-1], *daily]:
        await store.insert_portfolio_record(
            ts, equity, round(equity * CASH_FRACTION, 2)
        )
    current = daily[-1][1]
    peak = max(v for _, v in monthly + daily)
    return current, peak


async def seed_ohlcv(store, reset: bool, days: int = 500) -> int:
    if reset:
        async with store._conn() as conn:
            await conn.execute(
                "DELETE FROM ohlcv WHERE ticker = ANY($1::text[])",
                [t for t, _, _ in BOOK],
            )
    now = datetime.now(UTC)
    rows: list[OHLCVRow] = []
    for ticker, ref, _ in BOOK:
        rng = random.Random(hash(ticker) & 0xFFFFFFFF)
        close = ref * (0.7 + rng.random() * 0.2)
        for i in range(days):
            ts = now - timedelta(days=days - i)
            open_ = close
            close = round(open_ * (1 + (rng.random() - 0.48) * 0.03), 2)
            rows.append(
                OHLCVRow(
                    time=ts,
                    ticker=ticker,
                    open=round(open_, 2),
                    high=round(
                        max(open_, close) * (1 + rng.random() * 0.012), 2
                    ),
                    low=round(
                        min(open_, close) * (1 - rng.random() * 0.012), 2
                    ),
                    close=close,
                    volume=int(2_000_000 + rng.random() * 8_000_000),
                )
            )
    return await store.insert_ohlcv_batch(rows)


async def seed_agent(redis) -> None:
    # 3×3 row-stochastic cross-modal matrix → marginal per-modality weights.
    matrix = np.array(
        [[0.62, 0.23, 0.15], [0.28, 0.54, 0.18], [0.19, 0.21, 0.60]]
    )
    matrix = matrix / matrix.sum(axis=1, keepdims=True)
    weights = (matrix.mean(axis=0) / matrix.mean(axis=0).sum()).astype(
        np.float32
    )

    last_action = {
        "ts": datetime.now(UTC).isoformat(),
        "final_action": 0.42,
        "uncertainty": 0.27,
        "gate_active": False,
        "consecutive_vetoes": 0,
    }
    await redis.client.set("agent:last_action", json.dumps(last_action))
    await redis.client.set("state:attention:SPY", weights.tobytes())

    rng = random.Random(0xA9E7)
    await redis.client.delete("agent:history")
    now = datetime.now(UTC)
    for i in range(40):
        entry = {
            "ts": (now - timedelta(minutes=5 * i)).isoformat(),
            "action": round((rng.random() - 0.45) * 1.4, 3),
            "uncertainty": round(0.15 + rng.random() * 0.4, 3),
            "gate_active": rng.random() > 0.88,
            "ticker": "SPY",
        }
        await redis.client.rpush("agent:history", json.dumps(entry))


def backtest_equity_curve(
    seed: int, total_return: float, points: int = 120
) -> list[dict]:
    rng = random.Random(seed)
    start, end = 100_000.0, 100_000.0 * (1 + total_return)
    raw = [math.exp(rng.gauss(0, 1) * 0.018) for _ in range(points - 1)]
    growth = math.prod(raw)
    adjust = (end / start / growth) ** (1 / (points - 1))
    now = datetime.now(UTC)
    v = start
    curve = []
    for i in range(points):
        curve.append(
            {
                "time": (now - timedelta(days=points - i)).isoformat(),
                "equity": round(v, 2),
            }
        )
        if i < points - 1:
            v *= raw[i] * adjust
    curve[-1]["equity"] = round(end, 2)
    return curve


DEMO_BACKTESTS = [
    ("bt_spy_momentum", 0.184, 1.62, 0.097),
    ("bt_tech_basket", 0.276, 1.41, 0.153),
    ("bt_meanrev_qqq", 0.092, 0.88, 0.061),
    ("bt_allweather", 0.061, 1.12, 0.034),
]


async def seed_backtests(store, redis) -> int:
    for run_id, ret, sharpe, dd in DEMO_BACKTESTS:
        await store.upsert_backtest_run(run_id, "completed", sharpe, dd, ret)
        result = {
            "status": "completed",
            "sharpe": sharpe,
            "max_drawdown": dd,
            "total_return": ret,
            "failure_reason": None,
            "equity_curve": backtest_equity_curve(
                hash(run_id) & 0xFFFFFFFF, ret
            ),
        }
        await redis.client.set(
            f"backtest:result:{run_id}", json.dumps(result), ex=30 * 24 * 3600
        )
    return len(DEMO_BACKTESTS)


async def main(reset: bool) -> None:
    store = get_timescale_store()
    redis = get_redis_cache()
    await store.connect()
    await redis.connect()
    try:
        current, peak = await seed_portfolio_history(store, reset)
        await redis.client.set("portfolio:peak_equity", str(peak))
        bars = await seed_ohlcv(store, reset)
        await seed_agent(redis)
        n_bt = await seed_backtests(store, redis)
        print("✓ Demo seed complete:")
        print(
            f"  • portfolio history seeded (current ≈ ${current:,.0f}, peak ≈ ${peak:,.0f})"
        )
        print(f"  • {bars} OHLCV bars across {len(BOOK)} tickers")
        print("  • agent status + 40 history entries + attention weights")
        print(f"  • {n_bt} completed backtests (with equity curves)")
        print(
            "Start the API (make dev) and open the dashboard to see the live narrative."
        )
    finally:
        await store.disconnect()
        await redis.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Seed the Lumina demo narrative."
    )
    parser.add_argument(
        "--no-reset",
        dest="reset",
        action="store_false",
        help="append instead of wiping existing demo rows first",
    )
    parser.set_defaults(reset=True)
    args = parser.parse_args()
    asyncio.run(main(args.reset))
