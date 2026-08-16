"""Unit tests for the Timescale storage gateway."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from backend.data_engine.storage.timescale import TimescaleStore


class FakeConnection:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.calls.append((query, args))
        return self.rows

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        self.calls.append((query, args))
        return self.rows[0] if self.rows else None

    async def execute(self, query: str, *args: Any) -> str:
        self.calls.append((query, args))
        return "INSERT 0 1"


def _row() -> dict[str, Any]:
    return {
        "time": datetime(2024, 1, 2, 14, 30, tzinfo=UTC),
        "open": Decimal("100.10"),
        "high": Decimal("101.20"),
        "low": Decimal("99.90"),
        "close": Decimal("100.80"),
        "volume": Decimal("1234"),
        "vwap": Decimal("100.70"),
        "trade_count": Decimal("42"),
    }


def _patch_connection(
    monkeypatch: pytest.MonkeyPatch,
    store: TimescaleStore,
    conn: FakeConnection,
) -> None:
    @asynccontextmanager
    async def fake_conn() -> AsyncIterator[FakeConnection]:
        yield conn

    monkeypatch.setattr(store, "_conn", fake_conn)


@pytest.mark.asyncio
async def test_get_historical_window_rows_returns_plain_dicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = TimescaleStore()
    conn = FakeConnection([_row()])
    _patch_connection(monkeypatch, store, conn)
    start = datetime(2024, 1, 2, 14, 0, tzinfo=UTC)
    end = datetime(2024, 1, 2, 15, 0, tzinfo=UTC)

    rows = await store.get_historical_window_rows("AAPL", start, end, freq="5m")

    assert rows == [_row()]
    query, args = conn.calls[0]
    assert "time_bucket" in query
    assert args == (timedelta(minutes=5), "AAPL", start, end)


@pytest.mark.asyncio
async def test_get_historical_window_preserves_polars_dataframe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = TimescaleStore()
    conn = FakeConnection([_row()])
    _patch_connection(monkeypatch, store, conn)
    start = datetime(2024, 1, 2, 14, 0, tzinfo=UTC)
    end = datetime(2024, 1, 2, 15, 0, tzinfo=UTC)

    df = await store.get_historical_window("AAPL", start, end, freq="1m")

    assert df.to_dicts() == [_row()]
    assert conn.calls[0][1] == (timedelta(minutes=1), "AAPL", start, end)


@pytest.mark.asyncio
async def test_arena_run_storage_owns_insert_and_lookup_sql(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = uuid4()
    created_at = datetime(2024, 2, 1, tzinfo=UTC)
    row = {
        "run_id": run_id,
        "status": "pending",
        "ticker": "SPY",
        "start_date": created_at,
        "end_date": created_at + timedelta(days=1),
        "n_trajectories": 2,
        "mc_seeds": [1, 2],
        "playback_multiplier": 1.0,
        "created_at": created_at,
        "completed_at": None,
        "failure_reason": None,
    }
    store = TimescaleStore()
    conn = FakeConnection([row])
    _patch_connection(monkeypatch, store, conn)

    await store.insert_arena_run(
        run_id=run_id,
        status="pending",
        ticker="SPY",
        start_date=row["start_date"],
        end_date=row["end_date"],
        n_trajectories=2,
        mc_seeds=[1, 2],
        playback_multiplier=1.0,
        created_at=created_at,
    )
    result = await store.get_arena_run(run_id)

    assert result == row
    insert_query, insert_args = conn.calls[0]
    assert "INSERT INTO arena_runs" in insert_query
    assert insert_args[0] == run_id
    select_query, select_args = conn.calls[1]
    assert "FROM arena_runs WHERE run_id = $1" in select_query
    assert select_args == (run_id,)


@pytest.mark.asyncio
async def test_arena_decision_query_keeps_pagination_parameterized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = uuid4()
    store = TimescaleStore()
    conn = FakeConnection([])
    _patch_connection(monkeypatch, store, conn)

    await store.get_arena_decisions(
        run_id,
        trajectory_id=7,
        limit=25,
        offset=50,
    )

    query, args = conn.calls[0]
    assert "trajectory_id = $2" in query
    assert "LIMIT $3 OFFSET $4" in query
    assert args == (run_id, 7, 25, 50)
