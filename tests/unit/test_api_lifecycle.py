"""Focused tests for API-managed background task lifecycles."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.api import main
from backend.execution.broker.base import AccountSnapshot


@pytest.mark.asyncio
async def test_portfolio_logger_recovers_after_transient_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = AsyncMock()
    broker.get_account.side_effect = [
        RuntimeError("broker unavailable"),
        AccountSnapshot(
            equity=101_000.0,
            cash=51_000.0,
            buying_power=202_000.0,
            positions={},
        ),
    ]
    store = AsyncMock()
    sleep_delays: list[float] = []

    async def controlled_sleep(delay: float) -> None:
        sleep_delays.append(delay)
        if len(sleep_delays) == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(main.asyncio, "sleep", controlled_sleep)

    with pytest.raises(asyncio.CancelledError):
        await main._portfolio_logger_task(
            store,
            broker,
            interval_seconds=60.0,
        )

    assert broker.get_account.await_count == 2
    store.insert_portfolio_record.assert_awaited_once()
    assert sleep_delays == [5.0, 60.0]


@pytest.mark.asyncio
async def test_auto_backfill_propagates_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep = AsyncMock(side_effect=asyncio.CancelledError)
    monkeypatch.setattr(main.asyncio, "sleep", sleep)

    with pytest.raises(asyncio.CancelledError):
        await main._auto_backfill_task(AsyncMock())


@pytest.mark.asyncio
@pytest.mark.parametrize("auto_backfill", [False, True])
async def test_lifespan_owns_and_cleans_up_its_tasks(
    monkeypatch: pytest.MonkeyPatch,
    auto_backfill: bool,
) -> None:
    redis = AsyncMock()
    store = AsyncMock()
    listener = AsyncMock()
    broker = MagicMock()
    portfolio_started = 0
    portfolio_stopped = 0
    backfill_started = 0
    backfill_stopped = 0

    async def wait_for_cancel(*_args, **_kwargs) -> None:
        nonlocal portfolio_started, portfolio_stopped
        portfolio_started += 1
        try:
            await asyncio.Event().wait()
        finally:
            portfolio_stopped += 1

    async def backfill_wait_for_cancel(*_args, **_kwargs) -> None:
        nonlocal backfill_started, backfill_stopped
        backfill_started += 1
        try:
            await asyncio.Event().wait()
        finally:
            backfill_stopped += 1

    settings = SimpleNamespace(
        AUTO_BACKFILL_ON_STARTUP=auto_backfill,
        PORTFOLIO_LOG_INTERVAL_SECONDS=60.0,
    )
    monkeypatch.setattr(main, "configure_logging", MagicMock())
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "get_redis_cache", lambda: redis)
    monkeypatch.setattr(main, "get_timescale_store", lambda: store)
    monkeypatch.setattr(main, "get_broker", lambda _settings: broker)
    monkeypatch.setattr(
        main, "LocalKillSwitchListener", lambda _redis: listener
    )
    monkeypatch.setattr(main, "_portfolio_logger_task", wait_for_cancel)
    monkeypatch.setattr(main, "_auto_backfill_task", backfill_wait_for_cancel)

    for _ in range(2):
        async with main.lifespan(MagicMock()):
            await asyncio.sleep(0)

    assert portfolio_started == 2
    assert portfolio_stopped == 2
    assert backfill_started == (2 if auto_backfill else 0)
    assert backfill_stopped == (2 if auto_backfill else 0)
    assert redis.connect.await_count == 2
    assert redis.disconnect.await_count == 2
    assert store.connect.await_count == 2
    assert store.disconnect.await_count == 2
    assert listener.start.await_count == 2
    assert listener.stop.await_count == 2
