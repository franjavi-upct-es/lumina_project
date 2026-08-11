# backend/api/main.py
"""FastAPI application factory.

We assemble the app via a factory function rather than a top-level
``app = FastAPI(...)`` so that test code can construct fresh instances
with overridden dependencies. The module-level ``app`` at the bottom is
the production entry point that uvicorn (and the Dockerfile CMD) target.

Lifespan handling
=================
The async ``lifespan`` context manager wires up startup and shutdown:

* On startup we configure logging, pre-connect to Redis and TimescaleDB
  (catching misconfiguration before the first request rather than on
  it), and start the :class:`LocalKillSwitchListener` so the in-process
  kill-switch latch (audit finding 3.2) stays synchronized with the
  Redis canonical state.
* On shutdown we close both connections cleanly and stop the listener.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from backend.api.deps import get_broker
from backend.api.middleware import ObservabilityMiddleware
from backend.api.routes import (
    agent,
    arena,
    backtest,
    data,
    monitoring,
    portfolio,
    risk,
)
from backend.config.constants import API_VERSION, TARGET_TICKERS
from backend.config.logging import configure_logging
from backend.config.settings import get_settings
from backend.data_engine.collectors.yfinance_collector import YFinanceCollector
from backend.data_engine.storage.redis_cache import get_redis_cache
from backend.data_engine.storage.timescale import (
    TimescaleStore,
    get_timescale_store,
)
from backend.execution.broker.base import BaseBroker
from backend.execution.safety.kill_switch import LocalKillSwitchListener


async def _auto_backfill_task(ts: TimescaleStore) -> None:
    """Auto-download yfinance data to ensure the database is ready for users."""
    try:
        await asyncio.sleep(5)
        end = datetime.now(UTC)
        start = end - timedelta(days=30)
        df = await ts.get_historical_window("SPY", start, end, freq="1d")
        if df.height < 5:
            logger.info(
                "Database is sparse; starting the opted-in yfinance backfill"
            )
            await YFinanceCollector.backfill_to_timescale(
                ts, list(TARGET_TICKERS), start.date(), end.date()
            )
            logger.success("Automatic backfill complete.")
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Automatic backfill failed")


async def _portfolio_logger_task(
    ts: TimescaleStore,
    broker: BaseBroker,
    *,
    interval_seconds: float,
) -> None:
    """Persist equity snapshots while surviving transient dependency failures."""
    retry_seconds = min(interval_seconds, 5.0)
    while True:
        try:
            account = await broker.get_account()
            await ts.insert_portfolio_record(
                datetime.now(UTC), account.equity, account.cash
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Portfolio snapshot failed; retrying in {:.1f}s",
                retry_seconds,
            )
            await asyncio.sleep(retry_seconds)
            continue
        await asyncio.sleep(interval_seconds)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Startup → yield → shutdown."""
    configure_logging()
    settings = get_settings()
    redis = get_redis_cache()
    ts = get_timescale_store()
    await redis.connect()
    await ts.connect()

    # Start the in-process kill-switch listener. This must happen AFTER
    # Redis is connected.
    kill_switch_listener = LocalKillSwitchListener(redis)
    await kill_switch_listener.start()

    tasks: list[asyncio.Task[None]] = []
    if settings.AUTO_BACKFILL_ON_STARTUP:
        tasks.append(asyncio.create_task(_auto_backfill_task(ts)))
    tasks.append(
        asyncio.create_task(
            _portfolio_logger_task(
                ts,
                get_broker(settings),
                interval_seconds=settings.PORTFOLIO_LOG_INTERVAL_SECONDS,
            )
        )
    )

    logger.info("Lumina V3 API started")
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await kill_switch_listener.stop()
        await redis.disconnect()
        await ts.disconnect()
        logger.info("Lumina V3 API stopped")


def create_app() -> FastAPI:
    """Build a new FastAPI instance with all routers + middleware wired."""
    settings = get_settings()
    app = FastAPI(
        title="Lumina V3",
        description="Chimera deep-fusion algorithmic trading system",
        version=API_VERSION,
        lifespan=lifespan,
    )
    from backend.api.middleware import CongestionControlMiddleware

    app.add_middleware(CongestionControlMiddleware, max_concurrent_requests=200)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        # Custom response headers are not readable by browser JS under CORS
        # unless explicitly exposed; the dashboard reads x-api-version.
        expose_headers=["x-api-version", "x-request-id", "x-response-time-ms"],
    )
    app.add_middleware(ObservabilityMiddleware)
    app.include_router(agent.router)
    app.include_router(arena.router, prefix="/arena", tags=["Arena"])
    app.include_router(backtest.router)
    app.include_router(data.router)
    app.include_router(monitoring.router)
    app.include_router(portfolio.router)
    app.include_router(risk.router)
    return app


app = create_app()
