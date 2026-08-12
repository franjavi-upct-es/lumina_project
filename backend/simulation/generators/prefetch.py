# backend/simulation/generators/prefetch.py
"""Background episode prefetch — overlap CPU episode prep with GPU training.

Episode generation in real/lifelong mode is CPU-bound: a TimescaleDB fetch
followed by a TFT + Nexus encode (and, with the encoders offloaded to CPU to
save VRAM, that encode is *entirely* on the CPU). Meanwhile the PPO update and
per-step inference run on the GPU. Run serially, the GPU idles while the next
episode is prepared — which is a big part of why utilisation stays low.

:class:`PrefetchGenerator` is a drop-in iterator wrapper: a single daemon worker
thread pulls episodes from the wrapped generator into a bounded queue, so by the
time the trainer asks for the next episode it is already built. The main thread
(GPU work) never blocks on episode prep as long as the worker keeps the queue
non-empty.

DB-safety
=========
Real-mode generation goes through one shared asyncpg event loop
(``scenario_loader._DB_LOOP``), which is **not** safe to drive from two threads
at once. Every prefetch worker therefore acquires a shared
:data:`GENERATION_LOCK` around the wrapped ``__next__``, so concurrent workers
(e.g. a clean stream + a held-out eval stream) serialise their DB/encode work
against each other — while still overlapping it with the lock-free main thread.
"""

from __future__ import annotations

import contextlib
import queue
import threading
from collections.abc import Iterator
from typing import Any

from loguru import logger

# Shared across all PrefetchGenerators in a process: serialises the wrapped
# generators' DB+encode work so the single shared DB loop is never driven
# concurrently. Generation still overlaps with the main (GPU) thread, which
# never takes this lock.
GENERATION_LOCK = threading.Lock()

_SENTINEL = object()


class PrefetchGenerator:
    """Wrap an (infinite) episode iterator with a background prefetch worker.

    Parameters
    ----------
    source
        The underlying episode generator (e.g. ``HistoricalEpisodeGenerator``).
    buffer_size
        Maximum number of pre-built episodes to keep queued. ``2`` is enough to
        double-buffer (one in flight, one ready); larger values smooth bursty
        generation at the cost of memory.
    lock
        Generation lock to serialise DB/encode work; defaults to the shared
        :data:`GENERATION_LOCK`. Pass a private lock only for isolated tests.
    """

    def __init__(
        self,
        source: Any,
        buffer_size: int = 2,
        lock: threading.Lock | None = None,
    ) -> None:
        self._source = source
        self._lock = lock or GENERATION_LOCK
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, buffer_size))
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._worker, name="episode-prefetch", daemon=True
        )
        self._thread.start()

    # ------------------------------------------------------------------
    def _worker(self) -> None:
        it = iter(self._source)
        while not self._stop.is_set():
            try:
                with self._lock:
                    episode = next(it)
            except StopIteration:
                self._queue.put(_SENTINEL)
                return
            except BaseException as exc:  # surface to the consumer thread
                self._error = exc
                self._queue.put(_SENTINEL)
                return
            # Block (with periodic stop checks) when the buffer is full so the
            # worker applies backpressure instead of running ahead unbounded.
            while not self._stop.is_set():
                try:
                    self._queue.put(episode, timeout=0.1)
                    break
                except queue.Full:
                    continue

    # ------------------------------------------------------------------
    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self

    def __next__(self) -> dict[str, Any]:
        item = self._queue.get()
        if item is _SENTINEL:
            if self._error is not None:
                raise self._error
            raise StopIteration
        return item

    # ------------------------------------------------------------------
    def close(self) -> None:
        """Stop the worker and release it (idempotent)."""
        self._stop.set()
        # Drain one slot so a worker blocked on a full queue can observe stop.
        with contextlib.suppress(queue.Empty):
            self._queue.get_nowait()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            logger.warning("Prefetch worker did not stop within timeout.")
