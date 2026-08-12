# tests/simulation/test_prefetch.py
"""Tests for the background episode prefetch wrapper."""

from __future__ import annotations

import threading
import time

import numpy as np

from backend.simulation.generators.prefetch import PrefetchGenerator


class _CountingGenerator:
    """Infinite generator that stamps each episode with an increasing id and
    records how many were produced (to prove background prefetching happened)."""

    def __init__(self) -> None:
        self.produced = 0
        self._lock = threading.Lock()

    def __iter__(self):
        return self

    def __next__(self) -> dict:
        with self._lock:
            i = self.produced
            self.produced += 1
        time.sleep(0.005)  # simulate fetch+encode cost
        return {"id": i, "prices": np.zeros(4, dtype=np.float32)}


def test_prefetch_yields_episodes_in_order() -> None:
    src = _CountingGenerator()
    pf = PrefetchGenerator(src, buffer_size=2)
    try:
        ids = [next(pf)["id"] for _ in range(5)]
    finally:
        pf.close()
    assert ids == [0, 1, 2, 3, 4]


def test_prefetch_runs_ahead_in_background() -> None:
    """The worker should keep the buffer filled, so by the time we read the
    first episode several more have already been produced ahead of us."""
    src = _CountingGenerator()
    pf = PrefetchGenerator(src, buffer_size=3)
    try:
        first = next(pf)["id"]
        time.sleep(0.05)  # let the worker fill the buffer
        produced_ahead = src.produced
    finally:
        pf.close()
    assert first == 0
    # buffer (3) + one in flight → at least a few produced before we consumed 1.
    assert produced_ahead >= 3


def test_prefetch_propagates_source_errors() -> None:
    class _Boom:
        def __iter__(self):
            return self

        def __next__(self):
            raise ValueError("source exploded")

    pf = PrefetchGenerator(_Boom(), buffer_size=1)
    try:
        raised = False
        try:
            next(pf)
        except ValueError as exc:
            raised = "source exploded" in str(exc)
        assert raised
    finally:
        pf.close()


def test_close_is_idempotent_and_stops_worker() -> None:
    src = _CountingGenerator()
    pf = PrefetchGenerator(src, buffer_size=2)
    next(pf)
    pf.close()
    pf.close()  # must not raise
    assert not pf._thread.is_alive()
