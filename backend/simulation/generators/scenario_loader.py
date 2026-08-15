# backend/simulation/generators/scenario_loader.py
"""Historical episode generator: synthetic or store-backed.

Two modes
=========

1. **Synthetic mode** (default when ``timescale_store`` is ``None``).
   Returns a random walk with realistic intraday volatility. This is
   the mode used by unit tests and by the Spartan curriculum's
   Phase-A behavioural cloning step (the policy only needs to learn the
   shape of the action space, not the actual distribution).

2. **Real mode** (when both a TimescaleDB store and frozen encoders are
   provided). Picks a random ticker + start time within the configured
   range and replays the corresponding OHLCV through the trained
   encoders and Deep Fusion Nexus to recover the 256-D market_state
   sequence used by :class:`LuminaTradingEnv`.

Why a generator, not a torch.Dataset?
=====================================
Each episode has variable real length (gaps from holidays, halts).
Gymnasium environments call ``reset()`` and expect a *next* episode,
not a fixed-size batch — an iterator matches that contract exactly.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Coroutine, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from loguru import logger

from backend.config.constants import (
    DIM_GRAPH,
    DIM_SEMANTIC,
    NEXUS_OUTPUT_DIM,
)
from backend.data_engine.storage.timescale import Frequency

_T = TypeVar("_T")

_FREQ_TO_TIMEDELTA: dict[Frequency, timedelta] = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "1h": timedelta(hours=1),
    "1d": timedelta(days=1),
}

# Real-mode DB access goes through a single persistent event loop. The store's
# asyncpg pool binds to the loop that first creates it, so calling
# ``asyncio.run`` per episode (a fresh loop each time) would orphan the pool and
# raise "another operation is in progress". One shared loop keeps the pool valid
# across every episode and across multiple generators sharing the same store.
_DB_LOOP: asyncio.AbstractEventLoop | None = None


def _run_db(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run a DB coroutine on the shared persistent loop."""
    global _DB_LOOP
    if _DB_LOOP is None or _DB_LOOP.is_closed():
        _DB_LOOP = asyncio.new_event_loop()
    return _DB_LOOP.run_until_complete(coro)


def _encoder_fingerprint(encoders: dict[str, Any]) -> str:
    """Short stable hash of the frozen encoder weights.

    Used to namespace the encoded-window cache so that retraining the
    encoders (which changes the ``market_state`` a window maps to) can never
    serve a stale cache hit — different weights produce a different
    fingerprint and therefore a different cache subdirectory.
    """
    h = hashlib.sha1()
    for name in ("tft", "nexus"):
        model = encoders.get(name)
        if model is None:
            h.update(b"\x00none")
            continue
        h.update(name.encode())
        for key, tensor in sorted(model.state_dict().items()):
            h.update(key.encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


class HistoricalEpisodeGenerator:
    """Iterator yielding episode dicts compatible with :class:`LuminaTradingEnv`.

    Episode dict schema
    -------------------
        prices         : (T,)              float32
        market_states  : (T, NEXUS_OUTPUT_DIM)  float32
        volatility     : (T,)              float32
        uncertainties  : (T,)              float32
        ticker         : str
        timestamps     : (T,)              datetime64[s]
        synthetic      : bool
        synthetic_states: bool
    """

    _MAX_RETRIES: int = 5
    """Number of attempts to sample a window with sufficient data in real mode."""

    def __init__(
        self,
        timescale_store: Any | None = None,
        encoders: dict[str, Any] | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        episode_length: int = 240,
        freq: Frequency = "1d",
        tickers: list[str] | None = None,
        rng: np.random.Generator | None = None,
        fetch_slack: float = 1.7,
        cache_dir: Path | str | None = None,
        per_timestep_encoding: bool = False,
        encode_window_bars: int = 64,
        held_out_tickers: list[str] | None = None,
        lifelong: bool = False,
        encode_batch_size: int = 256,
        allow_synthetic_fallback: bool = True,
    ):
        self.store = timescale_store
        self.encoders = encoders or {}
        self.start = start or datetime(1990, 1, 1, tzinfo=UTC)
        self.end = end or datetime(2026, 1, 1, tzinfo=UTC)
        self.length = episode_length  # episode length, in bars at ``freq``
        self.freq = freq
        self.fetch_slack = fetch_slack
        self.tickers = tickers or ["SPY"]
        # Lifelong mode: one continuous episode spanning the entire [start, end]
        # history of a *single* ticker, replayed each __next__ (memoised), rather
        # than random short windows. Used by the "start with $100 in the 1970s"
        # training/narrative. The built episode is cached in
        # ``self._lifelong_episode``.
        self.lifelong = lifelong
        # Per-ticker memoised lives: each ticker's full [start, end] history is
        # built once and replayed. With multiple tickers, every __next__ yields a
        # random company's life, so the agent learns the *general* skill of
        # growing a small stake over decades instead of memorising one path.
        self._lifelong_episodes: dict[str, dict[str, Any]] = {}
        self.rng = rng or np.random.default_rng(42)
        # Per-timestep encoding: emit a distinct market_state[t] from a rolling
        # ``encode_window_bars``-bar lookback ending at each step, instead of
        # encoding one window and tiling it across the episode. This gives the
        # agent an intra-episode signal (it can perceive price moving) at the
        # cost of a batched TFT+Nexus forward over T windows per episode — which
        # the encoded-window cache amortises across epochs.
        self.per_timestep_encoding = per_timestep_encoding
        self.encode_window_bars = max(2, int(encode_window_bars))
        # Cap on how many windows are pushed through the encoders in a single
        # forward pass. Bounds peak GPU memory independent of episode length —
        # essential for lifelong episodes (thousands of bars) on small (8 GB)
        # GPUs, which would otherwise OOM trying to encode the whole life at once.
        self.encode_batch_size = max(1, int(encode_batch_size))
        self.allow_synthetic_fallback = bool(allow_synthetic_fallback)
        self._mode = "real" if self.store is not None else "synthetic"
        missing_encoders = {
            name for name in ("tft", "nexus") if self.encoders.get(name) is None
        }
        self._synthetic_state_fallback = bool(
            self._mode == "real" and missing_encoders
        )
        if self._mode == "real" and missing_encoders:
            if not self.allow_synthetic_fallback:
                raise ValueError(
                    "Real-mode HistoricalEpisodeGenerator requires complete "
                    f"encoders; missing {sorted(missing_encoders)}. Synthetic "
                    "fallback is disabled for provenance-safe runs."
                )
            logger.warning(
                "Real-price HistoricalEpisodeGenerator is missing {} and will "
                "use synthetic latent states with explicit provenance.",
                sorted(missing_encoders),
            )
        # Encoded-window cache. Keyed by window content under an
        # encoder-fingerprint subdir so retrained encoders never hit stale
        # entries. Only meaningful in real mode with a real encoder stack.
        self._cache_dir: Path | None = None
        self._cache_hits = 0
        self._cache_misses = 0
        if cache_dir is not None and self._mode == "real" and self.encoders:
            self._cache_dir = Path(cache_dir) / _encoder_fingerprint(
                self.encoders
            )
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Encoded-window cache enabled at {}", self._cache_dir)
        # In real mode, discover which tickers actually exist in the store
        # (the default ["SPY"] is unlikely to match) unless given explicitly.
        if self._mode == "real" and tickers is None:
            assert self.store is not None  # guaranteed by mode == "real"
            try:
                discovered = _run_db(self.store.list_tickers())
            except Exception as exc:
                logger.warning(
                    "Ticker discovery failed ({}); using {}.", exc, self.tickers
                )
                discovered = []
            if discovered:
                self.tickers = discovered
                logger.info(
                    "Real-mode generator using {} discovered ticker(s) (freq={}).",
                    len(discovered),
                    self.freq,
                )
        # Reserve held-out tickers for unseen-ticker evaluation: exclude them
        # from this generator's sampling universe. Constructing a separate
        # generator with ``tickers=held_out`` then yields the OOS eval stream.
        if held_out_tickers:
            held = set(held_out_tickers)
            remaining = [t for t in self.tickers if t not in held]
            if not remaining:
                raise ValueError(
                    f"held_out_tickers {sorted(held)} removed every ticker from the "
                    f"sampling universe {self.tickers}."
                )
            if len(remaining) != len(self.tickers):
                logger.info(
                    "Holding out {} ticker(s); training on the remaining {}.",
                    len(self.tickers) - len(remaining),
                    len(remaining),
                )
            self.tickers = remaining

        if self.lifelong:
            logger.info(
                "Lifelong mode over {} ticker(s): each episode is a random "
                "company's full life.",
                len(self.tickers),
            )

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self

    def __next__(self) -> dict[str, Any]:
        if self.lifelong and self._mode == "real":
            return self._lifelong_episode_dict()
        if self._mode == "synthetic":
            return self._synthetic_episode()
        return self._real_episode()

    # ------------------------------------------------------------------
    def _lifelong_episode_dict(self) -> dict[str, Any]:
        """A random ticker's continuous full [start, end] life.

        Each call picks a ticker uniformly at random and returns its whole
        history as one long episode (length = bars available). Every ticker's
        life is built once and memoised, so repeated calls replay without
        re-querying the DB or re-encoding (the encoded-window cache makes the
        encode cheap on repeat too). With a single ticker this reduces to the
        original one-life behaviour; with many it yields a diverse stream of
        companies' lives so the policy generalises instead of memorising one.
        """
        ticker = str(self.rng.choice(self.tickers))
        cached = self._lifelong_episodes.get(ticker)
        if cached is not None:
            return cached

        assert self.store is not None  # mode-gated: only called in real mode
        df = _run_db(
            self.store.get_historical_window(
                ticker, self.start, self.end, freq=self.freq
            )
        )
        if df.height < 2:
            message = (
                "Lifelong fetch for "
                f"{ticker} over [{self.start.date()}, {self.end.date()}] "
                f"returned {df.height} bars"
            )
            if not self.allow_synthetic_fallback:
                raise RuntimeError(f"{message}; synthetic fallback is disabled")
            logger.warning(
                "{}; falling back to a synthetic life.",
                message,
            )
            episode = self._synthetic_episode()
        else:
            logger.info(
                "Lifelong life: {} bars of {} from {} to {} (freq={}).",
                df.height,
                ticker,
                self.start.date(),
                self.end.date(),
                self.freq,
            )
            episode = self._build_real_episode_from_df(ticker, df)
        self._lifelong_episodes[ticker] = episode
        return episode

    # ------------------------------------------------------------------
    def _synthetic_episode(self) -> dict[str, Any]:
        """Geometric Brownian motion + random latent states.

        Used for unit tests and Phase-A behavioural cloning before the
        encoders are trained. Volatility is drawn from a realistic
        intraday distribution.
        """
        n = self.length
        mu = 0.0001
        sigma = float(self.rng.uniform(0.005, 0.02))
        returns = self.rng.normal(mu, sigma, n)
        prices = 100.0 * np.exp(np.cumsum(returns))
        states = (
            self.rng.standard_normal((n, NEXUS_OUTPUT_DIM)).astype(np.float32)
            * 0.1
        )
        volatility = np.abs(returns)
        uncertainties = self.rng.uniform(0.1, 0.4, n).astype(np.float32)
        return {
            "prices": prices.astype(np.float32),
            "market_states": states,
            "volatility": volatility.astype(np.float32),
            "uncertainties": uncertainties,
            "ticker": str(self.rng.choice(self.tickers)),
            "timestamps": self._synthetic_timestamps(n),
            "synthetic": True,
            "synthetic_states": True,
        }

    # ------------------------------------------------------------------
    def _synthetic_timestamps(self, n: int) -> np.ndarray:
        """A regular ``freq``-spaced datetime64 axis from ``self.start``.

        Synthetic episodes have no real calendar; we still emit a uniform time
        axis so every episode dict carries ``timestamps`` (the BC dataset
        builder relies on the key being present)."""
        step = _FREQ_TO_TIMEDELTA[self.freq]
        base = np.datetime64(self.start.replace(tzinfo=None), "s")
        return base + np.arange(n, dtype="int64") * np.timedelta64(
            int(step.total_seconds()), "s"
        )

    # ------------------------------------------------------------------
    def _real_episode(self) -> dict[str, Any]:
        """Replay a real historical window through the frozen encoders.

        ``episode_length`` is a count of ``freq`` bars (daily by default).
        The calendar fetch is widened by ``fetch_slack`` so that, after
        weekends/holidays, at least ``episode_length`` bars are present; we
        then take the first ``episode_length`` of them. DB calls run on the
        shared persistent loop (see :func:`_run_db`).
        """
        assert self.store is not None  # mode-gated: only called when set
        interval = _FREQ_TO_TIMEDELTA[self.freq]
        fetch_span = interval * int(self.length * self.fetch_slack)
        max_start = self.end - fetch_span
        seconds_range = max(int((max_start - self.start).total_seconds()), 1)
        for _ in range(self._MAX_RETRIES):
            ticker = str(self.rng.choice(self.tickers))
            start_at = self.start + timedelta(
                seconds=int(self.rng.integers(0, seconds_range)),
            )
            df = _run_db(
                self.store.get_historical_window(
                    ticker,
                    start_at,
                    start_at + fetch_span,
                    freq=self.freq,
                ),
            )
            if df.height < self.length:
                continue
            return self._build_real_episode_from_df(
                ticker, df.head(self.length)
            )

        if not self.allow_synthetic_fallback:
            raise RuntimeError(
                "Real historical episode sampling failed after "
                f"{self._MAX_RETRIES} retries; synthetic fallback is disabled"
            )
        logger.warning(
            "_real_episode failed after {} retries; "
            "falling back to synthetic episode.",
            self._MAX_RETRIES,
        )
        return self._synthetic_episode()

    # ------------------------------------------------------------------
    def _build_real_episode_from_df(self, ticker: str, df) -> dict[str, Any]:
        """Materialise a real-mode episode from an OHLCV Polars frame."""
        prices = df.select("close").to_numpy().squeeze(-1).astype(np.float32)
        timestamps = (
            df.select("time").to_numpy().squeeze(-1).astype("datetime64[s]")
        )
        n = len(prices)
        # Pad to expected length if there were minor gaps.
        if n < self.length:
            pad = np.full(self.length - n, prices[-1], dtype=np.float32)
            prices = np.concatenate([prices, pad])
            # Repeat the last timestamp for the (rare) padded tail.
            ts_pad = np.full(
                self.length - len(timestamps),
                timestamps[-1],
                dtype="datetime64[s]",
            )
            timestamps = np.concatenate([timestamps, ts_pad])
            n = self.length

        log_returns = np.diff(np.log(prices), prepend=np.log(prices[0]))
        volatility = np.abs(log_returns).astype(np.float32)

        # Build the market_state sequence. If the full encoder stack is
        # available, run it; otherwise fall back to deterministic noise
        # seeded by the start datetime so episodes are reproducible.
        if not self.encoders:
            market_states = (
                self.rng.standard_normal((n, NEXUS_OUTPUT_DIM)).astype(
                    np.float32
                )
                * 0.1
            )
        elif self.per_timestep_encoding:
            market_states = self._encode_window_sequence(ticker, df, n)
        else:
            market_states = self._encode_window(ticker, df, n)
        uncertainties = self.rng.uniform(0.1, 0.4, n).astype(np.float32)
        return {
            "prices": prices,
            "market_states": market_states,
            "volatility": volatility,
            "uncertainties": uncertainties,
            "ticker": ticker,
            "timestamps": timestamps,
            "synthetic": False,
            "synthetic_states": self._synthetic_state_fallback,
        }

    # ------------------------------------------------------------------
    def _encode_window(self, ticker: str, df, n: int) -> np.ndarray:
        """Run the frozen encoder stack over the price window.

        We use the TFT for price embeddings; for semantic and graph we
        approximate the bar-resolved sequence by forward-filling the
        most recent embeddings — which is how the live system behaves.
        """
        tft = self.encoders.get("tft")
        nexus = self.encoders.get("nexus")
        if tft is None or nexus is None:
            return (
                self.rng.standard_normal((n, NEXUS_OUTPUT_DIM)).astype(
                    np.float32
                )
                * 0.1
            )

        # Caching: the fused vector is a deterministic function of the window
        # content and the (frozen) encoders, so a content-addressed cache lets
        # repeated epochs/episodes skip the TFT+Nexus forward pass entirely.
        close = df.select("close").to_numpy().squeeze(-1).astype(np.float64)
        cache_path = self._encoded_cache_path(ticker, n, close, tag="tile")
        if cache_path is not None and cache_path.is_file():
            try:
                fused_np = np.load(cache_path)
                self._cache_hits += 1
                return np.tile(fused_np, (n, 1))
            except (OSError, ValueError):
                logger.warning(
                    "Corrupt encoded-window cache {}; recomputing.", cache_path
                )

        # We need (1, T, F) on the same device as the encoders.
        from backend.perception.temporal.preprocessor import (
            preprocess_ohlcv_window,
        )

        device = next(tft.parameters()).device
        x = preprocess_ohlcv_window(df.head(n), ticker).unsqueeze(0).to(device)
        with torch.no_grad():
            # The TFT emits one embedding per window; for sequence
            # alignment we replicate it across the n bars. This is the
            # same approximation the live system uses on a 1-min cadence.
            price_emb, _ = tft(x)
            semantic_emb = torch.zeros((1, DIM_SEMANTIC), device=device)
            graph_emb = torch.zeros((1, DIM_GRAPH), device=device)
            fused = nexus(price_emb, semantic_emb, graph_emb)["market_state"]
        fused_np = fused.cpu().numpy().squeeze(0).astype(np.float32)
        if cache_path is not None:
            self._cache_misses += 1
            self._write_encoded_cache(cache_path, fused_np)
        return np.tile(fused_np, (n, 1))

    # ------------------------------------------------------------------
    def _encode_window_sequence(self, ticker: str, df, n: int) -> np.ndarray:
        """Per-timestep encoding: a distinct ``market_state[t]`` per bar.

        For each step ``t`` we encode a rolling ``encode_window_bars`` lookback
        ending at ``t`` (left-padded with the first bar during the warm-up,
        when fewer than ``encode_window_bars`` bars are available). The ``n``
        windows are pushed through the frozen TFT + Nexus in mini-batches of
        ``encode_batch_size`` (each chunk freed before the next), so peak GPU
        memory is bounded by the chunk size rather than by the episode length —
        a lifelong life of thousands of bars encodes without OOM on an 8 GB GPU.
        The result is cached as the full ``(n, NEXUS_OUTPUT_DIM)`` array under a
        tag distinct from the tiled entry.
        """
        tft = self.encoders.get("tft")
        nexus = self.encoders.get("nexus")
        if tft is None or nexus is None:
            return (
                self.rng.standard_normal((n, NEXUS_OUTPUT_DIM)).astype(
                    np.float32
                )
                * 0.1
            )

        w = self.encode_window_bars
        close = df.select("close").to_numpy().squeeze(-1).astype(np.float64)
        cache_path = self._encoded_cache_path(ticker, n, close, tag=f"seq{w}")
        if cache_path is not None and cache_path.is_file():
            try:
                seq = np.load(cache_path)
                if seq.shape == (n, NEXUS_OUTPUT_DIM):
                    self._cache_hits += 1
                    return seq
            except (OSError, ValueError):
                logger.warning(
                    "Corrupt encoded-sequence cache {}; recomputing.",
                    cache_path,
                )

        from backend.perception.temporal.preprocessor import (
            preprocess_ohlcv_window,
        )

        device = next(tft.parameters()).device
        pdf = df.head(n)
        # Build all windows on CPU/host first (cheap), then encode in chunks so
        # only ``encode_batch_size`` windows live on the GPU at any moment.
        windows: list[torch.Tensor] = []
        for t in range(n):
            lo = max(0, t - w + 1)
            x = preprocess_ohlcv_window(
                pdf.slice(lo, t - lo + 1), ticker
            )  # (L, 9)
            if x.shape[0] < w:  # causal left-pad the warm-up with the first bar
                pad = x[:1].repeat(w - x.shape[0], 1)
                x = torch.cat([pad, x], dim=0)
            windows.append(x)
        host_batch = torch.stack(windows)  # (n, W, 9) on CPU
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, n, self.encode_batch_size):
                xb = host_batch[i : i + self.encode_batch_size].to(device)
                m = xb.shape[0]
                price_emb, _ = tft(xb)  # (m, price_dim)
                semantic_emb = torch.zeros((m, DIM_SEMANTIC), device=device)
                graph_emb = torch.zeros((m, DIM_GRAPH), device=device)
                fused = nexus(price_emb, semantic_emb, graph_emb)[
                    "market_state"
                ]  # (m, 256)
                chunks.append(fused.cpu().numpy().astype(np.float32))
                # Drop GPU tensors before the next chunk so peak VRAM stays flat.
                del xb, price_emb, semantic_emb, graph_emb, fused
        seq = np.concatenate(chunks, axis=0)
        if cache_path is not None:
            self._cache_misses += 1
            self._write_encoded_cache(cache_path, seq)
        return seq

    # ------------------------------------------------------------------
    def _encoded_cache_path(
        self, ticker: str, n: int, close: np.ndarray, tag: str
    ) -> Path | None:
        """Content-addressed path for an encoded window, or ``None`` if caching is off.

        The key hashes ``(tag, ticker, freq, n)`` plus the raw close prices, so
        two samples that resolve to the same historical bars share a cache entry
        while any change to the underlying data — or the encoding ``tag`` (tiled
        vs. per-timestep, including the window length) — produces a fresh key.
        """
        if self._cache_dir is None:
            return None
        h = hashlib.sha1()
        h.update(f"{tag}|{ticker}|{self.freq}|{n}|".encode())
        h.update(np.ascontiguousarray(close, dtype=np.float64).tobytes())
        return self._cache_dir / f"{h.hexdigest()}.npy"

    @staticmethod
    def _write_encoded_cache(path: Path, vec: np.ndarray) -> None:
        """Atomically persist a fused vector (tmp file + rename)."""
        try:
            tmp = path.with_suffix(".npy.tmp")
            with open(tmp, "wb") as fh:
                np.save(fh, vec)
            tmp.replace(path)
        except OSError as exc:  # pragma: no cover - disk full / perms
            logger.warning(
                "Failed to write encoded-window cache {}: {}", path, exc
            )
