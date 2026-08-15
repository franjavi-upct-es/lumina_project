# backend/cognition/training/dataset/__init__.py
"""Versioned, provenance-rich Behavioural-Cloning dataset platform.

This package is the single source of truth for how BC training data is built,
stored, split, and evaluated. It replaces the old ``merge_bc_datasets`` +
per-run ``bc_dataset.npz`` flow, which dropped provenance and silently fused
incompatible state spaces.

Public surface
==============
* :mod:`schema`     — the on-disk contract (``DatasetManifest`` + columns).
* :mod:`oracle`     — deterministic oracle policies that label episodes.
* :mod:`builder`    — build a dataset from real-mode historical episodes.
* :mod:`loader`     — load + leak-free (leave-tickers-out / walk-forward) splits.
* :mod:`evaluation` — grouped/temporal CV metrics + acceptance gate.
* :mod:`registry`   — model+dataset lineage records.
"""

from backend.cognition.training.dataset.schema import (
    ACTION_NAMES,
    SCHEMA_VERSION,
    STATE_DIM,
    DatasetManifest,
)

__all__ = ["ACTION_NAMES", "SCHEMA_VERSION", "STATE_DIM", "DatasetManifest"]
