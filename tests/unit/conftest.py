# tests/unit/conftest.py
"""Unit-test fixtures.

The BC dataset/training tests construct and train small networks, which mutates
the global torch/numpy RNG. Some other unit tests (e.g. the stochastic Spartan
curriculum smoke test) do not seed and are latently sensitive to the global RNG
state they inherit. To keep these new tests from perturbing that landscape we
make the ``test_bc_*`` modules RNG-transparent: snapshot the global RNG before
each test and restore it afterwards, so they leave the RNG exactly as found.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def _isolate_global_rng(request: pytest.FixtureRequest):
    """Snapshot + restore global torch/numpy RNG for BC test modules only."""
    module = request.module.__name__.rsplit(".", 1)[-1]
    if not module.startswith("test_bc"):
        yield
        return
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    try:
        yield
    finally:
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
