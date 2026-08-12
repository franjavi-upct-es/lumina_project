# backend/simulation/generators/mixed.py
"""Mixed clean/adversarial episode stream for domain randomisation.

The single-env DR runner picks clean-vs-adversarial *per episode* by mutating
``env.gen``. With vectorized envs that per-episode switch does not compose (each
of the N sub-envs auto-resets independently), so we push the 70/30 mix into the
generator itself: each ``__next__`` returns an adversarially-warped episode with
probability ``adversarial_fraction`` and a clean one otherwise. A shared
instance feeds every sub-env, preserving the same clean/adversarial ratio.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np


class MixedGenerator:
    """Yield clean or adversarial episodes according to a fixed probability.

    Parameters
    ----------
    clean
        Clean episode generator (e.g. the prefetched historical stream).
    adversarial
        Adversarial generator (e.g. ``AdversarialGenerator`` wrapping ``clean``).
    adversarial_fraction
        Probability of drawing an adversarial episode per ``__next__``.
    rng
        Optional RNG for reproducibility.
    """

    def __init__(
        self,
        clean: Any,
        adversarial: Any,
        adversarial_fraction: float = 0.30,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.clean = clean
        self.adv = adversarial
        self.adversarial_fraction = float(adversarial_fraction)
        self.rng = rng or np.random.default_rng()

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self

    def __next__(self) -> dict[str, Any]:
        if self.rng.random() < self.adversarial_fraction:
            return next(iter(self.adv))
        return next(iter(self.clean))
