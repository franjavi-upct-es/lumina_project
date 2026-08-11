"""Safe persistence tests for statistical regime detectors."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from backend.data_engine.transformers.regime_detection import RegimeDetector


def _training_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "returns": [-0.04, -0.03, -0.02, 0.0, 0.01, 0.02, 0.05, 0.06],
            "volatility": [0.5, 0.45, 0.4, 0.2, 0.18, 0.22, 0.3, 0.28],
        }
    )


@pytest.mark.parametrize("method", ["kmeans", "gmm"])
def test_regime_detector_safe_archive_round_trip(
    tmp_path: Path,
    method: str,
) -> None:
    frame = _training_frame()
    detector = RegimeDetector(n_regimes=3)
    if method == "kmeans":
        detector.fit_kmeans(frame, ["returns", "volatility"], n_init=2)
    else:
        detector.fit_gmm(frame, ["returns", "volatility"])

    features = frame.select(["returns", "volatility"]).to_numpy()
    expected = detector.model.predict(features)
    artifact = tmp_path / f"{method}.regime"
    detector.save(str(artifact))

    restored = RegimeDetector().load(str(artifact))
    actual = restored.model.predict(features)

    assert np.array_equal(actual, expected)
    assert restored.method == method
    assert restored.feature_names == ["returns", "volatility"]
    assert artifact.read_bytes().startswith(b"PK")


def test_regime_detector_rejects_legacy_or_malformed_artifacts(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "legacy.pkl"
    artifact.write_bytes(b"not-a-safe-numpy-archive")

    with pytest.raises(ValueError, match="unsafe regime detector artifact"):
        RegimeDetector().load(str(artifact))
