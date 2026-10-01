"""Unit tests for src.anomaly_module"""

import numpy as np
import pytest
from src.anomaly_module import AnomalyModule


@pytest.fixture
def benign_and_anomalous():
    """Benign cluster tightly grouped; anomalous points far outside it."""
    rng = np.random.RandomState(0)
    benign = rng.randn(300, 5).astype("float32") * 0.5
    anomalous = (rng.randn(30, 5) * 0.5 + 10).astype("float32")  # shifted far away
    return benign, anomalous


def test_fit_requires_no_error(benign_and_anomalous):
    benign, _ = benign_and_anomalous
    model = AnomalyModule(contamination=0.05)
    model.fit(benign)
    assert model.is_fitted_


def test_flags_are_binary(benign_and_anomalous):
    benign, anomalous = benign_and_anomalous
    model = AnomalyModule(contamination=0.05)
    model.fit(benign)
    flags = model.flag(np.vstack([benign, anomalous]))
    assert set(np.unique(flags)).issubset({0, 1})


def test_anomalous_points_flagged_more_than_benign(benign_and_anomalous):
    """Core correctness check: points far from the benign distribution
    should be flagged far more often than in-distribution benign points."""
    benign, anomalous = benign_and_anomalous
    model = AnomalyModule(contamination=0.05)
    model.fit(benign)

    benign_flag_rate = model.flag(benign).mean()
    anomalous_flag_rate = model.flag(anomalous).mean()

    assert anomalous_flag_rate > benign_flag_rate, (
        f"Expected anomalous flag rate ({anomalous_flag_rate:.3f}) > "
        f"benign flag rate ({benign_flag_rate:.3f})"
    )


def test_anomaly_score_lower_for_anomalous(benign_and_anomalous):
    benign, anomalous = benign_and_anomalous
    model = AnomalyModule(contamination=0.05)
    model.fit(benign)

    benign_scores = model.anomaly_score(benign)
    anomalous_scores = model.anomaly_score(anomalous)

    assert anomalous_scores.mean() < benign_scores.mean()
