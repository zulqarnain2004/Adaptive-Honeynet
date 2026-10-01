"""Unit tests for the recalibration improvement in src.anomaly_module."""

import numpy as np
import pytest
from src.anomaly_module import AnomalyModule


@pytest.fixture
def fitted_model_and_reference():
    rng = np.random.RandomState(0)
    benign_train = rng.randn(300, 5).astype("float32") * 0.5
    model = AnomalyModule(contamination=0.05)
    model.fit(benign_train)

    # "Real-world" reference traffic: mostly benign-like, some anomalies,
    # with ground truth available (e.g. from a red-team exercise)
    rng2 = np.random.RandomState(1)
    ref_benign = rng2.randn(200, 5).astype("float32") * 0.5
    ref_anomalous = (rng2.randn(20, 5) * 0.5 + 8).astype("float32")
    X_reference = np.vstack([ref_benign, ref_anomalous])
    y_reference = np.concatenate([
        np.zeros(len(ref_benign), dtype="int8"),
        np.ones(len(ref_anomalous), dtype="int8"),
    ])
    return model, X_reference, y_reference


def test_recalibrate_requires_fit_first():
    model = AnomalyModule()
    with pytest.raises(RuntimeError):
        model.recalibrate(np.zeros((10, 5)), target_flag_rate=0.05)


def test_recalibrate_requires_labels_or_target_rate(fitted_model_and_reference):
    model, X_reference, _ = fitted_model_and_reference
    with pytest.raises(ValueError):
        model.recalibrate(X_reference)


def test_recalibrate_with_labels_sets_threshold(fitted_model_and_reference):
    model, X_reference, y_reference = fitted_model_and_reference
    model.recalibrate(X_reference, y_reference=y_reference)
    assert hasattr(model, "threshold_")
    assert np.isfinite(model.threshold_)


def test_recalibrate_with_labels_improves_separation(fitted_model_and_reference):
    """After recalibration on labeled reference data, flagging on that
    same reference set should do at least as well as (typically better
    than) the untouched default boundary at separating known anomalies
    from known-normal points."""
    model, X_reference, y_reference = fitted_model_and_reference

    default_flags = model.flag(X_reference)
    default_recall = default_flags[y_reference == 1].mean()

    model.recalibrate(X_reference, y_reference=y_reference)
    recalibrated_flags = model.flag(X_reference)
    recalibrated_recall = recalibrated_flags[y_reference == 1].mean()

    assert recalibrated_recall >= default_recall - 1e-9


def test_recalibrate_with_target_flag_rate(fitted_model_and_reference):
    model, X_reference, _ = fitted_model_and_reference
    model.recalibrate(X_reference, target_flag_rate=0.10)
    flags = model.flag(X_reference)
    # Should flag roughly 10% of the reference set (threshold picked from
    # its own score percentile, so this should be close, not exact due to
    # ties/discreteness)
    assert 0.05 <= flags.mean() <= 0.20


def test_recalibrate_updates_contamination_when_labeled(fitted_model_and_reference):
    model, X_reference, y_reference = fitted_model_and_reference
    original_contamination = model.model.get_params()["contamination"]
    model.recalibrate(X_reference, y_reference=y_reference, refit_contamination=True)
    new_contamination = model.model.get_params()["contamination"]
    assert new_contamination != original_contamination
    assert new_contamination == pytest.approx(y_reference.mean(), abs=1e-6)


def test_flag_falls_back_to_default_boundary_without_recalibration(fitted_model_and_reference):
    model, X_reference, _ = fitted_model_and_reference
    assert not hasattr(model, "threshold_")
    flags = model.flag(X_reference)
    assert set(np.unique(flags)).issubset({0, 1})
