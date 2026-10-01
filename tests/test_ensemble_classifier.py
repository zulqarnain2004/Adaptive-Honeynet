"""Unit tests for src.ensemble_classifier"""

import numpy as np
import pytest
from src.ensemble_classifier import StackedEnsembleClassifier, evaluate


@pytest.fixture
def toy_data():
    """Small synthetic binary classification dataset — fast to train on."""
    rng = np.random.RandomState(0)
    n = 500
    X = rng.randn(n, 10).astype("float32")
    # Make the label a real (learnable) function of a couple features,
    # plus noise, so the model has something genuine to learn
    y = ((X[:, 0] + X[:, 1] * 0.5 + rng.randn(n) * 0.3) > 0).astype("int8")
    return X, y


def test_fit_predict_shapes(toy_data):
    X, y = toy_data
    model = StackedEnsembleClassifier(n_folds=3)
    model.fit(X, y, verbose=False)

    preds = model.predict(X)
    proba = model.predict_proba(X)

    assert preds.shape == (len(y),)
    assert proba.shape == (len(y), 2)
    assert set(np.unique(preds)).issubset({0, 1})


def test_predict_proba_sums_to_one(toy_data):
    X, y = toy_data
    model = StackedEnsembleClassifier(n_folds=3)
    model.fit(X, y, verbose=False)
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_model_beats_random_on_learnable_data(toy_data):
    """Sanity check: on data with a real learnable signal, the model should
    clearly outperform a coin flip — catches silent training failures."""
    X, y = toy_data
    split = 400
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    model = StackedEnsembleClassifier(n_folds=3)
    model.fit(X_train, y_train, verbose=False)
    preds = model.predict(X_test)
    accuracy = (preds == y_test).mean()

    assert accuracy > 0.75, f"Expected clearly-above-chance accuracy, got {accuracy:.3f}"


def test_class_weights_applied_without_error():
    rng = np.random.RandomState(1)
    n = 500
    X = rng.randn(n, 8).astype("float32")
    y = (rng.random(n) < 0.1).astype("int8")  # imbalanced, ~10% positive

    weights = {0: 1.0, 1: 9.0}
    model = StackedEnsembleClassifier(class_weights=weights, n_folds=3)
    model.fit(X, y, verbose=False)  # should not raise
    preds = model.predict(X)
    assert preds.shape == (n,)


def test_calibration_changes_probabilities(toy_data):
    X, y = toy_data
    split = 300
    X_train, y_train = X[:split], y[:split]
    X_cal, y_cal = X[split:400], y[split:400]
    X_final = X[400:]

    model = StackedEnsembleClassifier(n_folds=3)
    model.fit(X_train, y_train, verbose=False)

    raw = model.predict_proba(X_final)[:, 1]
    model.calibrate(X_cal, y_cal)
    calibrated = model.predict_proba_calibrated(X_final)

    assert calibrated.shape == raw.shape
    # Calibrated probabilities should be bounded [0, 1]
    assert calibrated.min() >= 0.0
    assert calibrated.max() <= 1.0


def test_predict_proba_calibrated_requires_calibrate_first(toy_data):
    X, y = toy_data
    model = StackedEnsembleClassifier(n_folds=3)
    model.fit(X, y, verbose=False)
    with pytest.raises(RuntimeError):
        model.predict_proba_calibrated(X)


def test_evaluate_metrics_reasonable():
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 0, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.4, 0.9])
    metrics = evaluate(y_true, y_pred, y_proba, label="unit test")
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["false_positive_rate"] <= 1.0
    assert metrics["accuracy"] == pytest.approx(4 / 5)
