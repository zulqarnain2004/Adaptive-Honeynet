import numpy as np
import pytest

from src.numpy_mlp import NumpyMLP


def _data(n=600, d=5, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d) * np.array([1, 5, 0.2, 10, 1])
    y = ((X[:, 0] + X[:, 1] / 5 - X[:, 3] / 10) > 0.3).astype(int)
    return X, y


def test_learns_a_separable_problem_and_outputs_valid_probabilities():
    X, y = _data()
    model = NumpyMLP(5, hidden=(16, 8), seed=1).fit(X, y, epochs=40)
    proba = model.predict_proba(X)
    assert proba.shape == (600, 2) and np.allclose(proba.sum(axis=1), 1.0)
    assert ((proba[:, 1] >= 0.5) == y).mean() > 0.93
    assert (model.predict(X) == y).mean() > 0.93


def test_input_gradient_matches_finite_differences_in_raw_feature_space():
    X, y = _data(200)
    model = NumpyMLP(5, hidden=(8, 4), seed=2).fit(X, y, epochs=5)
    grad = model.input_gradient(X[:10])
    eps = 1e-5
    for j in range(5):
        step = np.zeros(5)
        step[j] = eps * (1 + abs(X[:10, j]).max())
        numeric = (model.decision_logit(X[:10] + step) - model.decision_logit(X[:10] - step)) / (2 * step[j])
        assert np.allclose(grad[:, j], numeric, rtol=1e-3, atol=1e-6)


def test_deterministic_for_same_seed_and_different_across_seeds():
    X, y = _data(300)
    a = NumpyMLP(5, seed=3).fit(X, y, epochs=5).decision_logit(X[:5])
    b = NumpyMLP(5, seed=3).fit(X, y, epochs=5).decision_logit(X[:5])
    c = NumpyMLP(5, seed=4).fit(X, y, epochs=5).decision_logit(X[:5])
    assert np.allclose(a, b) and not np.allclose(a, c)


def test_params_roundtrip_and_clone_are_independent():
    X, y = _data(300)
    model = NumpyMLP(5, seed=1).fit(X, y, epochs=5)
    clone = model.clone()
    assert np.allclose(model.decision_logit(X[:5]), clone.decision_logit(X[:5]))
    clone.fit(X, 1 - y, epochs=3)
    assert not np.allclose(model.decision_logit(X[:5]), clone.decision_logit(X[:5]))
    fresh = NumpyMLP(5, seed=9)
    fresh.mean, fresh.std = model.mean, model.std
    fresh.set_params(model.get_params())
    assert np.allclose(fresh.decision_logit(X[:5]), model.decision_logit(X[:5]))


def test_set_params_validates_shapes_and_length():
    model = NumpyMLP(5, hidden=(4,))
    with pytest.raises(ValueError):
        model.set_params(model.get_params()[:-1])
    bad = model.get_params()
    bad[0] = np.zeros((3, 3))
    with pytest.raises(ValueError):
        model.set_params(bad)


def test_fixed_scaler_is_respected_by_fit():
    X, y = _data(200)
    model = NumpyMLP(5)
    model.set_scaler(np.zeros(5), np.ones(5) * 2)
    model.fit(X, y, epochs=2)
    assert np.allclose(model.mean, 0) and np.allclose(model.std, 2)


def test_sample_weights_shift_predictions_toward_weighted_class():
    rng = np.random.RandomState(0)
    X = rng.randn(400, 3)
    y = (rng.rand(400) > 0.5).astype(int)
    heavy = NumpyMLP(3, seed=1).fit(X, y, epochs=10, sample_weight=np.where(y == 1, 10.0, 1.0))
    plain = NumpyMLP(3, seed=1).fit(X, y, epochs=10)
    assert heavy.predict_proba(X)[:, 1].mean() > plain.predict_proba(X)[:, 1].mean()
