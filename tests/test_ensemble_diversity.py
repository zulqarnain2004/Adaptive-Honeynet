"""Unit tests for the ensemble-diversity improvement (RandomForest added
as a third base learner) in src.ensemble_classifier, plus the matching
SHAP attribution changes in src.explainability."""

import numpy as np
import pytest
from src.ensemble_classifier import StackedEnsembleClassifier
from src.explainability import ExplainabilityModule


@pytest.fixture
def toy_data():
    rng = np.random.RandomState(0)
    n = 400
    X = rng.randn(n, 8).astype("float32")
    y = ((X[:, 0] + X[:, 1] * 0.5 + rng.randn(n) * 0.3) > 0).astype("int8")
    return X, y


def test_three_base_learners_fitted(toy_data):
    X, y = toy_data
    model = StackedEnsembleClassifier(n_folds=3)
    model.fit(X, y, verbose=False)

    assert model.base_xgb_ is not None
    assert model.base_lgb_ is not None
    assert model.base_rf_ is not None
    # meta-learner should have one coefficient per base learner
    assert model.meta_learner_.coef_.shape == (1, 3)


def test_rf_predictions_differ_from_boosting_models(toy_data):
    """Sanity check for genuine diversity: RF's raw predictions shouldn't
    be identical to XGBoost's / LightGBM's on the same data (if they were,
    it wouldn't be adding anything)."""
    X, y = toy_data
    model = StackedEnsembleClassifier(n_folds=3)
    model.fit(X, y, verbose=False)

    rf_p = model.base_rf_.predict_proba(X)[:, 1]
    xgb_p = model.base_xgb_.predict_proba(X)[:, 1]
    assert not np.allclose(rf_p, xgb_p, atol=1e-6)


def test_stacked_ensemble_still_predicts_correctly_shaped_output(toy_data):
    X, y = toy_data
    model = StackedEnsembleClassifier(n_folds=3)
    model.fit(X, y, verbose=False)
    proba = model.predict_proba(X)
    preds = model.predict(X)
    assert proba.shape == (len(y), 2)
    assert preds.shape == (len(y),)


def test_explainability_includes_all_three_learners(toy_data):
    X, y = toy_data
    model = StackedEnsembleClassifier(n_folds=3)
    model.fit(X, y, verbose=False)

    feature_names = [f"f{i}" for i in range(X.shape[1])]
    explainer = ExplainabilityModule(model, feature_names)

    assert explainer.explainer_rf is not None
    assert hasattr(explainer, "w_rf")

    explanations = explainer.explain(X[:5], top_k=3)
    assert len(explanations) == 5
    for exp in explanations:
        assert len(exp) == 3
        for e in exp:
            assert e["feature"] in feature_names
            assert np.isfinite(e["shap_value"])


def test_global_importance_covers_all_features(toy_data):
    X, y = toy_data
    model = StackedEnsembleClassifier(n_folds=3)
    model.fit(X, y, verbose=False)
    feature_names = [f"f{i}" for i in range(X.shape[1])]
    explainer = ExplainabilityModule(model, feature_names)

    importance = explainer.global_importance(X[:50])
    assert set(importance.keys()) == set(feature_names)
    assert all(v >= 0 for v in importance.values())
