import json
import pickle

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.anomaly_module import AnomalyModule
from src.ensemble_classifier import StackedEnsembleClassifier
from src.explainability import ExplainabilityModule
from src.model_artifacts import (
    ArtifactError, load_serving_artifacts, save_v2_artifacts, v1_filenames, v2_filenames,
)

N_FEATURES = 6
FEATURE_NAMES = [f"f{i}" for i in range(N_FEATURES)]


def _data(n=800, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, N_FEATURES).astype("float32")
    y = ((X[:, 0] + 0.5 * X[:, 1] + rng.randn(n) * 0.3) > 0).astype("int8")
    return X, y


def _fit_ensemble(X, y):
    model = StackedEnsembleClassifier(
        n_folds=3,
        xgb_params=dict(n_estimators=20, max_depth=3, n_jobs=1, random_state=0, eval_metric="logloss"),
        lgb_params=dict(n_estimators=20, max_depth=3, n_jobs=1, random_state=0, verbose=-1),
        rf_params=dict(n_estimators=20, max_depth=5, n_jobs=1, random_state=0),
    )
    model.fit(X, y, verbose=False)
    return model


def _make_legacy(model, X, y):
    xgb_p = model.base_xgb_.predict_proba(X)[:, 1]
    lgb_p = model.base_lgb_.predict_proba(X)[:, 1]
    model.meta_learner_ = LogisticRegression(max_iter=1000).fit(np.column_stack([xgb_p, lgb_p]), y)
    del model.base_rf_
    return model


def _anomaly(X, y):
    anomaly = AnomalyModule(contamination=0.05)
    anomaly.fit(X[y == 0])
    return anomaly


def _write_v1(tmp_path, model, anomaly, X_pool, y_pool, feature_names=FEATURE_NAMES, dataset="unsw"):
    names = v1_filenames(dataset)
    with open(tmp_path / names["ensemble"], "wb") as f:
        pickle.dump(model, f)
    with open(tmp_path / names["anomaly"], "wb") as f:
        pickle.dump(anomaly, f)
    (tmp_path / names["features"]).write_text("\n".join(feature_names) + "\n")
    np.save(tmp_path / names["x_pool"], X_pool)
    np.save(tmp_path / names["y_pool"], y_pool)


@pytest.fixture(scope="module")
def trained():
    X, y = _data()
    X_train, y_train = X[:500], y[:500]
    X_hold, y_hold = X[500:], y[500:]
    model = _fit_ensemble(X_train, y_train)
    anomaly = _anomaly(X_train, y_train)
    return model, anomaly, X_train, y_train, X_hold, y_hold


def _fresh_model(trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = trained
    return pickle.loads(pickle.dumps(model)), anomaly, X_train, y_train, X_hold, y_hold


def test_v2_save_then_load_roundtrip(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    thresholds = save_v2_artifacts(
        "unsw", model, X_hold, y_hold, FEATURE_NAMES, tmp_path, metrics={"accuracy": 0.9, "flag": np.bool_(True)},
    )
    with open(tmp_path / v2_filenames("unsw")["anomaly"], "wb") as f:
        pickle.dump(anomaly, f)

    assert 0.0 <= thresholds["t_low"] <= thresholds["t_high"] <= 1.0

    artifacts = load_serving_artifacts("unsw", [tmp_path])
    assert artifacts["version"] == "v2"
    assert artifacts["fallback_reason"] is None
    assert artifacts["feature_names"] == FEATURE_NAMES
    assert artifacts["X_pool"].shape == (len(X_hold) - len(X_hold) // 2, N_FEATURES)
    assert len(artifacts["X_pool"]) == len(artifacts["y_pool"])
    assert artifacts["hitl_policy"]["t_low"] == pytest.approx(thresholds["t_low"])
    assert artifacts["metrics"]["accuracy"] == 0.9
    proba = artifacts["ensemble"].predict_proba_calibrated(artifacts["X_pool"])
    assert proba.shape == (len(artifacts["X_pool"]),)


def test_v2_pool_is_disjoint_from_calibration_rows(tmp_path, trained):
    from sklearn.model_selection import train_test_split

    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    save_v2_artifacts("unsw", model, X_hold, y_hold, FEATURE_NAMES, tmp_path)
    pool = np.load(tmp_path / v2_filenames("unsw")["x_pool"])

    X_cal, X_final, _, _ = train_test_split(X_hold, y_hold, test_size=0.5, stratify=y_hold, random_state=42)
    assert np.array_equal(pool, X_final.astype("float32"))
    cal_rows = {tuple(r) for r in X_cal.astype("float32").tolist()}
    assert not any(tuple(r) in cal_rows for r in pool.tolist())


def test_thresholds_json_is_valid_strict_json(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    save_v2_artifacts("unsw", model, X_hold, y_hold, FEATURE_NAMES, tmp_path)
    data = json.loads((tmp_path / v2_filenames("unsw")["thresholds"]).read_text())
    assert isinstance(data["missed_attack_target_met"], bool)


def test_save_v2_rejects_single_class_holdout(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    with pytest.raises(ArtifactError, match="both classes"):
        save_v2_artifacts("unsw", model, X_hold, np.zeros_like(y_hold), FEATURE_NAMES, tmp_path)


def test_save_v2_rejects_feature_name_mismatch(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    with pytest.raises(ArtifactError, match="feature names"):
        save_v2_artifacts("unsw", model, X_hold, y_hold, FEATURE_NAMES[:-1], tmp_path)


def test_auto_falls_back_to_v1_and_reports_why(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    model.calibrate(X_hold, y_hold)
    _write_v1(tmp_path, model, anomaly, X_hold, y_hold)
    artifacts = load_serving_artifacts("unsw", [tmp_path])
    assert artifacts["version"] == "v1"
    assert "v2 artifacts incomplete" in artifacts["fallback_reason"]
    assert artifacts["hitl_policy"] == {"t_low": 0.349, "t_high": 0.500}


def test_forcing_v2_when_missing_raises(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    model.calibrate(X_hold, y_hold)
    _write_v1(tmp_path, model, anomaly, X_hold, y_hold)
    with pytest.raises(ArtifactError, match="v2 artifacts missing"):
        load_serving_artifacts("unsw", [tmp_path], prefer_version="v2")


def test_forcing_v1_ignores_present_v2(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    save_v2_artifacts("unsw", model, X_hold, y_hold, FEATURE_NAMES, tmp_path)
    with open(tmp_path / v2_filenames("unsw")["anomaly"], "wb") as f:
        pickle.dump(anomaly, f)
    _write_v1(tmp_path, model, anomaly, X_hold, y_hold)
    assert load_serving_artifacts("unsw", [tmp_path], prefer_version="v1")["version"] == "v1"
    assert load_serving_artifacts("unsw", [tmp_path])["version"] == "v2"


def test_uncalibrated_model_is_rejected(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    if hasattr(model, "calibrator_"):
        del model.calibrator_
    _write_v1(tmp_path, model, anomaly, X_hold, y_hold)
    with pytest.raises(ArtifactError, match="not calibrated"):
        load_serving_artifacts("unsw", [tmp_path])


def test_feature_count_mismatch_is_rejected(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    model.calibrate(X_hold, y_hold)
    _write_v1(tmp_path, model, anomaly, X_hold, y_hold, feature_names=FEATURE_NAMES[:-1])
    with pytest.raises(ArtifactError, match="columns"):
        load_serving_artifacts("unsw", [tmp_path])


def test_pool_column_mismatch_is_rejected(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    model.calibrate(X_hold, y_hold)
    _write_v1(tmp_path, model, anomaly, X_hold[:, :-1], y_hold)
    with pytest.raises(ArtifactError):
        load_serving_artifacts("unsw", [tmp_path])


def test_missing_files_listed_in_error(tmp_path):
    with pytest.raises(ArtifactError, match="unsw_ensemble_model.pkl"):
        load_serving_artifacts("unsw", [tmp_path])


def test_search_dirs_are_tried_in_order(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    model.calibrate(X_hold, y_hold)
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _write_v1(second, model, anomaly, X_hold, y_hold)
    assert load_serving_artifacts("unsw", [first, second])["version"] == "v1"


def test_legacy_two_learner_ensemble_predicts_and_explains(trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    legacy = _make_legacy(model, X_train, y_train)
    legacy.calibrate(X_hold, y_hold)

    assert not hasattr(legacy, "base_rf_")
    proba = legacy.predict_proba_calibrated(X_hold)
    assert proba.shape == (len(X_hold),)

    explainer = ExplainabilityModule(legacy, FEATURE_NAMES)
    assert explainer.explainer_rf is None and explainer.w_rf == 0.0
    explanation = explainer.explain(X_hold[:3], top_k=4)
    assert len(explanation) == 3 and all(len(e) == 4 for e in explanation)
    importance = explainer.global_importance(X_hold[:50])
    assert set(importance) == set(FEATURE_NAMES)


def test_three_learner_explanation_still_uses_all_learners(trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    explainer = ExplainabilityModule(model, FEATURE_NAMES)
    assert explainer.explainer_rf is not None
    assert explainer.w_rf == pytest.approx(float(model.meta_learner_.coef_[0][2]))
    combined = explainer._combined_shap(X_hold[:5])
    assert combined.shape == (5, N_FEATURES)


def test_legacy_ensemble_works_end_to_end_through_pipeline(tmp_path, trained):
    from src.csp_astar_planner import CSPAStarPlanner, NetworkTopology
    from src.dqn_agent import DQNAgent
    from src.pipeline_orchestrator import IntegratedPipeline

    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    legacy = _make_legacy(model, X_train, y_train)
    legacy.calibrate(X_hold, y_hold)
    _write_v1(tmp_path, legacy, anomaly, X_hold, y_hold)
    artifacts = load_serving_artifacts("unsw", [tmp_path])

    pipeline = IntegratedPipeline(
        ensemble_model=artifacts["ensemble"], anomaly_model=artifacts["anomaly"],
        explainer=ExplainabilityModule(artifacts["ensemble"], artifacts["feature_names"]),
        csp_planner=CSPAStarPlanner(NetworkTopology(n_zones=5, seed=1)),
        rl_agent=DQNAgent(state_dim=13, action_dim=5), hitl_policy=artifacts["hitl_policy"],
        feature_names=artifacts["feature_names"],
    )
    sources = set()
    for row in artifacts["X_pool"][:25]:
        result = pipeline.process_flow(row, raw_feature_dict=dict(zip(FEATURE_NAMES, row.tolist())))
        sources.add(result["stages"]["classification"]["source"])
    assert sources == {"ml_pipeline"}


def test_behavior_fill_values_roundtrip_through_v2_artifacts(tmp_path, trained):
    model, anomaly, X_train, y_train, X_hold, y_hold = _fresh_model(trained)
    fill = {"fwd_bwd_packet_ratio": 3.0, "fwd_bwd_byte_ratio": 900.0, "packets_per_sec": 12.0, "bytes_per_sec": 5000.0}
    save_v2_artifacts("unsw", model, X_hold, y_hold, FEATURE_NAMES, tmp_path, behavior_fill=fill)
    with open(tmp_path / v2_filenames("unsw")["anomaly"], "wb") as f:
        pickle.dump(anomaly, f)
    assert load_serving_artifacts("unsw", [tmp_path])["behavior_fill"] == fill
