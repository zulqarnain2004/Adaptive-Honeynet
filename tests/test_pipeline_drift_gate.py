import numpy as np
import pytest

from src.checkpoint_manager import ModelCheckpointManager
from src.drift_detection import DriftDetector
from src.message_bus import MessageBus
from src.pipeline_orchestrator import IntegratedPipeline
from src.retraining_gate import GateThresholds, PoisoningFilter, RetrainingGate, StagingStore, TriggerConfig
from tests.test_pipeline_rl_state import _RecordingAgent, _SettableModel, _StubAnomalyModel, _StubExplainer, _StubPlanner
from tests.test_retraining_gate import D, _attack_a, _benign, _dataset, _trainer


def _pipeline(detector, interval=250, window=300):
    model = _SettableModel()
    return model, IntegratedPipeline(
        ensemble_model=model, anomaly_model=_StubAnomalyModel(), explainer=_StubExplainer(),
        csp_planner=_StubPlanner(), rl_agent=_RecordingAgent(action=0), hitl_policy={"t_low": 0.3, "t_high": 0.9},
        feature_names=[f"f{i}" for i in range(D)], drift_detector=detector, drift_window=window,
        drift_check_interval=interval,
    )


def _feed(pipeline, X):
    for row in X:
        pipeline.process_flow(row.astype("float32"))


def test_message_bus_history_is_bounded():
    bus = MessageBus(max_history=10)
    for i in range(100):
        bus.publish("t", {"i": i})
    assert len(bus.history()) == 10 and bus.history()[-1]["i"] == 99


def test_stable_traffic_reports_stable_and_publishes_no_drift_event():
    rng = np.random.RandomState(0)
    detector = DriftDetector(_benign(2000, rng))
    model, pipeline = _pipeline(detector)
    _feed(pipeline, _benign(260, rng))
    assert pipeline.last_drift["verdict"] in ("STABLE", "MODERATE_DRIFT_MONITOR")
    assert pipeline.bus.history("drift.detected") == []
    assert pipeline.bus.history("drift.checked")


def test_shifted_traffic_publishes_drift_event():
    rng = np.random.RandomState(0)
    detector = DriftDetector(_benign(2000, rng))
    model, pipeline = _pipeline(detector)
    _feed(pipeline, _attack_a(260, rng))
    assert pipeline.last_drift["verdict"] == "CRITICAL_DRIFT_RETRAIN_RECOMMENDED"
    assert pipeline.bus.history("drift.detected")


def test_no_drift_checks_without_detector_or_before_window_fills():
    rng = np.random.RandomState(0)
    model, pipeline = _pipeline(None)
    _feed(pipeline, _attack_a(260, rng))
    assert pipeline.last_drift is None
    detector = DriftDetector(_benign(2000, rng))
    model, pipeline = _pipeline(detector, interval=400, window=500)
    _feed(pipeline, _attack_a(300, rng))
    assert pipeline.last_drift is None


def test_drift_event_flags_gate_and_promotion_swaps_pipeline_model(tmp_path):
    rng = np.random.RandomState(0)
    base_X, base_y = _dataset(600, 300, _attack_a, seed=0)
    ref_X, ref_y = _dataset(400, 200, _attack_a, seed=1)
    gate = RetrainingGate(
        current_model=_trainer(base_X, base_y), trainer=_trainer, checkpoint=ModelCheckpointManager(tmp_path, "clf"),
        base_data=(base_X, base_y), reference_sets={"reference": (ref_X, ref_y)}, staging=StagingStore(D),
        poison_filter=PoisoningFilter(base_X), thresholds=GateThresholds(), trigger=TriggerConfig(min_new_samples=10**9),
    )
    detector = DriftDetector(_benign(2000, rng))
    model, pipeline = _pipeline(detector)
    pipeline.attach_gate(gate)
    _feed(pipeline, _attack_a(260, rng))
    assert gate.drift_flag == "CRITICAL_DRIFT_RETRAIN_RECOMMENDED"
    assert gate.should_run()[1].startswith("drift:")

    replacement = _SettableModel()
    gate.on_promote(replacement)
    assert pipeline.model is replacement


def test_drift_detector_needs_minimum_samples_and_bias_correction_prevents_false_alarms():
    rng = np.random.RandomState(1)
    base = rng.randn(5000, 30).astype("float32")
    detector = DriftDetector(base)
    assert detector.check(rng.randn(50, 30).astype("float32"))["verdict"] == "INSUFFICIENT_DATA"
    false_critical = sum(
        detector.check(rng.randn(250, 30).astype("float32"))["verdict"] == "CRITICAL_DRIFT_RETRAIN_RECOMMENDED"
        for _ in range(20)
    )
    assert false_critical == 0
    shifted = rng.randn(250, 30).astype("float32")
    shifted[:, 0] += 1.5
    assert detector.check(shifted)["verdict"] == "CRITICAL_DRIFT_RETRAIN_RECOMMENDED"


def test_uncorrected_psi_is_biased_upward_on_small_windows():
    rng = np.random.RandomState(2)
    base = rng.randn(5000, 6).astype("float32")
    raw = DriftDetector(base, correct_small_sample_bias=False, min_samples=10)
    fixed = DriftDetector(base, min_samples=10)
    window = rng.randn(60, 6).astype("float32")
    assert raw.check(window)["max_psi"] > fixed.check(window)["max_psi"]
