"""Unit tests for src.message_bus, src.fail_safe, src.checkpoint_manager, src.drift_detection"""

import numpy as np
import pytest
import tempfile
from pathlib import Path

from src.message_bus import MessageBus
from src.fail_safe import FailSafeMonitor
from src.checkpoint_manager import ModelCheckpointManager
from src.drift_detection import DriftDetector, _psi_for_feature


# --- MessageBus ---

def test_message_bus_delivers_to_subscriber():
    bus = MessageBus()
    received = []
    bus.subscribe("test.topic", lambda msg: received.append(msg))
    bus.publish("test.topic", {"value": 42})
    assert len(received) == 1
    assert received[0]["value"] == 42


def test_message_bus_topic_isolation():
    bus = MessageBus()
    received_a, received_b = [], []
    bus.subscribe("topic.a", lambda msg: received_a.append(msg))
    bus.subscribe("topic.b", lambda msg: received_b.append(msg))
    bus.publish("topic.a", {"x": 1})
    assert len(received_a) == 1
    assert len(received_b) == 0


def test_message_bus_history():
    bus = MessageBus()
    bus.publish("t1", {"a": 1})
    bus.publish("t2", {"b": 2})
    assert len(bus.history()) == 2
    assert len(bus.history("t1")) == 1


# --- FailSafeMonitor ---

def test_fail_safe_passes_through_success():
    monitor = FailSafeMonitor(timeout_seconds=1.0)
    result, used_fallback = monitor.run_stage("test", lambda: 42)
    assert result == 42
    assert used_fallback is False


def test_fail_safe_catches_exception():
    monitor = FailSafeMonitor(timeout_seconds=1.0)
    def broken():
        raise ValueError("boom")
    result, used_fallback = monitor.run_stage("test", broken)
    assert result is None
    assert used_fallback is True
    assert monitor.fallback_active is True
    assert monitor.fallback_activation_count == 1


def test_fail_safe_static_rule_flags_low_ttl():
    out = FailSafeMonitor.static_rule_classify({"sttl": 5, "dur": 0.1})
    assert out["prediction"] == 1
    assert out["source"] == "fallback_static_rule"


def test_fail_safe_static_rule_passes_normal_traffic():
    out = FailSafeMonitor.static_rule_classify({"sttl": 64, "dur": 0.5})
    assert out["prediction"] == 0


def test_fail_safe_reset_clears_active_flag():
    monitor = FailSafeMonitor()
    monitor.run_stage("test", lambda: (_ for _ in ()).throw(ValueError()))
    assert monitor.fallback_active is True
    monitor.reset()
    assert monitor.fallback_active is False


# --- ModelCheckpointManager ---

@pytest.fixture
def tmp_ckpt_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def test_checkpoint_save_and_load(tmp_ckpt_dir):
    manager = ModelCheckpointManager(tmp_ckpt_dir, "test_model")
    fake_model = {"weights": [1, 2, 3]}
    v1 = manager.save_checkpoint(fake_model, metrics={"accuracy": 0.9})
    loaded = manager.load_current()
    assert loaded == fake_model
    assert v1 == 1


def test_checkpoint_rollback_on_degradation(tmp_ckpt_dir):
    manager = ModelCheckpointManager(tmp_ckpt_dir, "test_model")
    v1 = manager.save_checkpoint({"m": "good"}, metrics={"accuracy": 0.95})
    v2 = manager.save_checkpoint({"m": "bad"}, metrics={"accuracy": 0.80}, set_as_current=False)

    result = manager.rollback_if_degraded(v2, metric_name="accuracy", max_allowed_drop=0.02)
    assert result["rolled_back"] is True
    assert result["reverted_to_version"] == v1
    assert manager.load_current() == {"m": "good"}


def test_checkpoint_no_rollback_on_acceptable_change(tmp_ckpt_dir):
    manager = ModelCheckpointManager(tmp_ckpt_dir, "test_model")
    manager.save_checkpoint({"m": "v1"}, metrics={"accuracy": 0.95})
    v2 = manager.save_checkpoint({"m": "v2"}, metrics={"accuracy": 0.94}, set_as_current=False)

    result = manager.rollback_if_degraded(v2, metric_name="accuracy", max_allowed_drop=0.02)
    assert result["rolled_back"] is False
    assert manager.load_current() == {"m": "v2"}


# --- DriftDetector ---

def test_psi_zero_for_identical_distributions():
    rng = np.random.RandomState(0)
    data = rng.randn(1000)
    psi = _psi_for_feature(data, data.copy())
    assert psi == pytest.approx(0.0, abs=1e-6)


def test_psi_high_for_shifted_distribution():
    rng = np.random.RandomState(0)
    baseline = rng.randn(1000)
    shifted = rng.randn(1000) * 3 + 10
    psi = _psi_for_feature(baseline, shifted)
    assert psi > 1.0  # a large, obvious shift should produce a large PSI


def test_drift_detector_stable_verdict():
    rng = np.random.RandomState(0)
    baseline = rng.randn(2000, 3)
    current = rng.randn(500, 3)  # same distribution, different draw
    detector = DriftDetector(baseline, feature_names=["a", "b", "c"])
    result = detector.check(current)
    assert result["verdict"] == "STABLE"


def test_drift_detector_critical_verdict():
    rng = np.random.RandomState(0)
    baseline = rng.randn(2000, 3)
    shifted = rng.randn(500, 3) * 5 + 20
    detector = DriftDetector(baseline, feature_names=["a", "b", "c"])
    result = detector.check(shifted)
    assert result["verdict"] == "CRITICAL_DRIFT_RETRAIN_RECOMMENDED"
    assert result["n_features_critical"] == 3
