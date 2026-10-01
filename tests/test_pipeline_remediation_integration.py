"""
Integration test for the remediation wiring added to
src.pipeline_orchestrator.IntegratedPipeline.

Uses lightweight stub models (not the real trained ensemble/RL/CSP
artifacts, which require the full UNSW-NB15 data pipeline) so this test
runs fast and in isolation, while still exercising the REAL
IntegratedPipeline.process_flow() code path end-to-end, including the
new remediation stage.
"""

import numpy as np
import pytest

from src.pipeline_orchestrator import IntegratedPipeline
from src.remediation_engine import RemediationEngine, AssetCriticality, ActionType


class _StubModel:
    """Returns a fixed calibrated confidence, regardless of input."""
    def __init__(self, confidence: float):
        self.confidence = confidence

    def predict_proba_calibrated(self, X):
        return np.full(X.shape[0], self.confidence, dtype="float32")


class _StubAnomalyModel:
    def flag(self, X):
        return np.zeros(X.shape[0], dtype="int8")


class _StubExplainer:
    def explain(self, X, top_k=5):
        return [[{"feature": "f0", "shap_value": 0.1, "feature_value": 1.0}] for _ in range(X.shape[0])]


class _StubRLAgent:
    action_dim = 3

    def act(self, state):
        return 1


class _StubCSPPlanner:
    def plan_move(self, current_zone, target_zone, requirements, min_stealth):
        return {"success": True, "path": [current_zone, target_zone]}


def _build_pipeline(confidence: float, remediation_engine=None):
    return IntegratedPipeline(
        ensemble_model=_StubModel(confidence),
        anomaly_model=_StubAnomalyModel(),
        explainer=_StubExplainer(),
        csp_planner=_StubCSPPlanner(),
        rl_agent=_StubRLAgent(),
        hitl_policy={"t_low": 0.3, "t_high": 0.9},
        feature_names=["f0", "f1"],
        remediation_engine=remediation_engine,
    )


def test_auto_attack_triggers_autonomous_remediation():
    """High confidence (>= t_high) -> auto_attack -> remediation should
    execute autonomously for a LOW-criticality default asset."""
    pipeline = _build_pipeline(confidence=0.95)
    X_row = np.random.RandomState(0).randn(2).astype("float32")

    result = pipeline.process_flow(
        X_row, node_id="node-42", attack_type="scan",
        asset_criticality=AssetCriticality.LOW,
    )

    assert result["stages"]["hitl_routing"] == "auto_attack"
    remediation = result["stages"]["remediation"]
    assert remediation is not None
    assert remediation["action"] != ActionType.ESCALATE.value
    assert remediation["executed"] is True
    assert remediation["verified"] is True
    assert pipeline.remediation_engine.network_state.is_isolated("node-42") or \
        pipeline.remediation_engine.network_state.is_ip_blocked("node-42")


def test_escalated_decision_queues_remediation_for_approval():
    """Mid-confidence (between t_low and t_high) -> escalate_hitl ->
    remediation should be QUEUED, not executed."""
    pipeline = _build_pipeline(confidence=0.5)
    X_row = np.random.RandomState(1).randn(2).astype("float32")

    result = pipeline.process_flow(
        X_row, node_id="node-99", attack_type="bruteforce",
        asset_criticality=AssetCriticality.MEDIUM,
    )

    assert result["stages"]["hitl_routing"] == "escalate_hitl"
    remediation = result["stages"]["remediation"]
    assert remediation["action"] == "pending_hitl_approval"
    record_id = remediation["record_id"]
    assert record_id in pipeline.remediation_hitl.pending
    # nothing should have been executed yet
    assert not pipeline.remediation_engine.network_state.is_session_killed("node-99")

    # analyst approves -> now it should execute
    pipeline.remediation_hitl.approve(record_id, analyst="test_analyst")
    assert pipeline.remediation_engine.network_state.is_session_killed("node-99")


def test_auto_benign_never_triggers_remediation():
    pipeline = _build_pipeline(confidence=0.05)
    X_row = np.random.RandomState(2).randn(2).astype("float32")

    result = pipeline.process_flow(X_row, node_id="node-benign")

    assert result["stages"]["hitl_routing"] == "auto_benign"
    assert result["stages"]["remediation"] is None


def test_high_criticality_auto_attack_still_escalates_remediation():
    """Even though the CLASSIFICATION is confidently auto_attack, the
    remediation POLICY independently declines autonomy for HIGH
    criticality assets — this is the key safety property."""
    pipeline = _build_pipeline(confidence=0.99)
    X_row = np.random.RandomState(3).randn(2).astype("float32")

    result = pipeline.process_flow(
        X_row, node_id="node-critical-db", attack_type="apt",
        asset_criticality=AssetCriticality.HIGH,
    )

    assert result["stages"]["hitl_routing"] == "auto_attack"
    remediation = result["stages"]["remediation"]
    assert remediation["action"] == ActionType.ESCALATE.value
    assert remediation["executed"] is False
    assert not pipeline.remediation_engine.network_state.is_isolated("node-critical-db")
