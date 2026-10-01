import pytest

from src.remediation_engine import (
    RemediationPolicy, ActionType, AssetCriticality,
    NetworkState, SimulatedExecutor, RealExecutor, VerificationChecker,
    RemediationEngine, RemediationHITLGateway,
)


# ---------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------

def test_policy_escalates_below_confidence_floor():
    policy = RemediationPolicy(autonomous_confidence_floor=0.9)
    assert policy.decide(0.5, AssetCriticality.LOW) == ActionType.ESCALATE


def test_policy_never_autonomous_on_high_criticality():
    policy = RemediationPolicy(autonomous_confidence_floor=0.9)
    assert policy.decide(0.999, AssetCriticality.HIGH) == ActionType.ESCALATE


def test_policy_medium_criticality_allows_only_kill_session():
    policy = RemediationPolicy(autonomous_confidence_floor=0.9)
    action = policy.decide(0.95, AssetCriticality.MEDIUM)
    assert action == ActionType.KILL_SESSION


def test_policy_low_criticality_ddos_blocks_ip():
    policy = RemediationPolicy(autonomous_confidence_floor=0.9)
    action = policy.decide(0.95, AssetCriticality.LOW, attack_type="DDoS")
    assert action == ActionType.BLOCK_IP


def test_policy_low_criticality_generic_attack_isolates():
    policy = RemediationPolicy(autonomous_confidence_floor=0.9)
    action = policy.decide(0.95, AssetCriticality.LOW, attack_type="reconnaissance")
    assert action == ActionType.ISOLATE_NODE


# ---------------------------------------------------------------------
# Executors + verification
# ---------------------------------------------------------------------

def test_simulated_executor_isolate_mutates_state():
    state = NetworkState()
    executor = SimulatedExecutor(state)
    assert executor.isolate_node("node-1") is True
    assert state.is_isolated("node-1")


def test_simulated_executor_kill_session_mutates_state():
    state = NetworkState()
    executor = SimulatedExecutor(state)
    executor.kill_session("sess-42")
    assert state.is_session_killed("sess-42")


def test_simulated_executor_block_ip_mutates_state():
    state = NetworkState()
    executor = SimulatedExecutor(state)
    executor.block_ip("10.0.0.5")
    assert state.is_ip_blocked("10.0.0.5")


def test_verification_checker_confirms_true_state():
    state = NetworkState()
    state.isolated_nodes.add("node-9")
    verifier = VerificationChecker(state)
    assert verifier.verify(ActionType.ISOLATE_NODE, "node-9") is True
    assert verifier.verify(ActionType.ISOLATE_NODE, "node-not-isolated") is False


def test_real_executor_raises_not_implemented():
    executor = RealExecutor()
    with pytest.raises(NotImplementedError):
        executor.isolate_node("node-1")
    with pytest.raises(NotImplementedError):
        executor.kill_session("sess-1")
    with pytest.raises(NotImplementedError):
        executor.block_ip("1.2.3.4")


# ---------------------------------------------------------------------
# Engine: decide -> execute -> verify -> audit -> rollback
# ---------------------------------------------------------------------

def test_engine_autonomous_action_executes_and_verifies():
    engine = RemediationEngine()
    record = engine.handle_event(
        "node-low-1", confidence=0.97, criticality=AssetCriticality.LOW, attack_type="scan",
    )
    assert record.action_type == ActionType.ISOLATE_NODE
    assert record.executed is True
    assert record.verified is True
    assert engine.network_state.is_isolated("node-low-1")
    assert len(engine.audit_log) == 1


def test_engine_high_criticality_never_autonomously_executes():
    engine = RemediationEngine()
    record = engine.handle_event(
        "node-high-1", confidence=0.999, criticality=AssetCriticality.HIGH, attack_type="apt",
    )
    assert record.action_type == ActionType.ESCALATE
    assert record.executed is False
    assert not engine.network_state.is_isolated("node-high-1")


def test_engine_low_confidence_never_autonomously_executes():
    engine = RemediationEngine()
    record = engine.handle_event(
        "node-x", confidence=0.4, criticality=AssetCriticality.LOW, attack_type="scan",
    )
    assert record.action_type == ActionType.ESCALATE
    assert record.executed is False


def test_engine_rollback_reverses_executed_action():
    engine = RemediationEngine()
    record = engine.handle_event(
        "node-low-2", confidence=0.97, criticality=AssetCriticality.LOW, attack_type="scan",
    )
    assert engine.network_state.is_isolated("node-low-2")

    success = engine.rollback(record.record_id)
    assert success is True
    assert not engine.network_state.is_isolated("node-low-2")
    assert record.rolled_back is True


def test_engine_rollback_fails_on_unexecuted_action():
    engine = RemediationEngine()
    record = engine.handle_event(
        "node-high-2", confidence=0.999, criticality=AssetCriticality.HIGH, attack_type="apt",
    )
    assert engine.rollback(record.record_id) is False


def test_engine_rollback_fails_on_unknown_record_id():
    engine = RemediationEngine()
    assert engine.rollback("nonexistent-id") is False


def test_engine_rollback_is_idempotent_not_double_applied():
    engine = RemediationEngine()
    record = engine.handle_event(
        "node-low-3", confidence=0.97, criticality=AssetCriticality.LOW, attack_type="scan",
    )
    assert engine.rollback(record.record_id) is True
    # second rollback attempt on the same record should be a no-op, not an error
    assert engine.rollback(record.record_id) is False


# ---------------------------------------------------------------------
# Action-level HITL gateway
# ---------------------------------------------------------------------

def test_hitl_gateway_queues_and_approves():
    engine = RemediationEngine()
    gateway = RemediationHITLGateway(engine)

    record_id = gateway.queue_for_approval(
        "node-med-1", confidence=0.6, criticality=AssetCriticality.MEDIUM,
        attack_type="bruteforce", proposed_action=ActionType.KILL_SESSION,
    )
    assert record_id in gateway.pending
    assert not engine.network_state.is_session_killed("node-med-1")

    record = gateway.approve(record_id, analyst="analyst_1")
    assert record.executed is True
    assert record.approved_by == "analyst_1"
    assert engine.network_state.is_session_killed("node-med-1")
    assert record_id not in gateway.pending
    assert record in engine.audit_log


def test_hitl_gateway_deny_does_not_execute():
    engine = RemediationEngine()
    gateway = RemediationHITLGateway(engine)

    record_id = gateway.queue_for_approval(
        "node-med-2", confidence=0.6, criticality=AssetCriticality.MEDIUM,
        attack_type="bruteforce", proposed_action=ActionType.KILL_SESSION,
    )
    gateway.deny(record_id, analyst="analyst_2")

    assert record_id not in gateway.pending
    assert not engine.network_state.is_session_killed("node-med-2")
    assert gateway.decisions_log[-1]["decision"] == "denied"


def test_hitl_gateway_audit_trail_records_approver():
    engine = RemediationEngine()
    gateway = RemediationHITLGateway(engine)
    record_id = gateway.queue_for_approval(
        "node-med-3", confidence=0.6, criticality=AssetCriticality.MEDIUM,
        attack_type="bruteforce", proposed_action=ActionType.KILL_SESSION,
    )
    gateway.approve(record_id, analyst="analyst_3")
    assert gateway.decisions_log[-1] == {
        "record_id": record_id, "decision": "approved", "analyst": "analyst_3",
    }
