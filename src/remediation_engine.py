"""
Adaptive Deception Mesh — Remediation Engine (post-Phase-3 extension)

Everything built through Phase 3 stops at DECEPTION: on a confirmed
attack, the RL agent repositions honeypots to redirect/trap the
attacker, but nothing touches the real compromised node. This module
adds the missing piece — ACTIVE RESPONSE against the real asset — while
keeping the same safety patterns already used elsewhere in this project
(fail-safe fallback, checkpoint/rollback, HITL gating).

Architecture, matching what was scoped in chat:
  1. RemediationPolicy   — decision layer: (attack_type, confidence,
                            asset_criticality) -> allowed action, or
                            "escalate" if policy doesn't permit autonomy.
  2. Executor             — pluggable action backend. RealExecutor is left
                            as an interface stub (no real firewall/EDR/SDN
                            access exists in this dev sandbox — this is an
                            infrastructure-integration constraint, not a
                            code gap); SimulatedExecutor is the default
                            and is what's actually exercised by tests and
                            the demo, mutating an in-memory NetworkState
                            so the whole loop is genuinely runnable and
                            testable end-to-end.
  3. VerificationChecker  — confirms an action had the intended effect
                            against NetworkState (mirrors the project's
                            existing verify-before-trust pattern, e.g.
                            drift_detection.py / checkpoint_manager.py).
  4. RemediationEngine    — orchestrates decide -> execute -> verify ->
                            audit -> rollback-on-failure-or-false-positive.
  5. RemediationHITLGateway — action-level approval queue + audit trail,
                            extending (not replacing) the existing
                            classification-level HITL gateway in
                            hitl_threshold.py / pipeline_orchestrator.py.

IMPORTANT SCOPE NOTE (state this honestly in the report): this is a
functioning DECISION + EXECUTION + VERIFICATION + ROLLBACK loop, proven
against an in-memory simulated network state with full test coverage.
It has NOT been integrated with a real firewall/EDR/SDN backend — doing
so requires actual network infrastructure (the planned VPS) that this
dev sandbox does not have. RealExecutor's methods raise
NotImplementedError with a docstring pointing at what a real
integration would call (iptables/security-group APIs, an EDR agent
API, etc.) so the swap-in point is explicit rather than silently wrong.
"""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum


class ActionType(str, Enum):
    ISOLATE_NODE = "isolate_node"
    KILL_SESSION = "kill_session"
    BLOCK_IP = "block_ip"
    NO_ACTION = "no_action"
    ESCALATE = "escalate"  # policy declines to act autonomously


class AssetCriticality(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"       # e.g. production database, domain controller


# ---------------------------------------------------------------------
# 1. Policy layer
# ---------------------------------------------------------------------

class RemediationPolicy:
    """
    Maps (confidence, asset_criticality, attack_type) -> allowed action.

    Deliberately conservative defaults, mirroring the project's existing
    HITL philosophy (missed attacks are bad, but a wrongful auto-isolation
    of a HIGH-criticality asset is worse — an outage you caused yourself):

    - HIGH-criticality assets NEVER get autonomous destructive action
      (isolate/kill), regardless of confidence — always escalated.
    - MEDIUM-criticality assets allow autonomous KILL_SESSION (reversible,
      low blast radius) at high confidence, but ISOLATE_NODE still
      escalates (isolation is harder to reverse cleanly / more disruptive).
    - LOW-criticality assets allow full autonomous action at high
      confidence.
    - Below the confidence floor, always escalate regardless of asset
      criticality — this reuses the same t_high concept as the existing
      classifier HITL gate (hitl_threshold.py), applied to the action
      decision rather than the classification decision.
    """

    def __init__(self, autonomous_confidence_floor: float = 0.90):
        self.autonomous_confidence_floor = autonomous_confidence_floor

    def decide(self, confidence: float, criticality: AssetCriticality,
               attack_type: str = "unknown") -> ActionType:
        if confidence < self.autonomous_confidence_floor:
            return ActionType.ESCALATE

        if criticality == AssetCriticality.HIGH:
            return ActionType.ESCALATE

        if criticality == AssetCriticality.MEDIUM:
            return ActionType.KILL_SESSION

        # LOW criticality, high confidence — full autonomy
        if attack_type.lower() in ("ddos", "flood", "bruteforce"):
            return ActionType.BLOCK_IP
        return ActionType.ISOLATE_NODE


# ---------------------------------------------------------------------
# 2. Executors
# ---------------------------------------------------------------------

@dataclass
class NetworkState:
    """
    In-memory stand-in for real infrastructure state. A real deployment
    would query the firewall/EDR/SDN controller directly instead of
    holding this in Python memory — this exists so the engine is
    genuinely testable without live infrastructure.
    """
    isolated_nodes: set = field(default_factory=set)
    killed_sessions: set = field(default_factory=set)
    blocked_ips: set = field(default_factory=set)

    def is_isolated(self, node_id: str) -> bool:
        return node_id in self.isolated_nodes

    def is_session_killed(self, session_id: str) -> bool:
        return session_id in self.killed_sessions

    def is_ip_blocked(self, ip: str) -> bool:
        return ip in self.blocked_ips


class Executor(ABC):
    @abstractmethod
    def isolate_node(self, node_id: str) -> bool:
        ...

    @abstractmethod
    def kill_session(self, session_id: str) -> bool:
        ...

    @abstractmethod
    def block_ip(self, ip: str) -> bool:
        ...

    @abstractmethod
    def undo(self, action: "RemediationRecord") -> bool:
        ...


class SimulatedExecutor(Executor):
    """
    Default executor. Actually mutates a NetworkState object rather than
    just logging — so verification/rollback below is checking real
    (in-memory) state changes, not just trusting that the action "would
    have" worked.
    """

    def __init__(self, network_state: NetworkState = None):
        self.state = network_state or NetworkState()

    def isolate_node(self, node_id: str) -> bool:
        self.state.isolated_nodes.add(node_id)
        return True

    def kill_session(self, session_id: str) -> bool:
        self.state.killed_sessions.add(session_id)
        return True

    def block_ip(self, ip: str) -> bool:
        self.state.blocked_ips.add(ip)
        return True

    def undo(self, action: "RemediationRecord") -> bool:
        if action.action_type == ActionType.ISOLATE_NODE:
            self.state.isolated_nodes.discard(action.target)
        elif action.action_type == ActionType.KILL_SESSION:
            self.state.killed_sessions.discard(action.target)
        elif action.action_type == ActionType.BLOCK_IP:
            self.state.blocked_ips.discard(action.target)
        else:
            return False
        return True


class RealExecutor(Executor):
    """
    Integration point for real infrastructure. Left unimplemented on
    purpose — this dev sandbox has no firewall/EDR/SDN access to
    integrate against (see module docstring). Each method documents what
    a real implementation would call.
    """

    def isolate_node(self, node_id: str) -> bool:
        raise NotImplementedError(
            "Wire to real infra: e.g. cloud security-group API, "
            "SDN controller (OpenFlow rule push), or VLAN reassignment."
        )

    def kill_session(self, session_id: str) -> bool:
        raise NotImplementedError(
            "Wire to real infra: e.g. EDR agent API session-kill call, "
            "or netfilter connection tracking drop."
        )

    def block_ip(self, ip: str) -> bool:
        raise NotImplementedError(
            "Wire to real infra: e.g. iptables/pfSense rule push, "
            "or cloud WAF IP block-list API."
        )

    def undo(self, action: "RemediationRecord") -> bool:
        raise NotImplementedError("Wire to the inverse of whichever real call performed the action.")


# ---------------------------------------------------------------------
# 3. Verification
# ---------------------------------------------------------------------

class VerificationChecker:
    """Confirms an executed action actually changed state as intended."""

    def __init__(self, network_state: NetworkState):
        self.state = network_state

    def verify(self, action_type: ActionType, target: str) -> bool:
        if action_type == ActionType.ISOLATE_NODE:
            return self.state.is_isolated(target)
        if action_type == ActionType.KILL_SESSION:
            return self.state.is_session_killed(target)
        if action_type == ActionType.BLOCK_IP:
            return self.state.is_ip_blocked(target)
        return True  # NO_ACTION / ESCALATE have nothing to verify


# ---------------------------------------------------------------------
# 4. Audit trail + engine
# ---------------------------------------------------------------------

@dataclass
class RemediationRecord:
    record_id: str
    action_type: ActionType
    target: str
    confidence: float
    criticality: AssetCriticality
    attack_type: str
    executed: bool
    verified: bool
    rolled_back: bool = False
    approved_by: str = None
    timestamp: float = field(default_factory=time.time)


class RemediationEngine:
    """
    decide -> (autonomous or HITL-gated) execute -> verify -> audit,
    with rollback available for any past action (false positive found
    later, or verification failed).
    """

    def __init__(self, policy: RemediationPolicy = None, executor: Executor = None,
                 network_state: NetworkState = None):
        self.network_state = network_state or NetworkState()
        self.policy = policy or RemediationPolicy()
        self.executor = executor or SimulatedExecutor(self.network_state)
        self.verifier = VerificationChecker(self.network_state)
        self.audit_log: list[RemediationRecord] = []

    def handle_event(self, target: str, confidence: float,
                      criticality: AssetCriticality, attack_type: str = "unknown") -> RemediationRecord:
        """
        Runs the full decide/execute/verify/audit loop for one detected
        attack event. If policy escalates, the action is recorded as
        NOT executed and queued for human approval (see
        RemediationHITLGateway) rather than acted on.
        """
        action_type = self.policy.decide(confidence, criticality, attack_type)

        record = RemediationRecord(
            record_id=str(uuid.uuid4()), action_type=action_type, target=target,
            confidence=confidence, criticality=criticality, attack_type=attack_type,
            executed=False, verified=False,
        )

        if action_type == ActionType.ESCALATE:
            self.audit_log.append(record)
            return record

        executed = self._execute(action_type, target)
        record.executed = executed
        record.verified = self.verifier.verify(action_type, target) if executed else False
        self.audit_log.append(record)
        return record

    def _execute(self, action_type: ActionType, target: str) -> bool:
        if action_type == ActionType.ISOLATE_NODE:
            return self.executor.isolate_node(target)
        if action_type == ActionType.KILL_SESSION:
            return self.executor.kill_session(target)
        if action_type == ActionType.BLOCK_IP:
            return self.executor.block_ip(target)
        return False

    def rollback(self, record_id: str) -> bool:
        """Reverses a previously executed action — e.g. confirmed false positive."""
        record = next((r for r in self.audit_log if r.record_id == record_id), None)
        if record is None or not record.executed or record.rolled_back:
            return False
        success = self.executor.undo(record)
        if success:
            record.rolled_back = True
        return success


# ---------------------------------------------------------------------
# 5. Action-level HITL gateway
# ---------------------------------------------------------------------

class RemediationHITLGateway:
    """
    Extends the project's existing classification-level HITL gateway
    (hitl_threshold.py routes UNCERTAIN CLASSIFICATIONS to a human) with
    an action-level equivalent: escalated remediation DECISIONS queue
    here for a human to approve or deny, with an audit trail of who
    approved what and when — per the "expanded HITL gateway" requirement.
    """

    def __init__(self, engine: RemediationEngine):
        self.engine = engine
        self.pending: dict[str, RemediationRecord] = {}
        self.decisions_log: list[dict] = []

    def queue_for_approval(self, target: str, confidence: float,
                            criticality: AssetCriticality, attack_type: str,
                            proposed_action: ActionType) -> str:
        record = RemediationRecord(
            record_id=str(uuid.uuid4()), action_type=proposed_action, target=target,
            confidence=confidence, criticality=criticality, attack_type=attack_type,
            executed=False, verified=False,
        )
        self.pending[record.record_id] = record
        return record.record_id

    def approve(self, record_id: str, analyst: str) -> RemediationRecord:
        record = self.pending.pop(record_id)
        executed = self.engine._execute(record.action_type, record.target)
        record.executed = executed
        record.verified = self.engine.verifier.verify(record.action_type, record.target) if executed else False
        record.approved_by = analyst
        self.engine.audit_log.append(record)
        self.decisions_log.append({"record_id": record_id, "decision": "approved", "analyst": analyst})
        return record

    def deny(self, record_id: str, analyst: str) -> None:
        self.pending.pop(record_id)
        self.decisions_log.append({"record_id": record_id, "decision": "denied", "analyst": analyst})
