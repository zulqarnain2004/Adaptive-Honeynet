"""
Adaptive Deception Mesh — Integrated Pipeline Orchestrator (Phase 3)

Wires the standalone Phase 2 subsystems together into one working
pipeline, via the message bus:

  traffic features -> ML classifier (+ anomaly module in parallel)
                    -> SHAP explanation (final decision only)
                    -> HITL gateway (two-threshold policy)
                    -> [if action warranted] RL agent decision
                    -> CSP/A* validates + plans the RL agent's chosen move
                    -> published to dashboard/audit topics

Every stage runs through the FailSafeMonitor — a timeout or exception at
any stage falls back to the static rule-based classifier rather than
letting the pipeline silently go blind.
"""

import numpy as np

from src.message_bus import MessageBus
from src.fail_safe import FailSafeMonitor
from src.drift_detection import DriftDetector
from collections import deque

from src.rl_state import SessionStateStore, state_dim_for
from src.remediation_engine import (
    RemediationEngine, RemediationHITLGateway, AssetCriticality, ActionType,
)


class IntegratedPipeline:
    def __init__(self, ensemble_model, anomaly_model, explainer, csp_planner,
                 rl_agent, hitl_policy: dict, feature_names: list,
                 drift_detector: DriftDetector = None, timeout_seconds: float = 2.0,
                 remediation_engine: RemediationEngine = None,
                 default_asset_criticality: AssetCriticality = AssetCriticality.MEDIUM,
                 rl_state_store: SessionStateStore = None,
                 honeypot_requirements: dict = None, min_stealth: float = 0.3,
                 redirector=None, drift_window: int = 500, drift_check_interval: int = 250,
                 min_flows_between_moves: int = 0, min_budget_to_move: float = 0.0,
                 threat_intel=None):
        self.model = ensemble_model
        self.anomaly_model = anomaly_model
        self.explainer = explainer
        self.csp_planner = csp_planner
        self.rl_agent = rl_agent
        self.hitl_policy = hitl_policy  # {"t_low": ..., "t_high": ...}
        self.feature_names = feature_names
        self.drift_detector = drift_detector

        self.bus = MessageBus()
        self.fail_safe = FailSafeMonitor(timeout_seconds=timeout_seconds)

        # Remediation is additive: defaults to a fresh engine (simulated
        # executor, in-memory network state) if none is supplied, so the
        # pipeline is runnable standalone without real infrastructure.
        self.remediation_engine = remediation_engine or RemediationEngine()
        self.remediation_hitl = RemediationHITLGateway(self.remediation_engine)
        self.default_asset_criticality = default_asset_criticality

        n_zones = rl_agent.action_dim if rl_agent is not None else None
        if rl_agent is not None:
            expected_state_dim = state_dim_for(n_zones)
            q_net = getattr(rl_agent, "q_net", None)
            if q_net is not None and q_net.W1.shape[0] != expected_state_dim:
                raise ValueError(
                    f"RL agent expects state dim {q_net.W1.shape[0]} but the pipeline builds {expected_state_dim} "
                    f"for {n_zones} zones; retrain or delete the saved policy"
                )

        self.honeypot_requirements = honeypot_requirements or {"cpu": 1.0, "ram_gb": 1.0, "bandwidth_mbps": 10.0}
        self.min_stealth = min_stealth
        self.redirector = redirector
        self.threat_intel = threat_intel
        self.drift_window = deque(maxlen=drift_window)
        self.drift_check_interval = drift_check_interval
        self.flows_seen = 0
        self.min_flows_between_moves = min_flows_between_moves
        self.min_budget_to_move = min_budget_to_move
        self.flows_since_move = min_flows_between_moves
        self.last_drift = None
        self.current_zone = 0
        self.zone_allocated = False
        self._allocate_initial_zone()
        self.rl_state = None
        if rl_agent is not None:
            self.rl_state = rl_state_store if rl_state_store is not None else SessionStateStore(n_zones=n_zones)

    def process_flow(self, X_row: np.ndarray, raw_feature_dict: dict = None,
                      node_id: str = "unknown_node", attack_type: str = "unknown",
                      asset_criticality: "AssetCriticality" = None,
                      source_id: str = None, target_zone: int = None, now: float = None,
                      source_verified: bool = None) -> dict:
        """Runs one traffic flow through the full pipeline. X_row: shape (n_features,).

        node_id / attack_type / asset_criticality feed the remediation
        engine (added post-Phase-3) — identifies WHICH real node an
        auto_attack or escalated decision applies to, so remediation acts
        on (or queues approval for) the right asset rather than the
        classification alone.
        """
        result = {"stages": {}}
        X_row_2d = X_row.reshape(1, -1)

        clf_out, used_fallback = self.fail_safe.run_stage("classification", self._classify, X_row_2d)
        if used_fallback:
            clf_out = self.fail_safe.static_rule_classify(raw_feature_dict or {})
            self.bus.publish("alerts.fallback_activated", {"stage": "classification"})
        result["stages"]["classification"] = clf_out

        if not used_fallback:
            explanation, exp_fallback = self.fail_safe.run_stage("explanation", self._explain, X_row_2d)
            result["stages"]["explanation"] = explanation if not exp_fallback else None
        else:
            result["stages"]["explanation"] = None

        confidence = clf_out["confidence"]
        self._track_drift(X_row)

        t_low, t_high = self.hitl_policy["t_low"], self.hitl_policy["t_high"]
        if confidence < t_low:
            decision = "auto_benign"
        elif confidence >= t_high:
            decision = "auto_attack"
        else:
            decision = "escalate_hitl"
        ti_info = self.threat_intel.enrich(source_id) if self.threat_intel is not None else None
        if ti_info is not None and ti_info["matched"] and decision == "auto_benign":
            decision = "escalate_hitl"
            ti_info["escalated_from"] = "auto_benign"
        result["stages"]["threat_intel"] = ti_info
        result["stages"]["hitl_routing"] = decision
        self.bus.publish(f"decisions.{decision}", {"confidence": confidence})

        tracker = self.rl_state.tracker_for(source_id, now)
        tracker.update(confidence, decision, target_zone=target_zone)

        if decision in ("auto_attack", "escalate_hitl"):
            rl_out, rl_fallback = self.fail_safe.run_stage("rl_decision", self._rl_decide, tracker)
            result["stages"]["rl_action"] = rl_out if not rl_fallback else "fallback_no_reposition"

            if not rl_fallback and rl_out is not None:
                csp_out, csp_fallback = self.fail_safe.run_stage("csp_astar_planning", self._plan_move, rl_out)
                result["stages"]["csp_astar"] = csp_out if not csp_fallback else "fallback_no_move"
                if not csp_fallback and csp_out and csp_out.get("success"):
                    previous_zone = self.current_zone
                    new_zone = csp_out["path"][-1]
                    if new_zone != previous_zone:
                        self._reallocate(previous_zone, new_zone)
                        self.current_zone = new_zone
                        self.flows_since_move = 0
                        self.rl_state.record_move()
                        if self.redirector is not None:
                            follow_out, follow_fb = self.fail_safe.run_stage(
                                "redirect_follow", self.redirector.on_honeypot_moved, previous_zone, new_zone,
                            )
                            result["stages"]["redirect_follow"] = follow_out if not follow_fb else "fallback_no_redirect"
                    self.bus.publish("dashboard.topology_update", {"new_zone": self.current_zone})
        else:
            result["stages"]["rl_action"] = None
            result["stages"]["csp_astar"] = None

        if self.redirector is None:
            result["stages"]["redirect"] = None
        elif decision == "auto_attack" and source_id is not None:
            redirect_out, redirect_fb = self.fail_safe.run_stage("redirect", self._redirect, source_id, source_verified)
            result["stages"]["redirect"] = redirect_out if not redirect_fb else "fallback_no_redirect"
            self.bus.publish("redirect.applied", {"source": source_id, "result": result["stages"]["redirect"]})
        elif decision == "escalate_hitl" and source_id is not None:
            result["stages"]["redirect"] = {"action": "pending_hitl_approval", "source": source_id}
        else:
            result["stages"]["redirect"] = None

        # --- Remediation (post-Phase-3 addition) ---
        # Runs ALONGSIDE deception (RL/CSP above), not instead of it: the
        # honeynet still repositions to keep engaging the attacker, while
        # this decides whether the REAL asset also gets acted on.
        criticality = asset_criticality or self.default_asset_criticality
        if decision == "auto_attack":
            remediation_record, remediation_action = self._remediate_now(
                node_id, confidence, criticality, attack_type,
            )
            result["stages"]["remediation"] = {
                "action": remediation_action.value,
                "executed": remediation_record.executed,
                "verified": remediation_record.verified,
                "record_id": remediation_record.record_id,
            }
            self.bus.publish("remediation.executed", result["stages"]["remediation"])
        elif decision == "escalate_hitl":
            pending_id = self._queue_remediation_approval(node_id, confidence, criticality, attack_type)
            result["stages"]["remediation"] = {"action": "pending_hitl_approval", "record_id": pending_id}
            self.bus.publish("remediation.pending_approval", result["stages"]["remediation"])
        else:
            result["stages"]["remediation"] = None

        result["stages"]["rl_state"] = {**tracker.snapshot(), "active_sessions": len(self.rl_state)}

        result["used_fallback_anywhere"] = self.fail_safe.fallback_active
        self.bus.publish("dashboard.decision_log", result)
        return result

    def _remediate_now(self, node_id: str, confidence: float, criticality, attack_type: str):
        """
        Runs the remediation policy for a high-confidence auto_attack
        event. Policy may still choose ESCALATE internally (e.g. a
        HIGH-criticality asset) even though the CLASSIFICATION was
        auto_attack — action-level and classification-level confidence
        gates are independent, per the remediation engine's design.
        """
        record = self.remediation_engine.handle_event(node_id, confidence, criticality, attack_type)
        return record, record.action_type

    def _queue_remediation_approval(self, node_id: str, confidence: float, criticality, attack_type: str) -> str:
        from src.remediation_engine import ActionType as _ActionType, AssetCriticality as _AssetCriticality
        proposed = self.remediation_engine.policy.decide(confidence, criticality, attack_type)
        if proposed == _ActionType.ESCALATE:
            # Policy declines full autonomy (low confidence and/or high
            # criticality) — still propose the criticality-appropriate
            # action for the analyst to approve/deny, rather than acting
            # on it ourselves.
            proposed = (
                _ActionType.KILL_SESSION if criticality == _AssetCriticality.MEDIUM
                else _ActionType.ISOLATE_NODE
            )
        return self.remediation_hitl.queue_for_approval(node_id, confidence, criticality, attack_type, proposed)

    def _classify(self, X_row_2d: np.ndarray) -> dict:
        proba = self.model.predict_proba_calibrated(X_row_2d)[0]
        anomaly_flag = self.anomaly_model.flag(X_row_2d)[0]
        return {
            "confidence": float(proba),
            "prediction": int(proba >= 0.5),
            "anomaly_flagged": bool(anomaly_flag),
            "source": "ml_pipeline",
        }

    def _explain(self, X_row_2d: np.ndarray) -> list:
        return self.explainer.explain(X_row_2d, top_k=5)[0]

    def _rl_decide(self, tracker) -> int:
        state = tracker.vector(self.current_zone)
        if hasattr(self.rl_agent, "act_greedy"):
            return int(self.rl_agent.act_greedy(state))
        return int(self.rl_agent.act(state))

    def _track_drift(self, X_row: np.ndarray):
        self.flows_seen += 1
        self.flows_since_move += 1
        if self.drift_detector is None:
            return
        self.drift_window.append(np.asarray(X_row, dtype="float32"))
        if self.flows_seen % self.drift_check_interval != 0 or len(self.drift_window) < self.drift_check_interval:
            return
        drift_out, drift_fb = self.fail_safe.run_stage("drift_check", self.drift_detector.check, np.vstack(self.drift_window))
        if drift_fb:
            return
        self.last_drift = {k: v for k, v in drift_out.items() if k != "per_feature_psi"}
        self.bus.publish("drift.checked", self.last_drift)
        if drift_out["verdict"] == "CRITICAL_DRIFT_RETRAIN_RECOMMENDED":
            self.bus.publish("drift.detected", {"verdict": drift_out["verdict"], "max_psi": drift_out["max_psi"]})

    def swap_model(self, model):
        self.model = model
        try:
            self.explainer = type(self.explainer)(model, self.feature_names)
        except Exception:
            self.bus.publish("alerts.explainer_not_rebuilt", {"model": type(model).__name__})

    def attach_gate(self, gate):
        self.bus.subscribe("drift.detected", lambda message: gate.notify_drift(message["verdict"]))
        gate.on_promote = self.swap_model

    def _redirect(self, source_id: str, verified=None) -> dict:
        return self.redirector.redirect(source_id, self.current_zone, verified=verified)

    def approve_redirect(self, source_id: str) -> dict:
        if self.redirector is None:
            return {"success": False, "reason": "no redirector configured"}
        return self.redirector.redirect(source_id, self.current_zone, verified=True)

    def _plan_move(self, target_zone: int) -> dict:
        if target_zone == self.current_zone:
            return {"success": True, "reason": None, "path": [self.current_zone], "cost": 0.0, "stayed": True}
        if self.flows_since_move < self.min_flows_between_moves:
            return {"success": True, "reason": "move_cooldown", "path": [self.current_zone], "cost": 0.0, "stayed": True}
        if self.rl_state.resource_budget < self.min_budget_to_move:
            return {"success": True, "reason": "budget_reserve", "path": [self.current_zone], "cost": 0.0, "stayed": True}
        return self.csp_planner.plan_move(
            self.current_zone, target_zone, self.honeypot_requirements, min_stealth=self.min_stealth,
        )

    def _topology(self):
        return getattr(self.csp_planner, "topology", None)

    def _allocate_initial_zone(self):
        topology = self._topology()
        if topology is None:
            return
        csp = getattr(self.csp_planner, "csp", None)
        if csp is not None and csp.is_valid(self.current_zone, self.honeypot_requirements):
            topology.allocate(self.current_zone, self.honeypot_requirements)
            self.zone_allocated = True

    def _reallocate(self, old_zone: int, new_zone: int):
        topology = self._topology()
        if topology is None:
            return
        if self.zone_allocated:
            topology.deallocate(old_zone, self.honeypot_requirements)
        topology.allocate(new_zone, self.honeypot_requirements)
        self.zone_allocated = True

    def check_drift(self, current_X: np.ndarray) -> dict:
        if self.drift_detector is None:
            return {"verdict": "NO_DRIFT_DETECTOR_CONFIGURED"}
        return self.drift_detector.check(current_X)
