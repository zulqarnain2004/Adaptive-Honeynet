import time
from dataclasses import dataclass

import numpy as np

from src.pipeline_orchestrator import IntegratedPipeline
from src.remediation_engine import ActionType, AssetCriticality

CRITICALITY = {"low": AssetCriticality.LOW, "medium": AssetCriticality.MEDIUM, "high": AssetCriticality.HIGH}
ATTACK_DECISIONS = ("auto_attack", "escalate_hitl")


@dataclass
class FlowInfo:
    src_ip: str
    dst_ip: str
    dst_port: int = 0
    proto: str = "tcp"
    handshake_completed: bool = False
    fwd_packets: int = 0
    bwd_packets: int = 0
    ts: float = None

    @classmethod
    def from_row(cls, row) -> "FlowInfo":
        return cls(
            src_ip=str(row["src_ip"]), dst_ip=str(row["dst_ip"]), dst_port=int(row.get("dst_port", 0) or 0),
            proto=str(row.get("protocol", "tcp")),
            handshake_completed=bool(row.get("handshake_completed", False)),
            fwd_packets=int(row.get("total_fwd_packets", 0) or 0), bwd_packets=int(row.get("total_bwd_packets", 0) or 0),
            ts=float(row["start_ts"]) if "start_ts" in row else None,
        )


class HoneynetPipeline(IntegratedPipeline):
    def __init__(self, ensemble_model, anomaly_model, explainer, hitl_policy: dict, feature_names: list, zone_map,
                 redirector=None, decoy_intel=None, behavior_tracker=None, zone_defense=None, threat_intel=None,
                 persona_bandit=None, decoy_manager=None, require_verified_source: bool = True, **kwargs):
        super().__init__(
            ensemble_model=ensemble_model, anomaly_model=anomaly_model, explainer=explainer, csp_planner=None,
            rl_agent=None, hitl_policy=hitl_policy, feature_names=feature_names, redirector=redirector,
            threat_intel=threat_intel, **kwargs,
        )
        self.zone_map = zone_map
        self.decoy_intel = decoy_intel
        self.behavior_tracker = behavior_tracker
        self.zone_defense = zone_defense
        self.persona_bandit = persona_bandit
        self.decoy_manager = decoy_manager
        self.require_verified_source = require_verified_source

    def on_decoy_event(self, event):
        if self.decoy_intel is not None:
            self.decoy_intel.ingest(event)
        if self.persona_bandit is not None:
            self.persona_bandit.observe(event)
        self.bus.publish("decoy.event", {"service": event.service, "event": event.event, "src": event.src_ip, "zone": event.zone})

    def adapt_personas(self, now: float = None) -> list:
        if self.persona_bandit is None or self.decoy_manager is None:
            return []
        changes = self.persona_bandit.apply(self.decoy_manager, now)
        for change in changes:
            self.bus.publish("decoy.persona_changed", change)
        return changes

    def _safe(self, name: str, fn, *args):
        out, fallback = self.fail_safe.run_stage(name, fn, *args)
        return None if fallback else out

    def process_flow(self, X_row: np.ndarray, raw_feature_dict: dict = None, node_id: str = None,
                     attack_type: str = "unknown", asset_criticality=None, source_id: str = None,
                     flow: FlowInfo = None, now: float = None, source_verified: bool = None) -> dict:
        result = {"stages": {}}
        X_row_2d = np.asarray(X_row).reshape(1, -1)
        if flow is not None:
            source_id = source_id or flow.src_ip
            node_id = node_id or flow.dst_ip
            now = now if now is not None else flow.ts
        now = time.time() if now is None else float(now)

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

        target_zone = self.zone_map.zone_of(flow.dst_ip if flow is not None else node_id)
        zone = self.zone_map.zones.get(target_zone) if target_zone is not None else None
        result["stages"]["zone"] = None if zone is None else {"id": zone.zone_id, "name": zone.name}

        t_low, t_high = self.hitl_policy["t_low"], self.hitl_policy["t_high"]
        model_decision = "auto_benign" if confidence < t_low else ("auto_attack" if confidence >= t_high else "escalate_hitl")
        decision = model_decision
        reasons = []

        ti = self._safe("threat_intel", self.threat_intel.enrich, source_id) if self.threat_intel is not None else None
        result["stages"]["threat_intel"] = ti
        if ti and ti.get("matched") and decision == "auto_benign":
            decision = "escalate_hitl"
            reasons.append("threat_intel_match")

        decoy_info = self._safe("decoy_intel", self.decoy_intel.lookup, source_id, now) if self.decoy_intel is not None else None
        result["stages"]["decoy_intel"] = decoy_info
        decoy_verified = False
        if decoy_info is not None:
            decoy_verified = True
            if decoy_info["level"] >= 2 and decision != "auto_attack":
                decision = "auto_attack"
                reasons.append("decoy_hostile")
            elif decision == "auto_benign":
                decision = "escalate_hitl"
                reasons.append("decoy_touched")

        behavior = None
        if self.behavior_tracker is not None and flow is not None:
            one_way = flow.fwd_packets > 0 and flow.bwd_packets == 0
            self._safe("behavior_update", self.behavior_tracker.update, source_id, now, flow.dst_ip, flow.dst_port, one_way)
            behavior = self._safe("behavior_assess", self.behavior_tracker.assess, source_id, now)
            if behavior and behavior["suspicious"] and decision == "auto_benign":
                decision = "escalate_hitl"
                reasons.append("slow_scan" if behavior["slow"] else "scan_behavior")
        result["stages"]["behavior"] = None if behavior is None else {
            "suspicious": behavior["suspicious"], "severity": behavior["severity"], "slow": behavior["slow"],
            "rules": [r["rule"] for r in behavior["rules"]],
        }

        verified = bool(source_verified) if source_verified is not None else bool(flow is not None and flow.proto == "tcp" and flow.handshake_completed)
        verified = verified or decoy_verified
        result["stages"]["source_verification"] = {"verified": verified, "required": self.require_verified_source}
        result["stages"]["model_decision"] = model_decision
        result["stages"]["context_reasons"] = reasons
        result["stages"]["hitl_routing"] = decision

        zone_state = None
        if self.zone_defense is not None and decision in ATTACK_DECISIONS and target_zone is not None:
            zone_state = self._safe("zone_defense", self.zone_defense.record, target_zone, source_id or "unknown", now)
        result["stages"]["zone_defense"] = zone_state
        under_distributed = self.zone_defense is not None and target_zone is not None and self.zone_defense.is_distributed(target_zone)

        can_act = verified or not self.require_verified_source
        result["stages"]["redirect"] = self._redirect_stage(decision, source_id, target_zone, verified, can_act, under_distributed)

        criticality = asset_criticality or (CRITICALITY[zone.criticality] if zone is not None else self.default_asset_criticality)
        remediation_confidence = max(confidence, 0.95) if "decoy_hostile" in reasons else confidence
        result["stages"]["remediation"] = self._remediation_stage(
            decision, remediation_confidence, criticality, attack_type, source_id, node_id, can_act, under_distributed,
        )
        result["used_fallback_anywhere"] = self.fail_safe.fallback_active
        self.bus.publish("dashboard.decision_log", result)
        return result

    def _redirect_stage(self, decision, source_id, target_zone, verified, can_act, under_distributed):
        if self.redirector is None:
            return None
        if decision == "escalate_hitl" and source_id is not None:
            return {"action": "pending_hitl_approval", "source": source_id}
        if decision != "auto_attack" or source_id is None:
            return None
        if not can_act:
            return {"success": False, "reason": "source_not_verified", "source": source_id}
        if under_distributed:
            return {"success": False, "reason": "zone_under_distributed_attack_rate_limited", "source": source_id}
        out = self._safe("redirect", self.redirector.redirect, source_id, target_zone, True)
        if out is None:
            return "fallback_no_redirect"
        if out.get("success"):
            self.bus.publish("redirect.applied", {"source": source_id, "zone": target_zone, "honeypot": out["honeypot"]})
        return out

    def _action_target(self, action: ActionType, source_id, node_id):
        if action == ActionType.BLOCK_IP:
            return source_id
        if action == ActionType.KILL_SESSION:
            return f"{source_id}>{node_id}" if source_id and node_id else None
        return node_id

    def _remediation_stage(self, decision, confidence, criticality, attack_type, source_id, node_id, can_act, under_distributed):
        if decision not in ATTACK_DECISIONS:
            return None
        proposed = self.remediation_engine.policy.decide(confidence, criticality, attack_type)
        if proposed == ActionType.ESCALATE:
            proposed = ActionType.KILL_SESSION if criticality == AssetCriticality.MEDIUM else ActionType.ISOLATE_NODE
            if attack_type.lower() in ("ddos", "flood", "bruteforce") and criticality == AssetCriticality.LOW:
                proposed = ActionType.BLOCK_IP
        target = self._action_target(proposed, source_id, node_id)
        if target is None:
            return {"action": "deferred", "reason": "no_target"}
        if decision == "auto_attack" and self.remediation_engine.policy.decide(confidence, criticality, attack_type) != ActionType.ESCALATE:
            if not can_act:
                pending = self.remediation_hitl.queue_for_approval(target, confidence, criticality, attack_type, proposed)
                out = {"action": "deferred_unverified_source", "proposed": proposed.value, "record_id": pending}
                self.bus.publish("remediation.deferred", out)
                return out
            if under_distributed and proposed == ActionType.BLOCK_IP:
                return {"action": "skipped_zone_rate_limited", "proposed": proposed.value}
            record = self.remediation_engine.handle_event(target, confidence, criticality, attack_type)
            out = {"action": record.action_type.value, "executed": record.executed, "verified": record.verified,
                   "record_id": record.record_id, "target": target}
            self.bus.publish("remediation.executed", out)
            return out
        pending = self.remediation_hitl.queue_for_approval(target, confidence, criticality, attack_type, proposed)
        out = {"action": "pending_hitl_approval", "proposed": proposed.value, "record_id": pending, "target": target}
        self.bus.publish("remediation.pending_approval", out)
        return out

    def approve_redirect(self, source_id: str, zone_id: int) -> dict:
        if self.redirector is None:
            return {"success": False, "reason": "no redirector configured"}
        return self.redirector.redirect(source_id, zone_id, verified=True)
