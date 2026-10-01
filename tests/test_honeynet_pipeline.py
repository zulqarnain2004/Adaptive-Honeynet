import numpy as np
import pytest

from src.behavior_tracker import BehaviorConfig, SourceBehaviorTracker
from src.decoy_intel import DecoyIntel
from src.decoys import DecoyEvent
from src.enforcement import NftExecutor, NftablesEnforcer, RedirectController
from src.honeynet_pipeline import FlowInfo, HoneynetPipeline
from src.remediation_engine import ActionType, AssetCriticality, RemediationEngine
from src.threat_intel import Indicator, IndicatorStore, ThreatIntelEnricher
from src.zone_defense import ZoneDefense, ZoneDefenseConfig
from src.zones import ZoneMap

ZM = ZoneMap.from_config({"zones": [
    {"id": 0, "name": "web", "networks": ["10.10.0.0/28"], "decoy": "10.20.0.10", "criticality": "low"},
    {"id": 1, "name": "db", "networks": ["10.10.0.16/28"], "decoy": "10.20.0.11", "criticality": "high"},
    {"id": 2, "name": "users", "networks": ["10.10.0.32/27"], "decoy": "10.20.0.12", "criticality": "medium"},
]})
ATT1, ATT2, ATT3 = "93.184.216.34", "45.33.32.156", "185.220.101.7"
WEB, DB, USER = "10.10.0.5", "10.10.0.20", "10.10.0.40"
T0 = 1_000_000.0


class _Model:
    def __init__(self, confidence=0.02):
        self.confidence = confidence

    def predict_proba_calibrated(self, X):
        return np.full(len(X), self.confidence, dtype="float32")


class _Anomaly:
    def flag(self, X):
        return np.zeros(len(X), dtype="int8")


class _Explainer:
    def explain(self, X, top_k=5):
        return [[] for _ in range(len(X))]


def _build(confidence=0.02, **kw):
    enforcer = NftablesEnforcer(dry_run=True, real_networks=[str(n) for n in ZM.real_networks()], mgmt_networks=["10.99.0.0/24"])
    redirector = RedirectController(enforcer, zone_map=ZM)
    executor = NftExecutor(enforcer, node_ips={})
    engine = RemediationEngine(executor=executor, network_state=executor.state)
    model = _Model(confidence)
    pipeline = HoneynetPipeline(
        ensemble_model=model, anomaly_model=_Anomaly(), explainer=_Explainer(), hitl_policy={"t_low": 0.3, "t_high": 0.9},
        feature_names=["f0"], zone_map=ZM, redirector=redirector, remediation_engine=engine, **kw,
    )
    return model, pipeline, enforcer, executor


def _flow(src, dst, verified=True, ts=T0, dst_port=22, fwd=5, bwd=4):
    return FlowInfo(src, dst, dst_port, "tcp", verified, fwd, bwd, ts)


def _run(pipeline, flow, **kw):
    return pipeline.process_flow(np.zeros(1, dtype="float32"), flow=flow, **kw)


def test_each_zone_redirects_to_its_own_decoy_and_attackers_in_one_zone_share_it():
    model, pipeline, enforcer, _ = _build(0.95)
    _run(pipeline, _flow(ATT1, WEB))
    _run(pipeline, _flow(ATT2, DB))
    _run(pipeline, _flow(ATT3, WEB))
    assert enforcer.redirects[ATT1]["honeypot"] == "10.20.0.10" and enforcer.redirects[ATT3]["honeypot"] == "10.20.0.10"
    assert enforcer.redirects[ATT2]["honeypot"] == "10.20.0.11"
    assert set(enforcer.honeypots) == {"10.20.0.10", "10.20.0.11", "10.20.0.12"}


def test_two_simultaneous_attacks_in_different_zones_both_get_redirected():
    model, pipeline, enforcer, _ = _build(0.95)
    r1 = _run(pipeline, _flow(ATT1, WEB))
    r2 = _run(pipeline, _flow(ATT1, USER))
    assert r1["stages"]["redirect"]["zone"] == 0 and r2["stages"]["redirect"]["zone"] == 2
    assert r1["stages"]["zone"] == {"id": 0, "name": "web"}


def test_unverified_source_is_detected_but_never_redirected_or_remediated():
    model, pipeline, enforcer, executor = _build(0.97)
    result = _run(pipeline, _flow(ATT1, WEB, verified=False))
    assert result["stages"]["hitl_routing"] == "auto_attack"
    assert result["stages"]["redirect"] == {"success": False, "reason": "source_not_verified", "source": ATT1}
    assert result["stages"]["remediation"]["action"] == "deferred_unverified_source"
    assert not enforcer.redirects and not enforcer.blocked and not enforcer.isolated
    assert executor.state.blocked_ips == set() and executor.state.isolated_nodes == set()


def test_verification_can_be_disabled_explicitly():
    model, pipeline, enforcer, _ = _build(0.97, require_verified_source=False)
    result = _run(pipeline, _flow(ATT1, WEB, verified=False))
    assert result["stages"]["redirect"]["success"] is True


def test_block_action_targets_the_attacker_source_not_the_victim():
    model, pipeline, enforcer, executor = _build(0.97)
    result = _run(pipeline, _flow(ATT1, WEB), attack_type="bruteforce")
    assert result["stages"]["remediation"]["action"] == ActionType.BLOCK_IP.value
    assert result["stages"]["remediation"]["target"] == ATT1 and result["stages"]["remediation"]["executed"] is True
    assert enforcer.is_blocked(ATT1) and not enforcer.is_blocked(WEB)


def test_high_criticality_zone_never_gets_autonomous_action():
    model, pipeline, enforcer, executor = _build(0.99)
    result = _run(pipeline, _flow(ATT1, DB), attack_type="bruteforce")
    rem = result["stages"]["remediation"]
    assert rem["action"] == "pending_hitl_approval" and rem["target"] in (ATT1, DB)
    assert not enforcer.blocked and not enforcer.isolated
    assert result["stages"]["redirect"]["success"] is True


def test_medium_zone_kill_session_uses_source_and_destination():
    model, pipeline, enforcer, executor = _build(0.97)
    result = _run(pipeline, _flow(ATT1, USER))
    assert result["stages"]["remediation"]["target"] == f"{ATT1}>{USER}" and result["stages"]["remediation"]["executed"]
    assert any(h["op"] == "kill_session" for h in enforcer.history)


def test_uncertain_flows_are_queued_not_acted_on():
    model, pipeline, enforcer, _ = _build(0.5)
    result = _run(pipeline, _flow(ATT1, WEB))
    assert result["stages"]["hitl_routing"] == "escalate_hitl"
    assert result["stages"]["redirect"] == {"action": "pending_hitl_approval", "source": ATT1}
    assert result["stages"]["remediation"]["action"] == "pending_hitl_approval" and not enforcer.redirects
    approval = pipeline.approve_redirect(ATT1, 0)
    assert approval["success"] and enforcer.redirects[ATT1]["honeypot"] == "10.20.0.10"


def test_benign_flows_do_nothing():
    model, pipeline, enforcer, _ = _build(0.02)
    result = _run(pipeline, _flow("198.51.100.20", WEB))
    assert result["stages"]["hitl_routing"] == "auto_benign"
    assert result["stages"]["redirect"] is None and result["stages"]["remediation"] is None and not enforcer.redirects


def test_unknown_destination_zone_reports_reason_instead_of_guessing():
    model, pipeline, enforcer, _ = _build(0.97)
    result = _run(pipeline, _flow(ATT1, "10.10.9.9"))
    assert result["stages"]["zone"] is None
    assert result["stages"]["redirect"]["reason"] == "target zone unknown" and not enforcer.redirects


def test_decoy_hostile_source_is_redirected_even_when_the_model_says_benign():
    intel = DecoyIntel(clock=lambda: T0)
    model, pipeline, enforcer, executor = _build(0.02, decoy_intel=intel)
    pipeline.on_decoy_event(DecoyEvent(T0, 0, "decoy-zone0", "ubuntu_lamp", "ssh", 22, ATT1, 40000, "s", "credential_attempt",
                                       {"username": "root", "password": "x"}))
    result = _run(pipeline, _flow(ATT1, DB, verified=False, ts=T0 + 5))
    assert result["stages"]["model_decision"] == "auto_benign" and result["stages"]["hitl_routing"] == "auto_attack"
    assert "decoy_hostile" in result["stages"]["context_reasons"]
    assert result["stages"]["source_verification"]["verified"] is True
    assert result["stages"]["redirect"]["zone"] == 1 and enforcer.redirects[ATT1]["honeypot"] == "10.20.0.11"


def test_decoy_touch_without_credentials_only_escalates_benign_flows():
    intel = DecoyIntel(clock=lambda: T0)
    model, pipeline, enforcer, _ = _build(0.02, decoy_intel=intel)
    pipeline.on_decoy_event(DecoyEvent(T0, 0, "d", "ubuntu_lamp", "ssh", 22, ATT2, 1, "s", "connect", {}))
    result = _run(pipeline, _flow(ATT2, WEB, ts=T0 + 1))
    assert result["stages"]["hitl_routing"] == "escalate_hitl" and result["stages"]["context_reasons"] == ["decoy_touched"]
    assert not enforcer.redirects


def test_decoy_evidence_boosts_remediation_confidence_for_block_decisions():
    intel = DecoyIntel(clock=lambda: T0)
    model, pipeline, enforcer, executor = _build(0.02, decoy_intel=intel)
    pipeline.on_decoy_event(DecoyEvent(T0, 0, "d", "ubuntu_lamp", "ssh", 22, ATT1, 1, "s", "credential_attempt", {}))
    result = _run(pipeline, _flow(ATT1, WEB, ts=T0 + 1), attack_type="bruteforce")
    assert result["stages"]["remediation"]["action"] == "block_ip" and enforcer.is_blocked(ATT1)


def test_slow_scan_is_escalated_even_though_every_flow_looks_benign():
    tracker = SourceBehaviorTracker(BehaviorConfig(recompute_seconds=0.0), clock=lambda: T0)
    model, pipeline, enforcer, _ = _build(0.02, behavior_tracker=tracker)
    last = None
    for i in range(45):
        last = _run(pipeline, _flow(ATT1, WEB, ts=T0 + i * 1500.0, dst_port=2000 + i), )
    assert last["stages"]["hitl_routing"] == "escalate_hitl" and "slow_scan" in last["stages"]["context_reasons"]
    assert last["stages"]["behavior"]["slow"] is True and "port_sweep" in last["stages"]["behavior"]["rules"]
    first = _run(pipeline, _flow("198.51.100.99", WEB, ts=T0))
    assert first["stages"]["hitl_routing"] == "auto_benign"
    assert not enforcer.redirects


def test_threat_intel_match_escalates_benign_flows_without_acting():
    store = IndicatorStore(clock=lambda: T0)
    store.add(Indicator(ATT3, "feed", confidence=90, expires=T0 + 1e6))
    model, pipeline, enforcer, _ = _build(0.02, threat_intel=ThreatIntelEnricher(store))
    result = _run(pipeline, _flow(ATT3, WEB))
    assert result["stages"]["hitl_routing"] == "escalate_hitl" and result["stages"]["context_reasons"] == ["threat_intel_match"]
    assert not enforcer.redirects and not enforcer.blocked


def test_distributed_attack_switches_to_zone_rate_limit_and_stops_per_ip_rules():
    defense_cfg = ZoneDefenseConfig(distinct_source_threshold=6, flagged_flow_threshold=10 ** 6, window_seconds=60)
    enforcer_holder = {}
    model, pipeline, enforcer, executor = _build(0.97)
    defense = ZoneDefense(ZM, enforcer, defense_cfg, bus=pipeline.bus, clock=lambda: T0)
    pipeline.zone_defense = defense
    results = []
    for i in range(12):
        results.append(_run(pipeline, _flow(f"93.184.216.{i + 1}", WEB, ts=T0 + i)))
    assert defense.is_distributed(0)
    assert enforcer.is_limited("10.10.0.0/28") and not enforcer.is_limited("10.10.0.16/28")
    limited = [r for r in results if r["stages"]["redirect"].get("reason") == "zone_under_distributed_attack_rate_limited"]
    assert limited and len(enforcer.redirects) < 12
    assert len(enforcer.redirects) <= 6
    assert pipeline.bus.history("zone.distributed_attack")
    other_zone = _run(pipeline, _flow("93.184.216.200", DB, ts=T0 + 20))
    assert other_zone["stages"]["redirect"]["success"] is True


def test_spoofed_flood_counts_toward_zone_defense_but_never_creates_rules_or_blocks():
    defense_cfg = ZoneDefenseConfig(distinct_source_threshold=8, flagged_flow_threshold=10 ** 6)
    model, pipeline, enforcer, executor = _build(0.97)
    pipeline.zone_defense = ZoneDefense(ZM, enforcer, defense_cfg, clock=lambda: T0)
    for i in range(30):
        _run(pipeline, _flow(f"93.184.217.{i + 1}", WEB, verified=False, ts=T0 + i * 0.1), attack_type="flood")
    assert enforcer.is_limited("10.10.0.0/28")
    assert not enforcer.redirects and not enforcer.blocked and not enforcer.isolated
    assert executor.state.blocked_ips == set()


def test_victim_of_spoofing_cannot_be_blocked_by_a_forged_flow():
    model, pipeline, enforcer, executor = _build(0.99)
    victim = "93.184.216.99"
    result = _run(pipeline, _flow(victim, WEB, verified=False), attack_type="bruteforce")
    assert not enforcer.is_blocked(victim) and result["stages"]["remediation"]["action"] == "deferred_unverified_source"


def test_explicit_source_verified_overrides_flow_information():
    model, pipeline, enforcer, _ = _build(0.97)
    result = _run(pipeline, _flow(ATT1, WEB, verified=False), source_verified=True)
    assert result["stages"]["redirect"]["success"] is True
    result = _run(pipeline, _flow(ATT2, WEB, verified=True), source_verified=False)
    assert result["stages"]["redirect"]["reason"] == "source_not_verified"


def test_udp_flows_are_never_considered_verified():
    model, pipeline, enforcer, _ = _build(0.97)
    flow = FlowInfo(ATT1, WEB, 53, "udp", True, 3, 3, T0)
    assert _run(pipeline, flow)["stages"]["source_verification"]["verified"] is False


def test_component_failures_do_not_break_the_pipeline():
    class Broken:
        def lookup(self, *a, **k):
            raise RuntimeError("store corrupt")

        def ingest(self, *a, **k):
            raise RuntimeError("store corrupt")

    model, pipeline, enforcer, _ = _build(0.97, decoy_intel=Broken())
    result = _run(pipeline, _flow(ATT1, WEB))
    assert result["stages"]["hitl_routing"] == "auto_attack" and result["stages"]["decoy_intel"] is None
    assert result["stages"]["redirect"]["success"] is True and result["used_fallback_anywhere"] is True


def test_flow_info_from_extractor_row_and_pipeline_without_optional_components():
    import pandas as pd

    row = pd.Series({"src_ip": ATT1, "dst_ip": WEB, "dst_port": 22, "protocol": "tcp", "handshake_completed": True,
                     "total_fwd_packets": 5, "total_bwd_packets": 3, "start_ts": T0})
    info = FlowInfo.from_row(row)
    assert info == FlowInfo(ATT1, WEB, 22, "tcp", True, 5, 3, T0)
    model, pipeline, enforcer, _ = _build(0.97)
    assert _run(pipeline, info)["stages"]["redirect"]["success"] is True
    assert pipeline.adapt_personas() == []


def test_decoy_events_reach_the_persona_bandit_through_the_pipeline():
    from src.decoys import PERSONAS
    from src.persona_bandit import PersonaBandit

    bandit = PersonaBandit([0, 1, 2], {"ubuntu_lamp": PERSONAS["ubuntu_lamp"], "debian_nginx": PERSONAS["debian_nginx"]},
                           clock=lambda: 0.0)
    model, pipeline, enforcer, _ = _build(0.02, persona_bandit=bandit)
    pipeline.on_decoy_event(DecoyEvent(T0, 0, "d", bandit.current[0], "http", 80, ATT1, 1, "s", "session_end",
                                       {"duration": 30.0, "requests": 4, "credential_attempts": 1}))
    assert bandit.arms[0][bandit.current[0]].sessions == 1
    assert pipeline.bus.history("decoy.event")
