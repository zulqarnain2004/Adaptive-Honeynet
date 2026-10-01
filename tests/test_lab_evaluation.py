import numpy as np
import pandas as pd
import pytest

from lab.ledger import LedgerEntry
from src.behavior_features import BEHAVIOR_FEATURE_NAMES, add_behavior_features, behavior_fill_values
from src.csp_astar_planner import CSPAStarPlanner, NetworkTopology
from src.enforcement import NftablesEnforcer, RedirectController
from src.flow_extractor import COMMON_COLUMNS, extract_flows, flows_to_model_matrix
from src.lab_evaluation import (
    FlowDecision, evaluate_lab_run, format_report, label_decisions, replay_flows, save_report,
)
from src.pipeline_orchestrator import IntegratedPipeline
from src.rl_session_env import follow_heat_policy
from tests.pcap_builder import ethernet_frame, ipv4_packet, tcp_flow_packets, tcp_segment, write_pcap
from tests.test_pipeline_rl_state import _StubExplainer

ATTACKER, CLIENT, SERVER = "10.30.0.5", "10.30.0.6", "10.10.0.5"


def _d(ts, src, decision, redirected=False, dst=SERVER, conf=0.9):
    return FlowDecision(ts, src, dst, 80, decision, conf, redirected)


def _entry(start, end, src, label, name="x"):
    return LedgerEntry(start, end, src, SERVER, 0, name, label, "t")


def test_labeling_uses_src_dst_and_time_window_with_attack_precedence():
    ledger = [_entry(10, 20, ATTACKER, 1), _entry(10, 20, CLIENT, 0), _entry(15, 25, ATTACKER, 0)]
    decisions = [_d(12, ATTACKER, "auto_attack"), _d(12, CLIENT, "auto_benign"), _d(50, ATTACKER, "auto_benign"),
                 _d(12, "9.9.9.9", "auto_benign"), _d(21, CLIENT, "auto_benign", dst="10.10.0.99")]
    assert label_decisions(decisions, ledger, slack=1.0) == [1, 0, None, None, None]
    assert label_decisions([_d(21.5, CLIENT, "x")], ledger, slack=2.0) == [0]


def test_flow_and_event_level_metrics():
    ledger = [_entry(0, 10, ATTACKER, 1, "scan"), _entry(100, 110, ATTACKER, 1, "brute"), _entry(0, 200, CLIENT, 0, "web")]
    decisions = [
        _d(1, ATTACKER, "escalate_hitl"), _d(3, ATTACKER, "auto_attack", redirected=True), _d(5, ATTACKER, "auto_benign"),
        _d(101, ATTACKER, "auto_benign"),
        _d(20, CLIENT, "auto_benign"), _d(30, CLIENT, "auto_benign"), _d(40, CLIENT, "auto_attack", redirected=True),
        _d(500, "8.8.8.8", "auto_attack"),
    ]
    report = evaluate_lab_run(decisions, ledger, slack=0.5)
    auto = report["flow_level"]["autonomous"]
    assert (auto["tp"], auto["fp"], auto["fn"], auto["tn"]) == (1, 1, 3, 2)
    flagged = report["flow_level"]["flagged"]
    assert (flagged["tp"], flagged["fp"], flagged["fn"], flagged["tn"]) == (2, 1, 2, 2)
    assert report["unlabeled_flows"] == 1
    ev = report["event_level"]
    assert ev["attack_events"] == 2 and ev["attack_detection_rate"] == 0.5 and ev["attack_redirect_rate"] == 0.5
    assert ev["median_time_to_detect"] == 1.0 and ev["median_time_to_redirect"] == 3.0
    assert ev["benign_false_flag_rate"] == 1.0 and ev["benign_false_redirect_rate"] == 1.0


def test_ledger_entries_without_matching_flows_are_reported_not_counted_as_misses():
    report = evaluate_lab_run([_d(1, ATTACKER, "auto_attack")], [_entry(0, 5, ATTACKER, 1), _entry(0, 5, "10.30.0.99", 1)])
    assert report["event_level"]["attack_events"] == 1
    assert report["event_level"]["ledger_entries_without_flows"] == 1


def test_empty_inputs_do_not_crash_and_report_formats(tmp_path):
    report = evaluate_lab_run([], [])
    assert report["flows"] == 0 and report["event_level"]["attack_detection_rate"] == 0.0
    assert "flows evaluated" in format_report(report)
    save_report(evaluate_lab_run([_d(1, ATTACKER, "auto_attack")], [_entry(0, 5, ATTACKER, 1)]), tmp_path / "r.json")
    assert (tmp_path / "r.json").exists()


class _RuleModel:
    def __init__(self, names):
        self.i_bwd_bytes = names.index("total_bwd_bytes")
        self.i_fwd = names.index("total_fwd_packets")

    def predict_proba_calibrated(self, X):
        small_reply = X[:, self.i_bwd_bytes] < 100
        return np.where(small_reply & (X[:, self.i_fwd] >= 3), 0.97, 0.02).astype("float32")


class _NoAnomaly:
    def flag(self, X):
        return np.zeros(len(X), dtype="int8")


class _Agent:
    action_dim = 3

    def act_greedy(self, state):
        return 0


def _build_lab_capture(tmp_path):
    from tests.pcap_builder import tcp_handshake_flow

    packets = []
    for i in range(12):
        packets += tcp_handshake_flow(CLIENT, SERVER, 41000 + i, 80, 100.0 + i * 3.0, [200, 300], [1500, 900], close=True)
    for i in range(40):
        packets += tcp_handshake_flow(ATTACKER, SERVER, 50000 + i, 22, 200.0 + i * 0.01, [30, 30], [20], close=True)
    packets.sort(key=lambda p: p[0])
    write_pcap(tmp_path / "lab.pcap", packets)
    return tmp_path / "lab.pcap"


def test_end_to_end_capture_to_detection_to_redirect_to_evaluation(tmp_path):
    pcap = _build_lab_capture(tmp_path)
    flows = extract_flows(pcap)
    assert len(flows) == 52 and flows["handshake_completed"].all()

    fills = behavior_fill_values(flows[COMMON_COLUMNS])
    names = [c for c in COMMON_COLUMNS if c != "protocol"] + BEHAVIOR_FEATURE_NAMES
    X = flows_to_model_matrix(flows, names, fill_values=fills)

    enforcer = NftablesEnforcer(dry_run=True, real_networks=["10.10.0.0/24"], mgmt_networks=["10.99.0.0/24"])
    controller = RedirectController(enforcer, {0: "10.20.0.10", 1: "10.20.0.11", 2: "10.20.0.12"})
    pipeline = IntegratedPipeline(
        ensemble_model=_RuleModel(names), anomaly_model=_NoAnomaly(), explainer=_StubExplainer(),
        csp_planner=CSPAStarPlanner(NetworkTopology(n_zones=3, seed=3)), rl_agent=_Agent(),
        hitl_policy={"t_low": 0.3, "t_high": 0.9}, feature_names=names, redirector=controller,
    )
    decisions = replay_flows(pipeline, flows, X, zone_of=lambda ip: 0)

    ledger = [
        LedgerEntry(200.0, 200.5, ATTACKER, SERVER, 0, "syn_scan", 1, "nmap"),
        LedgerEntry(100.0, 140.0, CLIENT, SERVER, 80, "benign_http", 0, "benign_traffic"),
    ]
    report = evaluate_lab_run(decisions, ledger, slack=1.0)

    assert report["unlabeled_flows"] == 0
    assert report["flow_level"]["autonomous"]["recall"] == 1.0
    assert report["flow_level"]["autonomous"]["fpr"] == 0.0
    ev = report["event_level"]
    assert ev["attack_detection_rate"] == 1.0 and ev["attack_redirect_rate"] == 1.0
    assert ev["benign_false_flag_rate"] == 0.0 and ev["benign_false_redirect_rate"] == 0.0
    assert ev["median_time_to_detect"] == pytest.approx(0.0, abs=1e-6)
    assert enforcer.is_redirected(ATTACKER) and not enforcer.is_redirected(CLIENT)
    assert "10.20.0.10" in enforcer.redirects[ATTACKER]["honeypot"]
