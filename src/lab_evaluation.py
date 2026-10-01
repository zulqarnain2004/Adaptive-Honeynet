import json
from dataclasses import dataclass, asdict

import numpy as np

FLAGGED = ("auto_attack", "escalate_hitl")


@dataclass
class FlowDecision:
    ts: float
    src_ip: str
    dst_ip: str
    dst_port: int
    decision: str
    confidence: float
    redirected: bool
    remediation: str = None


def replay_flows(pipeline, flows, X, zone_of=None, criticality=None) -> list:
    decisions = []
    for i in range(len(flows)):
        row = flows.iloc[i]
        zone = zone_of(row["dst_ip"]) if zone_of else None
        kwargs = dict(source_id=row["src_ip"], target_zone=zone, now=float(row["start_ts"]), node_id=row["dst_ip"])
        if "handshake_completed" in flows.columns:
            kwargs["source_verified"] = bool(row["handshake_completed"])
        if criticality is not None:
            kwargs["asset_criticality"] = criticality
        result = pipeline.process_flow(np.asarray(X[i], dtype="float32"), **kwargs)
        stages = result["stages"]
        redirect = stages.get("redirect")
        remediation = stages.get("remediation")
        decisions.append(FlowDecision(
            ts=float(row["start_ts"]), src_ip=row["src_ip"], dst_ip=row["dst_ip"], dst_port=int(row["dst_port"]),
            decision=stages["hitl_routing"], confidence=float(stages["classification"]["confidence"]),
            redirected=bool(isinstance(redirect, dict) and redirect.get("success")),
            remediation=(remediation or {}).get("action") if isinstance(remediation, dict) else None,
        ))
    return decisions


def _matches(entry, decision: FlowDecision, slack: float) -> bool:
    return (
        entry.src_ip == decision.src_ip and entry.dst_ip == decision.dst_ip
        and entry.start_ts - slack <= decision.ts <= entry.end_ts + slack
    )


def label_decisions(decisions: list, ledger: list, slack: float = 2.0) -> list:
    labels = []
    for d in decisions:
        matched = [e for e in ledger if _matches(e, d, slack)]
        if not matched:
            labels.append(None)
        elif any(e.label == 1 for e in matched):
            labels.append(1)
        else:
            labels.append(0)
    return labels


def _rates(tp, fp, fn, tn) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
    }


def evaluate_lab_run(decisions: list, ledger: list, slack: float = 2.0) -> dict:
    labels = label_decisions(decisions, ledger, slack)
    counts = {"autonomous": [0, 0, 0, 0], "flagged": [0, 0, 0, 0]}
    unlabeled = 0
    for d, label in zip(decisions, labels):
        if label is None:
            unlabeled += 1
            continue
        for name, predicted in (("autonomous", d.decision == "auto_attack"), ("flagged", d.decision in FLAGGED)):
            idx = (0 if label == 1 else 1) if predicted else (2 if label == 1 else 3)
            counts[name][idx] += 1
    flow_level = {name: _rates(*vals) for name, vals in counts.items()}

    events = []
    for entry in ledger:
        matched = [d for d in decisions if _matches(entry, d, slack)]
        flagged = sorted((d for d in matched if d.decision in FLAGGED), key=lambda d: d.ts)
        redirected = sorted((d for d in matched if d.redirected), key=lambda d: d.ts)
        events.append({
            "name": entry.name, "label": entry.label, "flows": len(matched),
            "detected": bool(flagged), "redirected": bool(redirected),
            "time_to_detect": max(0.0, flagged[0].ts - entry.start_ts) if flagged else None,
            "time_to_redirect": max(0.0, redirected[0].ts - entry.start_ts) if redirected else None,
        })

    attacks = [e for e in events if e["label"] == 1 and e["flows"] > 0]
    benigns = [e for e in events if e["label"] == 0 and e["flows"] > 0]
    ttd = [e["time_to_detect"] for e in attacks if e["time_to_detect"] is not None]
    ttr = [e["time_to_redirect"] for e in attacks if e["time_to_redirect"] is not None]
    event_level = {
        "attack_events": len(attacks),
        "attack_detection_rate": float(np.mean([e["detected"] for e in attacks])) if attacks else 0.0,
        "attack_redirect_rate": float(np.mean([e["redirected"] for e in attacks])) if attacks else 0.0,
        "median_time_to_detect": float(np.median(ttd)) if ttd else None,
        "median_time_to_redirect": float(np.median(ttr)) if ttr else None,
        "benign_events": len(benigns),
        "benign_false_flag_rate": float(np.mean([e["detected"] for e in benigns])) if benigns else 0.0,
        "benign_false_redirect_rate": float(np.mean([e["redirected"] for e in benigns])) if benigns else 0.0,
        "ledger_entries_without_flows": sum(1 for e in events if e["flows"] == 0),
    }
    return {
        "flows": len(decisions), "unlabeled_flows": unlabeled, "flow_level": flow_level,
        "event_level": event_level, "events": events,
    }


def format_report(report: dict) -> str:
    fl = report["flow_level"]
    ev = report["event_level"]
    lines = [
        f"flows evaluated: {report['flows'] - report['unlabeled_flows']} (unlabeled skipped: {report['unlabeled_flows']})",
        "flow level, autonomous decisions: precision {precision:.3f} recall {recall:.3f} f1 {f1:.3f} fpr {fpr:.3f}".format(**fl["autonomous"]),
        "flow level, autonomous plus escalated: precision {precision:.3f} recall {recall:.3f} f1 {f1:.3f} fpr {fpr:.3f}".format(**fl["flagged"]),
        f"attack events: {ev['attack_events']}, detected {ev['attack_detection_rate']:.2%}, redirected {ev['attack_redirect_rate']:.2%}",
        f"median time to detect: {ev['median_time_to_detect']}, median time to redirect: {ev['median_time_to_redirect']}",
        f"benign events: {ev['benign_events']}, falsely flagged {ev['benign_false_flag_rate']:.2%}, falsely redirected {ev['benign_false_redirect_rate']:.2%}",
    ]
    return "\n".join(lines)


def save_report(report: dict, path) -> None:
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else str(o))
