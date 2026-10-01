# Functional & Non-Functional Requirements — Adaptive Deception Mesh

GIKI, FCSE | Supervisor: Dr. Rashid Jillani | Co-Supervisors: Ms. Beenish Urooj, Ms. Noor Nayyer
Team: Zulqarnain Umar (2023556), Awais Khan (2023139), Moawiz-ur-Rehman (2023278)
Document Version: 1.0

## 1. Functional Requirements

- **FR-1 — Traffic Detection**: Classify incoming network traffic as benign/malicious using a stacked ensemble classifier, trained/validated on UNSW-NB15 and CIC-IDS2018.
- **FR-2 — Unknown-Pattern Flagging**: Flag traffic not matching known attack patterns via Isolation Forest, routed for human review rather than autonomous action.
- **FR-3 — Confidence Scoring**: Produce a calibrated confidence score (isotonic regression) for every classification decision.
- **FR-4 — Adaptive Honeypot Repositioning**: Use a DQN RL agent to dynamically reposition honeypot nodes in response to attacker behavior.
- **FR-5 — Constrained Deployment Planning**: Validate/compute honeypot placement using CSP and A* search under CPU/RAM/bandwidth/stealth constraints.
- **FR-6 — Explainability**: Generate SHAP-based (TreeExplainer) explanations for each classification decision.
- **FR-7 — Human-in-the-Loop Review**: Route low-confidence/high-impact decisions to a human analyst before autonomous action.
- **FR-8 — Real-Time Visualization**: Nine-panel RBAC dashboard (topology, attack monitoring, ML analytics, RL policy, resource management, XAI insights, unified metrics, event logging, A* deployment planning).
- **FR-9 — Cross-Dataset Generalization**: Evaluate by training on one benchmark dataset and testing on the other, and vice versa.
- **FR-10 — Real-World Data Collection**: Deploy on an isolated cloud honeypot to collect real, live traffic to supplement synthetic dataset evaluation.
- **FR-11 — Adversarial Robustness Testing**: Evaluate against scripted FGSM-style evasion attempts and a scripted RL reward-manipulation attempt.
- **FR-12 — Fail-Safe Fallback**: Fall back to static rule-based defense if the ML/RL/CSP pipeline times out, crashes, or becomes unresponsive.

## 2. Non-Functional Requirements

- **NFR-1 — Detection Latency**: Classification <500ms/flow; end-to-end pipeline <2s.
- **NFR-2 — Throughput**: Sustain ≥100 concurrent connections/flows without dropped packets or excess queuing.
- **NFR-3 — HITL Responsiveness**: Escalated decisions surfaced on dashboard within 5s of detection.
- **NFR-4 — Infrastructure Specification**: VPS with ≥1 vCPU, 2GB RAM, 25–50GB SSD, isolated via network segmentation + Docker.
- **NFR-5 — Availability**: ≥95% uptime during the active data collection window.
- **NFR-6 — Detection Accuracy**: ≥90% on held-out UNSW-NB15/CIC-IDS2018 test splits.
- **NFR-7 — False-Positive Rate**: <5% against real, live benign traffic.
- **NFR-8 — Cross-Dataset Robustness**: Accuracy degradation between benchmark datasets ≤10 percentage points.
- **NFR-9 — Data Retention**: Raw logs/session captures retained only for the live collection + evaluation window, with a defined deletion point.
- **NFR-10 — Dashboard Responsiveness**: Real-time panels update within 3s of the underlying event.
- **NFR-11 — Isolation & Containment**: No network path to GIKI institutional systems, personal team infrastructure, or any system outside the honeypot boundary.
- **NFR-12 — Reproducibility**: Fixed, documented random seeds, version-controlled alongside experimental results.

## 3. Evaluation Data Sources
- UNSW-NB15 — primary benchmark for known-attack detection training/testing
- CIC-IDS2018 — secondary benchmark, used for cross-dataset generalization validation
- Custom traffic logs — collected from the isolated live honeypot deployment (opportunistic) and controlled red-team exercise (evasive/adversarial)

## Addendum: implemented after the original requirements

1. FR-11 adversarial testing: implemented in `src/adversarial_eval.py` with a move bait probe in `src/rl_probe.py`. Results on synthetic detectors are in results/experiments.
2. Multi agent placement, federated learning and a threat intelligence feed from the scope document: implemented as described in the README, section 6.
3. Redirection into an isolated decoy and firewall backed remediation: `src/enforcement.py`.
4. Gated retraining with human approval: `src/retraining_gate.py`.
5. Flow extraction from captures: `src/flow_extractor.py`.

Not implemented: automatic incident reports and a benchmark dashboard against other systems.
