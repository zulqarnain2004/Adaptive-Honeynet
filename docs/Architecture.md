# System Architecture — Adaptive Deception Mesh

GIKI, FCSE | Supervisor: Dr. Rashid Jillani | Co-Supervisors: Ms. Beenish Urooj, Ms. Noor Nayyer
Team: Zulqarnain Umar (2023556), Awais Khan (2023139), Moawiz-ur-Rehman (2023278)
Document Version: 1.0

## 1. Overview
Describes the system's subsystems, how they connect, the physical/network
deployment layout, and where trust boundaries and failure-handling sit
within the design.

## 2. Deployment Layout
Deployed across two isolated, disposable machines:

**Machine 1 — Target VPS** (always-on, 24/7, isolated): Bait Services → Zeek
→ Feature Engineering → [ML Detection (Stacked Ensemble + Isotonic Cal.) |
Anomaly Module (Isolation Forest)] → Redis Message Bus → [RL Agent (DQN) |
CSP/A* Planner | SHAP Explainer] → HITL Gateway → Fail-Safe Monitor →
React Dashboard (RBAC-protected, 9 panels).

**Machine 2 — Attacker Machine** (on-demand, red-team runs only): Kali
Linux toolset (nmap, Metasploit, hydra) + scripted adversarial ML test
suite (FGSM-style, RL reward-gaming probes). Initiated remotely by the
team, targeted only at Machine 1's public IP.

## 3. Subsystem Descriptions

| Subsystem | Role |
|---|---|
| Bait Services | Simulated vulnerable services (SSH, HTTP, DB) that attract and log attacker interaction |
| Zeek | Captures raw network traffic, produces structured connection logs |
| Feature Engineering Pipeline | Converts raw/Zeek logs into time-windowed statistical features |
| ML Detection (Stacked Ensemble) | Tree-based base learners + meta-learner; calibrated confidence |
| Anomaly Module (Isolation Forest) | Flags traffic not matching known patterns; feeds HITL, not autonomous action |
| Redis Message Bus | Decouples subsystems; carries detection events to RL, CSP, and XAI components |
| RL Agent (DQN) | Learns and executes honeypot repositioning decisions |
| CSP/A* Planner | Validates proposed honeypot placements against resource and stealth constraints |
| SHAP Explainer | Produces per-decision feature attribution for analyst review |
| HITL Gateway | Routes low-confidence/high-impact decisions to human review |
| Fail-Safe Monitor | Detects pipeline timeout/crash, switches to static rule-based defense |
| React Dashboard | Real-time, RBAC-protected visualization across nine panels |

## 4. Trust Boundaries

| Boundary | Description |
|---|---|
| TB-1 | Public internet ↔ Bait services (untrusted, fully open) |
| TB-2 | Bait services ↔ internal detection/RL/CSP pipeline (isolated via container boundary) |
| TB-3 | Internal pipeline ↔ Dashboard/analyst access (authenticated, RBAC-controlled) |
| TB-4 | Machine 1 ↔ any external management access (SSH/admin) — team only, key-based auth |
| TB-5 | Machine 1 ↔ Machine 2 — one-directional attack traffic only; no trust relationship, no shared credentials |

## 5. Data Flow Summary
1. Traffic (opportunistic or red-team-originated) arrives at bait services on Machine 1
2. Zeek captures/logs traffic; feature pipeline extracts statistical features
3. Features classified in parallel by the stacked ensemble and the anomaly module
4. Detection events published to the Redis bus
5. RL agent proposes a repositioning action; CSP/A* planner validates it against constraints
6. SHAP generates an explanation for the decision
7. HITL gateway evaluates confidence — autonomous action proceeds, or escalates to a human analyst
8. All events, explanations, and actions are visualized on the dashboard in real time
9. If any stage times out or fails, the Fail-Safe Monitor reverts to static rule-based defense

## 6. Isolation Principles
- Machine 1 has no network path to GIKI institutional infrastructure or any team member's personal systems
- Machine 2 is used only to originate attack traffic toward Machine 1's public IP — never toward any other target
- Both machines are disposable: snapshotted before live testing begins, destroyable and rebuildable if compromise is suspected

## Addendum: final evaluation layout

The final evaluation uses a public VPS for data collection and a five machine lab with a dedicated gateway. See `docs/Lab_Deployment.md`. Where this file describes a two machine layout, the lab document takes precedence.
