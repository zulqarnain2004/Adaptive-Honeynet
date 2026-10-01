# Threat Model — Adaptive Deception Mesh

GIKI, Faculty of Computer Science and Engineering
Supervisor: Dr. Rashid Jillani | Co-Supervisors: Ms. Beenish Urooj, Ms. Noor Nayyer
Team: Zulqarnain Umar (2023556), Awais Khan (2023139), Moawiz-ur-Rehman (2023278)
Document Version: 1.0

## 1. Purpose
Defines the adversary model the system is designed, built, and evaluated
against — what it's expected to detect/adapt to, and what's explicitly out
of scope, so development effort and evaluation criteria stay focused.

## 2. What Is Being Protected / Observed
The system protects no real production assets. It observes, detects, and
adaptively responds to attacker behavior directed at a controlled, isolated
honeynet. The asset of value is the integrity/reliability of the detection,
adaptation, and explanation pipeline itself — not any underlying data or
infrastructure the honeypots imitate.

## 3. Adversary Tiers

**Tier 1 — Opportunistic / Automated Attackers**: Mass internet scanners,
botnets, credential-stuffing tools, automated exploit kits with no specific
knowledge of this system. Test surface: live wild-exposure deployment.
Exercises: core ML detection, baseline HITL routing.

**Tier 2 — Honeypot-Aware / Evasive Attackers**: A human or semi-automated
adversary who suspects a honeypot and actively fingerprints/evades it —
low-and-slow techniques to stay under detection confidence thresholds. Test
surface: controlled, scoped red-team exercise. Exercises: RL-driven
repositioning, confidence calibration, CSP/A*-constrained deployment logic.

**Tier 3 — AI-Targeting Attackers**: Attacks the learning components
directly — adversarial evasion (FGSM-style), RL reward-gaming, active-learning
bias attempts. Test surface: small, scripted proof-of-concept tests, not
open-ended red-teaming. Exercises: adversarial robustness, RL reward
integrity, anomaly-flagging module.

## 4. Adversary Objective
Across all tiers: reconnaissance and engagement with the honeynet's
simulated assets — not exfiltration of real data, since none exists in the
environment.

## 5. Explicitly Out of Scope

| Excluded threat | Reason |
|---|---|
| Supply-chain attacks | Different attack surface (build pipeline/dependencies), requires unrelated tooling |
| Advanced Persistent Threats (APTs) | Requires high-value bait and multi-month dwell-time windows infeasible within an FYP timeline |
| True zero-day exploitation | By definition unknown/unpatterned; the Isolation Forest anomaly module is a bounded, honestly-labeled substitute — flags unknown-pattern traffic, doesn't claim true zero-day detection |
| Physical access attacks | Outside the network-observation scope entirely |

## 6. Evaluation Data Sources
- Known-attack detection: UNSW-NB15, CIC-IDS2018, cross-validated for generalization
- Real-world validation: custom logs from live honeypot deployment (Tier 1) and controlled red-team exercise (Tier 2/3)

## 7. Assumptions
- All live testing occurs on isolated, disposable cloud infrastructure with no network path to GIKI systems or personal team infrastructure
- Red-team exercises (Tier 2/3) are conducted under a written, scoped rules-of-engagement document agreed upon in advance
- Institutional/ethics sign-off is obtained prior to any live internet-facing deployment
