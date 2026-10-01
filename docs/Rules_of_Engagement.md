# Rules of Engagement (RoE) — Controlled Red-Team Testing

Adaptive Deception Mesh
Supervisor: Dr. Rashid Jillani | Co-Supervisors: Ms. Beenish Urooj, Ms. Noor Nayyer
Team: Zulqarnain Umar (2023556), Awais Khan (2023139), Moawiz-ur-Rehman (2023278)
Document Version: 1.0

## 1. Purpose
Defines the authorized scope, boundaries, and conduct for all controlled
attack testing (Tier 2 and Tier 3, per the Threat Model) against the
honeypot deployment. No testing outside these terms is authorized.

## 2. Authorized Scope
**In-scope**: the designated Target VPS (Machine 1) public IP only, as
recorded at deployment time; only the bait services and pipeline
components explicitly deployed as part of this project.

**Explicitly out of scope**: any system/IP/service not owned and deployed
by the project team; any GIKI institutional infrastructure; any
third-party system, however discovered; any personal device/account
belonging to any team member or third party.

## 3. Authorized Personnel
Only the three named team members (Zulqarnain Umar, Awais Khan,
Moawiz-ur-Rehman) are authorized to initiate or conduct testing. Any
additional invited tester must be named in an addendum and briefed first.

## 4. Authorized Testing Activity

**Permitted (Tier 2 — honeypot-aware/evasive)**: reconnaissance/fingerprinting
against the target VPS; low-and-slow probing of detection thresholds;
standard pen-testing tooling (nmap, hydra, Metasploit) at the in-scope
target only.

**Permitted (Tier 3 — AI-targeting)**: scripted FGSM-style evasion attempts;
scripted, bounded RL reward-manipulation probes. Must be pre-scripted and
team-reviewed before execution — no open-ended adversarial ML testing.

**Not permitted**: denial-of-service or volumetric attacks of any kind; any
pivot attempt from the target VPS to another system; any technique not
listed above without prior team agreement and documentation.

## 5. Timing and Windows
Testing occurs only during pre-agreed windows, communicated in advance.
Passive collection (Tier 1) and active red-team testing (Tier 2/3) may
overlap, but active periods must be logged separately.

## 6. Emergency Stop Procedure
Any team member may halt testing immediately. The kill-switch procedure
(see Deployment Runbook) requires no consensus — one team member's
judgment is sufficient. Any stop event must be logged with timestamp,
reason, and system state.

## 7. Data Handling During Testing
All traffic generated during testing is logged/retained per the Data
Handling & Retention Policy, tagged "controlled/red-team-originated" and
kept distinguishable from passive traffic.

## 8. Acknowledgement
By conducting any testing activity under this document, each team member
confirms understanding of and agreement to these terms. Reviewed and
countersigned by the project supervisor prior to the start of live
testing.

| Name | Role | Acknowledged |
|---|---|---|
| Zulqarnain Umar | Team member | ☐ |
| Awais Khan | Team member | ☐ |
| Moawiz-ur-Rehman | Team member | ☐ |
