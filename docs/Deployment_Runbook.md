# Deployment & Isolation Runbook — Adaptive Deception Mesh

Supervisor: Dr. Rashid Jillani | Co-Supervisors: Ms. Beenish Urooj, Ms. Noor Nayyer
Team: Zulqarnain Umar (2023556), Awais Khan (2023139), Moawiz-ur-Rehman (2023278)
Document Version: 1.0

## 1. Purpose
Practical, operational checklist for deploying, isolating, and safely
operating the Target VPS (Machine 1) and Attacker Machine (Machine 2)
during live testing. For team use, not academic review.

## 2. Pre-Deployment Checklist (Machine 1 — Target VPS)
- [ ] Provision VPS (min spec: 1 vCPU, 2GB RAM, 25–50GB SSD, per NFR-4)
- [ ] Apply OS-level hardening (disable unused services, latest patches)
- [ ] Configure firewall: allow only intended bait service ports; block all outbound by default, allow only what logging requires
- [ ] Restrict admin access (SSH) to team-known IPs, key-based auth only, no password auth
- [ ] Deploy all services inside Docker containers — no bait service on host OS directly
- [ ] Configure Zeek to capture and log all traffic
- [ ] Verify Redis message bus is not exposed externally (internal-only binding)
- [ ] Verify dashboard is behind RBAC/authentication before any public exposure
- [ ] Take a clean snapshot of the fully configured VPS before going live

## 3. Pre-Deployment Checklist (Machine 2 — Attacker Machine)
- [ ] Provision separate VM/VPS or designate a team device, isolated from personal accounts/data where possible
- [ ] Install required toolset (Kali Linux or equivalent: nmap, Metasploit, hydra)
- [ ] Prepare scripted adversarial ML test suite (FGSM-style, RL reward-gaming probes) in advance — team-reviewed before use
- [ ] Confirm Machine 2 has no stored credentials/access/connection to any system other than the intended Target VPS

## 4. Go-Live Sequence
1. Confirm Rules of Engagement and Data Handling Policy are finalized and understood by all team members
2. Confirm supervisor sign-off has been obtained (Section 8)
3. Bring Machine 1 online with bait services exposed
4. Verify logging (Zeek, feature pipeline, dashboard) is actively capturing data
5. Monitor for the first 24–48 hours to confirm system stability before leaving fully unattended
6. Begin passive opportunistic-traffic collection window

## 5. During Live Operation
- Check system health and logging integrity at regular intervals (daily recommended)
- Confirm the Fail-Safe Monitor is functioning (test periodically, don't wait for a real failure)
- Only initiate red-team testing (Machine 2) during pre-agreed windows, per the RoE
- Tag and separate red-team-originated traffic from passive traffic immediately, not retroactively

## 6. Kill-Switch Procedure
If unexpected behavior, suspected compromise, or containment failure is observed:
1. Immediately disable inbound network access to Machine 1 (via provider's network/firewall console, not just OS-level)
2. Do not attempt to "clean" the machine — treat it as untrusted
3. Preserve logs/snapshot for post-incident review if safe to do so
4. Destroy the instance once logs are secured
5. Rebuild from the clean pre-deployment snapshot if continuing
6. Log the incident: timestamp, observed behavior, action taken, outcome

Any team member may trigger this procedure independently — no consensus required to stop.

## 7. Post-Collection Wind-Down
- Confirm the live collection window (and any red-team testing) has concluded per the planned timeline
- Export and securely back up all logs/datasets needed for evaluation
- Take Machine 1 offline once sufficient data has been collected
- Retain both machines only as long as needed for verification, then destroy per the Data Handling & Retention Policy's deletion timeline

## 8. Supervisor Sign-Off Checkpoint
Before Section 4 (Go-Live Sequence) begins, written confirmation from Dr.
Jillani acknowledging review of the Threat Model, Rules of Engagement, and
this Runbook should be obtained and kept on file with the project
documentation.
