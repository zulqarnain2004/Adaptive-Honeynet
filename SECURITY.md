# Security Policy

## Scope
This repository contains a research/academic honeypot system (GIKI FYP).
It is designed to be deliberately exposed to attacker traffic **only**
within the isolated, disposable infrastructure described in
`docs/Architecture.md` and operated per `docs/Deployment_Runbook.md`.

## Reporting a vulnerability in this code
If you find a vulnerability in the detection/RL/CSP pipeline code itself
(as opposed to the intentional bait services, which are meant to look
vulnerable), please open an issue or contact the team directly rather than
disclosing publicly, since this is an active academic project.

## Out of scope
- Vulnerabilities in the bait services (fake SSH/HTTP/DB) — these are
  intentionally simulated as vulnerable targets, per the Threat Model
- Any live deployment instance — no live deployment is currently running;
  see `docs/Deployment_Runbook.md` for the go-live checklist and
  supervisor sign-off requirement before any instance goes public

## Isolation guarantee
Per `docs/Architecture.md` §6 and NFR-11, any live deployment of this
system has no network path to GIKI institutional infrastructure or any
team member's personal systems. If you believe this guarantee has been
violated, please report immediately.
