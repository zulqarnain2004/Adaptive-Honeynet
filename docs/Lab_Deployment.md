# Lab Deployment and Evaluation Plan

This document replaces the two machine layout in Architecture.md for the final evaluation. It describes a public VPS used only for data collection and a five machine lab used for controlled evaluation.

## 1. Two separate environments

1. The VPS is a data source. It exposes common services, records traffic, and never contains lab credentials or real assets. Its traffic is unlabeled apart from the fact that everything reaching a decoy service is treated as hostile.
2. The lab is the evaluation environment. Every attack and every benign session in it is scripted and recorded in a ledger, so the results have ground truth.

Wild VPS data is used for training. Lab data is used only for evaluation. Never mix the two.

## 2. Lab machines

| machine | role | notes |
| --- | --- | --- |
| gateway | runs the mesh, all traffic passes through it | nftables rules, pipeline, API, message bus |
| server | real asset | web app, database, SSH |
| honeypot | decoy copy of the server | separate segment, no path to the real network |
| attacker | runs controlled attacks | nmap, hydra and similar, wrapped by lab/attack_runner.py |
| client | generates benign traffic | lab/benign_traffic.py |

The gateway must be a separate machine from the server. If the server is compromised the monitor must survive.

Suggested addressing:

1. Attacker and client network: 10.30.0.0/24
2. Real network: 10.10.0.0/24
3. Honeypot network: 10.20.0.0/24, one decoy address per zone
4. Management network: 10.99.0.0/24, never redirected, blocked or isolated

Copy deploy/lab_config.example.json and adjust it. The same file drives the API and the nftables installer.

## 3. Firewall enforcement

1. Print the ruleset first: `python3 -m src.enforcement print --config lab.json`. Nothing is applied without the `--apply` flag.
2. Apply on the gateway with `deploy/gateway_setup.sh lab.json --apply`.
3. The ruleset drops any new connection started by a honeypot, drops every path between honeypots and the real network, and keeps management traffic working.
4. Redirect entries and blocks are kernel timeouts. They expire on their own even if the controller stops.
5. Only IPv4 is supported. Protected networks and special addresses can never be redirected, blocked or isolated.

The API always runs enforcement in dry run mode. Live changes are made only through the installer script.

## 4. Collecting data on the VPS

1. Install tcpdump and Python. Copy deploy/vps_capture.sh and deploy/adm-capture.service.
2. Set ADMIN_PORT to your SSH port so your own session is excluded from the capture.
3. Captures rotate hourly, are truncated to 128 bytes per packet, and keep the true payload length from the IP header.
4. Run `deploy/extract_daily.sh` once a day. It turns yesterday's captures into a flow table. Set ANON_KEY_FILE to store keyed hashes instead of addresses.
5. Check disk usage after the first day and adjust rotation before the month long run.
6. Read the provider terms of service about honeypots and scanning traffic before starting.

The extractor produces the common feature set used by both public datasets plus the behavior features. It writes the byte counts as payload bytes. If your training features used another definition, pass `--byte-mode ip` and compare the distributions before retraining.

## 5. From capture to retraining

1. Extract flows and build the feature matrix with `flows_to_model_matrix`, passing the behavior fill values saved next to the v2 model. Do not let it compute medians from a single batch.
2. Label with trusted sources only: honeypot traffic is hostile, client traffic from the lab is benign, analyst decisions come from the HITL queue. Model predictions are never labels.
3. Add the labeled rows to the staging store of the retraining gate.
4. Retrain on your own machine with `python3 -m src.retrain_with_improvements` to refresh the v2 artifacts.
5. Use the gate for later updates: it filters poisoned data, trains a candidate, tests it against the fixed reference sets, and waits for human approval unless auto mode is switched on.

## 6. Running the evaluation

1. Start the mesh on the gateway and confirm `/health` reports the expected model version.
2. On the client run `python3 -m lab.benign_traffic --target 10.10.0.5 --src-ip 10.30.0.6 --ledger benign.csv`.
3. On the attacker run each attack through the wrapper so the ledger gets a start time, end time and label:
   `python3 -m lab.attack_runner --name syn_scan --target 10.10.0.5 --src-ip 10.30.0.5 --ledger attacks.csv --preset syn_scan`
4. Keep the clocks of all machines synchronized. The ledger is matched to flows by time.
5. Capture on the gateway, extract flows, replay them through the pipeline with `replay_flows`, and score with `evaluate_lab_run`.
6. The report contains flow level precision, recall and false positive rate, the share of attacks detected and redirected, median time to detect and redirect, and the number of benign sessions wrongly flagged or redirected.

The lab tools refuse public addresses by default. Only attack machines and networks you own.

## 7. Adaptiveness experiments

Run `python3 -m src.experiments all --out results/experiments`. The results of the synthetic runs shipped with the repository are in results/experiments/report.md. To repeat the unseen attack experiment on your own data, save X_base, y_base, X_ref, y_ref, X_new, y_new, X_test_new and y_test_new in an npz file and pass `--npz`.

## 8. Known gaps

1. Redirect and isolation rules were validated for syntax with `nft -c` and against a fake runner. They have not been applied to a live gateway from this repository. Test them in the lab first.
2. The message bus is still in memory. Redis is provisioned in docker-compose.yml but not wired.
3. Feature extraction from live interfaces is offline. Captures are processed after rotation.

## 9. Honeynet architecture: per zone decoys, verification, zone defense

Section 2's five machines are the minimum for a controlled lab test. A real honeynet, and the lab once you want to demonstrate it as one, needs one more thing: **every zone has its own decoy, active all the time**, not one decoy that moves between zones.

### 9.1 Define the zones

Edit `deploy/lab_config.example.json`. Each zone needs:

```json
{"id": 0, "name": "web", "networks": ["10.10.0.0/28"], "decoy": "10.20.0.10", "ports": [80, 443, 22], "criticality": "low"}
```

`networks` are the real subnets in that zone. `decoy` is that zone's always on decoy address, in the decoy network (`10.20.0.0/24` in the examples), never inside a real network. `criticality` (`low`, `medium`, `high`) decides how much autonomy the remediation engine has for that zone; a `high` zone (a database, a domain controller) is never acted on autonomously, only escalated. `src/zones.py` rejects overlapping networks, a decoy address that collides with another zone's decoy or sits inside a real network, and unknown criticality values, so a config mistake is caught at startup, not during an incident.

### 9.2 Run the decoys

`python3 -m src.decoys --config deploy/lab_config.example.json --log /var/lib/adm/decoy_logs/decoys.jsonl` starts one decoy per zone. Each decoy exposes the services implied by that zone's `ports` (SSH, HTTP, FTP, telnet, MySQL, Redis) under one of four personas (`ubuntu_lamp`, `debian_nginx`, `centos_legacy`, `embedded_gateway`), so different zones can look like different kinds of machines. Every touch — a connection, an HTTP request, a login attempt — is written to the log as one JSON line; nothing about a real user going near a decoy exists, since no real user has any reason to.

Two attackers hitting the same zone hit the same decoy; the decoy tracks each by source IP so their sessions do not mix. Two attackers hitting different zones each get their own zone's decoy.

Running through the API instead: set `ADM_START_DECOYS=1` and, optionally, `ADM_DECOY_BIND`. The API starts the decoys, tails their log, and feeds it into the pipeline automatically.

### 9.3 Source verification before any action

The pipeline never redirects or autonomously remediates a source it has not verified. A source counts as verified if either:

1. The flow's TCP handshake actually completed (`handshake_completed` from the extractor) — this is what stops a spoofed source from being redirected or blocked, since a spoofed source never sees the reply that would let it complete the handshake.
2. The decoy itself already recorded that source (`src/decoy_intel.py`) — once a source has touched a decoy, it is confirmed regardless of what any later flow's handshake looks like.

An unverified but high confidence attack is still detected and logged; it is just not acted on until it is verified another way (the source completes a handshake, or touches a decoy). This is a real limitation, not a placeholder: a determined attacker who only ever sends spoofed traffic is undetectable this way, by design, because there is nothing to safely act on.

### 9.4 Zone defense against distributed and spoofed floods

`src/zone_defense.py` counts distinct sources and flagged flows per zone in a rolling window. When a zone crosses the threshold, per source redirect rules stop being the strategy and the zone's whole real network gets rate limited at the firewall (`limit_destination` in `src/enforcement.py`) instead, until the zone is quiet again for a cooldown period. Check `/zone_defense` on the API, or `defense.status()` in code, to see which zones are currently in this state.

### 9.5 What to check before calling it a honeynet in the report

1. `/zones` on the API lists every zone with its decoy and criticality — confirm every real segment you claim to cover actually has an entry.
2. `/decoys` shows each decoy's bound ports and live session count — confirm all of them are actually listening, not just configured.
3. Run two attacks in two different zones at the same time and confirm in `/enforcement` that they land on two different decoy addresses.
4. Run one attack from many source addresses at one zone and confirm `/zone_defense` shows that zone switching to the rate limited state.
