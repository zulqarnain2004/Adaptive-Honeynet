# Changelog

All notable changes to this project are documented here.

## [Unreleased]
- Live VPS deployment (FR-10) — not started
- Adversarial robustness testing (FR-11) — not started
- Red-team exercise — not started
- Real Redis swap-in (replacing in-memory `MessageBus` stand-in)
- Cross-dataset generalization (FR-9/NFR-8) — evaluated, result documented
  as a genuine negative finding in `results/cross_dataset_findings.txt`;
  not yet resolved

## [0.5.0] Real honeynet: per zone decoys, source verification, zone defense
- New honeynet path: `src/zones.py` (endpoint to zone, zone to decoy, criticality, validated for overlaps and bad addresses), `src/decoys.py` (real low interaction SSH, HTTP, FTP, telnet, MySQL, Redis services behind four personas, per source and per event limits, JSONL logging), `src/decoy_intel.py` (turns decoy events into per source evidence, with a crash safe log tailer), `src/behavior_tracker.py` (long window per source scan detection for slow and low attacks that no single flow shows), `src/zone_defense.py` (per zone distinct source and flow rate detection, switches to a zone wide firewall rate limit during a distributed or spoofed flood), `src/persona_bandit.py` (a discounted UCB bandit per zone that switches a decoy's persona when repeated instant disconnects suggest fingerprinting), `src/honeynet_pipeline.py` (ties all of this together: redirects to the attacked zone's own decoy, requires a verified source before redirect or autonomous remediation, targets remediation correctly per action)
- Flow extractor: TCP handshake verification (SYN, SYN-ACK, ACK sequence numbers checked, including wraparound), exposed as `handshake_completed`; used as the default source verification signal
- Enforcement: reverse path filtering and an invalid connection state drop in the base ruleset, per zone destination rate limiting (`limit_destination`), a `TcpHealthCheck` so a redirect controller can skip a dead decoy, `RedirectController` can build itself from a `ZoneMap`
- API server rewritten around the honeynet pipeline: zone aware `/flow/random`, new `/zones`, `/decoys`, `/zone_defense`, `POST /decoys/adapt_personas`; decoys, live enforcement and source verification are each explicit opt in environment variables
- Deploy: `deploy/decoys_setup.sh`, `adm-decoys.service`, `adm-api.service`; `lab_config.example.json` now describes zones (subnets, decoy, ports, criticality) instead of a flat decoy IP list; the enforcement CLI and gateway setup script build honeypots and real networks from the zone map
- 165 new tests, almost all against real sockets and real TCP/SSH/MySQL/Redis wire formats rather than mocks; the earlier single decoy pipeline, RL/CSP/multi agent code and experiments are unchanged and still used by `src/experiments.py`

## [0.4.0] Workflow completion and improvements
- Pipeline: pcap flow extractor (`flow_extractor.py`, deploy capture scripts), per source RL state with zone heat, CSP capacity allocation and release on moves, move cooldown and budget reserve guards, drift checks fed from live traffic, threat intelligence context
- Enforcement: nftables redirect, isolation and block layer with dry run default, safety checks, kernel timeouts, redirect controller that follows the decoy, `NftExecutor` for the remediation engine, lab configuration and gateway setup script
- Gated retraining: staging store with trusted label sources, poisoning filters, candidate training, fixed reference set gates, approval, rollback monitor, optional auto mode
- Lab: benign traffic generator, attack runner with ground truth ledger, evaluation of flow level and event level metrics, adaptiveness experiments
- Improvements: adversarial robustness suite and probes, multi agent placement study, federated learning simulation with robust aggregation, threat intelligence store, STIX export and TAXII client
- Bug fixes: DQN gradient was divided by the batch size twice, drift detector produced false critical alarms on small windows, behavior features depended on batch medians at inference, message bus history grew without bound, an empty session store was treated as missing, confusion matrix ordering in lab evaluation
- Docs: README rewritten with a status table and honest results, `docs/Lab_Deployment.md`
- Tests: 400 plus

## [0.3.1] Serving and RL state fixes
- API server no longer crashes on shipped 2 learner models: `StackedEnsembleClassifier.predict_proba` and `ExplainabilityModule` now work with or without the RandomForest learner
- New `src/model_artifacts.py`: one loader for model, anomaly model, feature names, HITL thresholds and test pool, with v2 preferred and v1 fallback (`MODEL_VERSION` env var: auto, v1, v2). It rejects uncalibrated models and feature count mismatches at startup instead of silently falling back to static rules
- `retrain_with_improvements.py` now saves complete v2 artifacts: calibrated ensemble, feature names, HITL thresholds derived on a calibration half, a disjoint final test pool, and metrics
- `/health` reports `model_version` and any fallback reason, `/metrics` serves the metrics of the model actually loaded
- RL agent now receives real state: `src/rl_state.py` tracks smoothed detection confidence, engagement and resource budget from live pipeline decisions, replacing the fixed [0.5, 0.5, 0.5] placeholder
- Pipeline uses greedy inference, and each result carries an `rl_state` snapshot
- DQN policy is trained once (`RL_TRAIN_EPISODES`, default 300) and saved to `data/processed/rl_policy.npz`, then reloaded on later startups
- 46 new tests (142 total)

## [0.3.0] — Phase 3 integration
- Added FastAPI backend (`src/api_server.py`) serving the trained pipeline over HTTP
- Added React operations console dashboard (9-panel, live-connected)
- Added message bus, fail-safe monitor, checkpoint manager, drift detection
- Added end-to-end pipeline orchestrator and integration demo
- Regenerated real UNSW-NB15 features/models from raw dataset (previously synthetic placeholder data only)
- Verified dashboard against live backend with real held-out test flows

## [0.2.0] — Phase 2 complete (Steps 1–12)
- Data loaders for UNSW-NB15 and CIC-IDS2018
- Leakage-free feature engineering
- Stacked ensemble classifier (XGBoost + LightGBM + LR meta-learner), isotonic calibration
- Isolation Forest anomaly module
- SHAP explainability (ensemble-weighted)
- DQN skeleton + honeypot RL environment
- HITL two-threshold escalation policy
- CSP/A* constrained placement engine
- 47 unit tests, all passing

## [0.1.0] — Initial scope
- Project documentation: Architecture, Requirements, Threat Model, Rules of
  Engagement, Deployment Runbook, Risk & Fallback Plan, Data Handling Policy
