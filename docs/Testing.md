# Testing

## Running the suite
```bash
pip install pytest
python -m pytest tests/ -v
```

## Coverage
| Test file | Covers |
|---|---|
| `test_ensemble_classifier.py` | Stacked ensemble classifier, isotonic calibration |
| `test_anomaly_module.py` | Isolation Forest anomaly flagging |
| `test_rl_agent.py` | DQN agent, honeypot repositioning RL environment |
| `test_csp_astar_planner.py` | CSP constraint validation, A* placement search |
| `test_phase3_modules.py` | Message bus, fail-safe monitor, checkpoint manager, drift detection, pipeline orchestrator |

47 tests total, per `README.md`.

## Manual verification (not automated)
The following were verified manually during development and are not
covered by the automated suite — worth re-checking after any change to the
affected subsystem:
- End-to-end dashboard ↔ API connectivity (`RUNNING_LOCALLY.md`)
- Real UNSW-NB15 flow classification via `/flow/random` (feature array
  shape must exactly match `unsw_selected_features.txt` — a shape mismatch
  is silently caught by the fail-safe and doesn't raise a visible error,
  see `docs/API.md`)
- Fail-safe recovery after a triggered failure (`/simulate_failure`) — confirm
  it returns to `"source": "ml_pipeline"` on the next call rather than staying
  in fallback mode

## Current test suite

Run everything with `python3 -m pytest tests -q`. The suite has more than 400 tests and takes about one minute.

1. Extraction: `tests/test_flow_extractor.py` builds synthetic pcap files byte by byte, covering link types, timestamp resolutions, IPv6, VLAN tags, truncated captures, timeouts and FIN or RST handling. Packet parsing was also cross checked against scapy once during development.
2. Enforcement: `tests/test_enforcement.py` validates generated rules with `nft -c` when the binary is available, and checks injection strings, protected networks, caps and expiry against a fake runner.
3. Pipeline: `tests/test_pipeline_rl_state.py`, `tests/test_pipeline_drift_gate.py` and `tests/test_lab_evaluation.py` cover per source state, capacity accounting, redirect following, drift wiring and an end to end run from pcap to redirect to metrics.
4. Retraining: `tests/test_retraining_gate.py` covers label trust, poisoning filters, gates, approval, rollback and auto mode on synthetic drift.
5. Improvements: `tests/test_adversarial_eval.py`, `tests/test_federated.py`, `tests/test_multi_agent.py`, `tests/test_threat_intel.py`, `tests/test_numpy_mlp.py`.
6. Experiments: `tests/test_experiments.py` runs each experiment with a tiny budget and checks the structure and the key claims.

What the tests do not cover: real datasets, a live firewall, a real TAXII server, a real VPS capture, and Docker builds. Test those in the lab.
