# API Reference — Backend (`src/api_server.py`)

Base URL (local dev): `http://localhost:8000`

## `GET /health`
Readiness check.
```json
{"status": "ok", "pipeline_ready": true}
```

## `GET /metrics`
Real, verified evaluation results from training (static — computed once,
not recalculated per request).
```json
{
  "dataset": "UNSW-NB15",
  "accuracy": 0.9919,
  "precision": 0.8947,
  "recall": 0.9447,
  "f1": 0.9190,
  "roc_auc": 0.9991,
  "false_positive_rate": 0.0057
}
```

## `GET /flow/random`
Pulls a random row from the held-out test set and runs it through the full
pipeline: trained classifier → anomaly module → SHAP → HITL routing → RL
agent → CSP/A* planner. Returns the real decision at each stage.

Key response fields:
- `true_label` — ground-truth label for the sampled flow (`"benign"` / `"attack"`)
- `stages.classification.source` — `"ml_pipeline"` if the real trained model
  scored the flow, or `"fallback_static_rule"` if the FailSafeMonitor caught
  an exception/timeout and substituted the crude rule-based fallback
- `stages.classification.confidence` — calibrated probability of the
  **attack** class (isotonic-calibrated), not a generic confidence measure
- `stages.explanation` — SHAP feature attributions for the decision
- `stages.hitl_routing` — `"auto_benign"` / `"auto_attack"` / escalated to HITL, per the two-threshold policy

Note: requires `data/processed/<dataset>_X_final_test.npy` and
`_y_final_test.npy` to exist — see `SETUP_NOTES.md` if this 404s/500s on
startup.

## `POST /simulate_failure`
Deliberately breaks the classification stage for one call to demonstrate
the fail-safe fallback, then restores it. Useful for confirming
`FailSafeMonitor` recovers correctly rather than staying stuck in fallback
mode (see `docs/Deployment_Runbook.md` §5 — "test periodically, don't wait
for a real failure").

## `GET /topology`
Current zone resource state (CPU/RAM/bandwidth capacity + stealth score per
zone) from the `NetworkTopology` model.

## CORS
Wide open (`allow_origins=["*"]`) in the current dev configuration. Per
`docs/Deployment_Runbook.md`, this must be tightened before any exposure
beyond localhost — relevant once this reaches the actual VPS deployment
phase (NFR-4, NFR-11).
