# Setup Notes — Fixes Applied (Aug 2026 Debug Session)

This package is the original Phase 2/3 export with fixes applied for running
on Windows + Python 3.11. It does NOT include your real trained data files
(unsw_X_final_test.npy, regenerated models, etc.) — those live only on the
machine you ran the pipeline on. Regenerate them using the steps below.

## 1. Backend setup

```powershell
cd phase2_export
pip install -r requirements.txt
```

`requirements.txt` in this package already has corrected pins for Python 3.11
(original pins for shap==0.52.0 and xgboost==3.4.0 required Python 3.12+ and
will fail to install on 3.11).

## 2. Fix: model files location

`api_server.py` loads models from `data/processed/`, but they ship in
`results/`. Run once:

```powershell
mkdir data\processed
copy results\*.pkl data\processed\
copy results\*.txt data\processed\
```

## 3. Fix: missing held-out test arrays

`api_server.py` requires `<dataset>_X_final_test.npy` / `_y_final_test.npy`,
which aren't included in this export (they're derived from the raw UNSW-NB15
dataset). Two options:

**Quick unblock (synthetic, for wiring/UI checks only — NOT real detections):**
```powershell
python -c "import numpy as np; X = np.random.rand(500, 30).astype(np.float32); y = np.random.randint(0, 2, 500); np.save('data/processed/unsw_X_final_test.npy', X); np.save('data/processed/unsw_y_final_test.npy', y)"
```
Note: must be 30 columns (matches `unsw_selected_features.txt`), not 29 —
`wc -l` undercounts by one if the file has no trailing newline on the last line.

**Real data (recommended):**
1. Download UNSW-NB15_1–4.csv and NUSW-NB15_features.csv from
   https://research.unsw.edu.au/projects/unsw-nb15-dataset
2. Place in `data/raw/` (exact filenames matter, case-sensitive)
3. Run:
   ```powershell
   python -m src.load_unsw_nb15
   python -m src.feature_engineering
   ```
4. **Fix: filename mismatch.** `feature_engineering.py` saves
   `unsw_X_test.npy` / `unsw_y_test.npy`, but `api_server.py` expects
   `unsw_X_final_test.npy` / `unsw_y_final_test.npy`. Copy/rename:
   ```powershell
   copy data\processed\unsw_X_test.npy data\processed\unsw_X_final_test.npy
   copy data\processed\unsw_y_test.npy data\processed\unsw_y_final_test.npy
   ```
5. Note: `feature_engineering.py` also processes CIC-IDS2018 and will crash
   if you don't have `data/processed/cic_ids2018_clean.parquet`. This is
   fine to ignore if you only need UNSW-NB15 — the UNSW section completes
   and saves its files before the script reaches the CIC section.

## 4. Run the backend

```powershell
uvicorn src.api_server:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/health
```

A `UserWarning` about xgboost model serialization version on startup is
harmless — not an error.

A recurring `UserWarning` from shap about "LightGBM ... output has changed
to a list of ndarray" on `/flow/random` calls is also harmless — a shap
version-compatibility notice, not a failure.

## 5. Frontend setup

```powershell
npm create vite@latest adm-dashboard -- --template react
cd adm-dashboard
npm install recharts lucide-react
npm install tailwindcss @tailwindcss/vite
copy <path-to>\dashboard\adaptive_deception_mesh_dashboard.jsx src\App.jsx
```

**Fix: Tailwind not configured.** The dashboard JSX uses Tailwind utility
classes, but a default Vite scaffold doesn't include Tailwind — without it,
panels overlap and text runs together. Replace `vite.config.js` and
`src/index.css` with the versions in `frontend_setup/` in this package.

Then:
```powershell
npm run dev
```

Open the printed URL. Header should read "BACKEND CONNECTED" if the backend
from step 4 is running.

## 6. Verifying real vs. synthetic data

Check `/flow/random` — `"source": "ml_pipeline"` means the real trained
classifier scored the flow. `"source": "fallback_static_rule"` means the
FailSafeMonitor caught an exception (e.g. wrong feature-array shape) and
silently substituted the crude rule-based fallback — check the shape of
whatever `.npy` files are loaded (must be exactly 30 columns).

## Next phase (not started)

Per the project's Requirements doc: live VPS deployment (FR-10), adversarial
robustness testing (FR-11), red-team exercise, and most NFRs (latency,
throughput, uptime, isolation) all require the actual Machine 1 / Machine 2
deployment described in the Architecture and Deployment Runbook documents —
none of this is testable in a local dev environment.


## Model versions and RL policy (0.3.1)

Run `python3 -m src.retrain_with_improvements` to produce the v2 artifacts in `results/`.
The API prefers v2 automatically when all of these exist for `unsw`:
`unsw_ensemble_model_v2.pkl`, `unsw_anomaly_model_v2.pkl`, `unsw_v2_feature_names.txt`,
`unsw_v2_hitl_thresholds.json`, `unsw_v2_X_final_test.npy`, `unsw_v2_y_final_test.npy`.
Otherwise it falls back to the v1 files and `/health` shows why.
Force a version with `MODEL_VERSION=v1` or `MODEL_VERSION=v2`.

The API looks in `data/processed/` first and then `results/`.
The RL policy is saved to `data/processed/rl_policy.npz` on first start.
Delete that file to retrain it.

## Docker

The Dockerfile now uses Python 3.12 to match the pinned dependencies, runs as a non root user, and expects `./data` and `./results` to be mounted by docker-compose.yml. It has not been built in the environment used to prepare this repository.
