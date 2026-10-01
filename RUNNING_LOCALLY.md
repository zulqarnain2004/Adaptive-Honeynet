# Running the Full Stack Locally (Frontend + Backend Connected)

This is the one thing that couldn't be done inside the dev sandbox — the browser-rendered
dashboard has no way to reach a backend running in an isolated container with no public port.
On your own machine, both pieces are on localhost together, so it connects for real.

## 1. Backend (real trained pipeline, served over HTTP)

```bash
# from the project root, with src/ and data/processed/ in place
pip install -r requirements.txt
uvicorn src.api_server:app --host 0.0.0.0 --port 8000
```

Verify it's up:
```bash
curl http://localhost:8000/health
# {"status":"ok","pipeline_ready":true}
```

Endpoints:
- `GET /health` — readiness check
- `GET /metrics` — real, verified Phase 2 evaluation results
- `GET /flow/random` — pulls a REAL row from the held-out UNSW-NB15 test set, runs it through
  the actual trained classifier + anomaly module + SHAP + HITL routing + RL agent + CSP/A*,
  returns the real decision
- `POST /simulate_failure` — deliberately breaks the classification stage for one call to
  demonstrate the fail-safe fallback, then restores it
- `GET /topology` — current zone resource state

## 2. Frontend (the dashboard)

Open `dashboard/adaptive_deception_mesh_dashboard.jsx` in your React environment (or paste it
into a Claude.ai artifact / a local Vite+React project with `recharts` and `lucide-react`
installed). It's already pointed at `http://localhost:8000` by default.

Once both are running:
- The header will show **"BACKEND CONNECTED"** instead of "BACKEND OFFLINE — SIMULATING"
- The Live Detection Feed, RL Policy, Topology, and A* panels will show REAL data from your
  trained models instead of the client-side simulation
- Model Metrics panel will fetch live from `/metrics`
- "simulate stage failure" button will call the real `/simulate_failure` endpoint and show the
  actual fallback response from your FailSafeMonitor

If the backend becomes unreachable at any point (stopped, crashed, network issue), the
dashboard automatically falls back to local simulation and shows "BACKEND OFFLINE —
SIMULATING" — this graceful degradation is itself a small demonstration of the same fail-safe
philosophy the backend uses internally.

## Notes

- CORS is wide open (`allow_origins=["*"]`) in `api_server.py` — fine for local dev, tighten
  before ever exposing this beyond localhost (relevant once you reach the actual VPS deployment
  phase, where this becomes a real security consideration, not just a dev convenience).
- The backend currently loads the UNSW-NB15 model/pipeline on startup. To serve CIC-IDS2018
  instead, change `_build_pipeline("unsw")` to `_build_pipeline("cic")` in `api_server.py`'s
  `startup()` function.
- `/flow/random` samples from the real held-out test set each call — so results will vary
  call to call, same as they would against genuinely new traffic.
