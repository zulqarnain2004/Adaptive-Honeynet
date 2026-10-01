"""
Adaptive Deception Mesh — API Server

Wraps the honeynet pipeline (trained ensemble classifier, calibrated
confidence, Isolation Forest anomaly module, ensemble-weighted SHAP,
per-zone low-interaction decoys, decoy and behavior intelligence, zone
level distributed-attack defense) behind an HTTP API.

Run with:  uvicorn src.api_server:app --host 0.0.0.0 --port 8000

Set ADM_ZONE_CONFIG to a zones.json (see deploy/lab_config.example.json).
Set ADM_START_DECOYS=1 to actually bind the low-interaction decoy
services (SSH, HTTP, FTP, telnet, MySQL, Redis) on this host — otherwise
the API runs with detection, redirect (dry run) and remediation only,
and no decoy is listening.
"""

import json
import os
import numpy as np
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.behavior_tracker import BehaviorConfig, SourceBehaviorTracker
from src.decoy_intel import DecoyEventCollector, DecoyEventTailer, DecoyIntel
from src.decoys import DecoyManager, JsonlSink, PERSONAS
from src.enforcement import NftablesEnforcer, RedirectController
from src.explainability import ExplainabilityModule
from src.honeynet_pipeline import FlowInfo, HoneynetPipeline
from src.model_artifacts import load_serving_artifacts
from src.persona_bandit import PersonaBandit
from src.threat_intel import HoneypotObservations
from src.zone_defense import ZoneDefense, ZoneDefenseConfig
from src.zones import ZoneMap

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
SEARCH_DIRS = [PROCESSED_DIR, RESULTS_DIR]
DEMO_SOURCES = [f"198.51.100.{i}" for i in range(10, 16)]
DEFAULT_ZONE_CONFIG = ROOT_DIR / "deploy" / "lab_config.example.json"

V1_STATIC_METRICS = {
    "dataset": "UNSW-NB15", "model_version": "v1", "accuracy": 0.9919, "precision": 0.8947,
    "recall": 0.9447, "f1": 0.9190, "roc_auc": 0.9991, "false_positive_rate": 0.0057,
}

app = FastAPI(title="Adaptive Deception Mesh API")
CORS_ORIGINS = [o.strip() for o in os.environ.get(
    "ADM_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173",
).split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])

_state = {"pipeline": None, "artifacts": None, "zone_map": None, "decoy_manager": None, "tailers": []}


def _load_zone_map() -> ZoneMap:
    path = os.environ.get("ADM_ZONE_CONFIG", str(DEFAULT_ZONE_CONFIG))
    return ZoneMap.from_file(path)


def _build_redirector(zone_map: ZoneMap) -> RedirectController:
    with open(os.environ.get("ADM_ZONE_CONFIG", str(DEFAULT_ZONE_CONFIG))) as f:
        config = json.load(f)
    enforcer = NftablesEnforcer(
        dry_run=os.environ.get("ADM_LIVE_ENFORCEMENT", "0") != "1",
        real_networks=[str(n) for n in zone_map.real_networks()], mgmt_networks=config.get("mgmt_networks", []),
        zone_limit_rate=int(os.environ.get("ADM_ZONE_LIMIT_RATE", "300")),
        zone_limit_burst=int(os.environ.get("ADM_ZONE_LIMIT_BURST", "100")),
    )
    return RedirectController(enforcer, zone_map=zone_map)


def _maybe_start_decoys(zone_map: ZoneMap):
    if os.environ.get("ADM_START_DECOYS") != "1":
        return None, None
    log_dir = Path(os.environ.get("ADM_DECOY_LOG_DIR", str(PROCESSED_DIR / "decoy_logs")))
    log_dir.mkdir(parents=True, exist_ok=True)
    sink = JsonlSink(log_dir / "decoys.jsonl")
    manager = DecoyManager(zone_map, sink, bind_host_override=os.environ.get("ADM_DECOY_BIND"))
    manager.start()
    return manager, log_dir / "decoys.jsonl"


def _build_pipeline(dataset: str = "unsw"):
    artifacts = load_serving_artifacts(
        dataset, SEARCH_DIRS, prefer_version=os.environ.get("MODEL_VERSION", "auto"),
    )
    explainer = ExplainabilityModule(artifacts["ensemble"], artifacts["feature_names"])

    zone_map = _load_zone_map()
    redirector = _build_redirector(zone_map)
    decoy_intel = DecoyIntel(clock=__import__("time").time)
    behavior_tracker = SourceBehaviorTracker(BehaviorConfig(), clock=__import__("time").time)
    zone_defense = ZoneDefense(zone_map, redirector.enforcer, ZoneDefenseConfig(), clock=__import__("time").time)
    manager, log_path = _maybe_start_decoys(zone_map)
    persona_bandit = None
    if manager is not None:
        persona_bandit = PersonaBandit(
            list(zone_map.zones), {n: PERSONAS[n] for n in PERSONAS}, zone_map=zone_map, clock=__import__("time").time,
        )

    pipeline = HoneynetPipeline(
        ensemble_model=artifacts["ensemble"], anomaly_model=artifacts["anomaly"], explainer=explainer,
        hitl_policy=artifacts["hitl_policy"], feature_names=artifacts["feature_names"], zone_map=zone_map,
        redirector=redirector, decoy_intel=decoy_intel, behavior_tracker=behavior_tracker, zone_defense=zone_defense,
        persona_bandit=persona_bandit, decoy_manager=manager,
        require_verified_source=os.environ.get("ADM_REQUIRE_VERIFIED_SOURCE", "1") == "1",
    )

    tailers = []
    if manager is not None and log_path is not None:
        tailers.append(DecoyEventTailer(log_path, DecoyEventCollector(
            decoy_intel, HoneypotObservations(clock=__import__("time").time), pipeline.on_decoy_event,
        ).handle, from_start=False))

    return pipeline, artifacts, zone_map, manager, tailers


@app.on_event("startup")
def startup():
    pipeline, artifacts, zone_map, manager, tailers = _build_pipeline("unsw")
    _state.update(pipeline=pipeline, artifacts=artifacts, zone_map=zone_map, decoy_manager=manager, tailers=tailers)


@app.on_event("shutdown")
def shutdown():
    if _state.get("decoy_manager") is not None:
        _state["decoy_manager"].stop()


def _jsonify(obj):
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _poll_decoys():
    for tailer in _state["tailers"]:
        tailer.poll()


@app.get("/health")
def health():
    artifacts = _state["artifacts"]
    return {
        "status": "ok",
        "pipeline_ready": _state["pipeline"] is not None,
        "model_version": artifacts["version"] if artifacts else None,
        "model_fallback_reason": artifacts["fallback_reason"] if artifacts else None,
        "zones": len(_state["zone_map"]) if _state["zone_map"] else 0,
        "decoys_running": _state["decoy_manager"] is not None,
    }


@app.get("/metrics")
def metrics():
    artifacts = _state["artifacts"]
    if artifacts and artifacts["metrics"]:
        return {"dataset": "UNSW-NB15", "model_version": artifacts["version"], **artifacts["metrics"]}
    return V1_STATIC_METRICS


@app.get("/zones")
def zones():
    return {"zones": _state["zone_map"].describe()}


@app.get("/flow/random")
def random_flow():
    """Pulls a REAL row from the held-out UNSW-NB15 test set, runs it through
    the actual pipeline against a random zone's network, and returns the real decision."""
    _poll_decoys()
    pipeline = _state["pipeline"]
    artifacts = _state["artifacts"]
    zone_map = _state["zone_map"]
    X_pool, y_pool = artifacts["X_pool"], artifacts["y_pool"]
    feature_names = artifacts["feature_names"]

    idx = np.random.randint(len(y_pool))
    X_row = X_pool[idx]
    raw_dict = dict(zip(feature_names, X_row.tolist()))

    demo_source = DEMO_SOURCES[np.random.randint(len(DEMO_SOURCES))]
    zone_id = list(zone_map.zones)[np.random.randint(len(zone_map))]
    zone = zone_map.zones[zone_id]
    dst_ip = str(next(iter(zone.networks[0].hosts()), zone.networks[0].network_address)) if zone.networks else zone.decoy_ip

    result = pipeline.process_flow(
        X_row, raw_feature_dict=raw_dict, source_id=demo_source, node_id=dst_ip,
        source_verified=bool(np.random.random() < 0.85),
    )

    return {
        "demo_source_id": demo_source,
        "demo_dst_ip": dst_ip,
        "true_label": "attack" if y_pool[idx] == 1 else "benign",
        "model_version": artifacts["version"],
        "stages": _jsonify(result["stages"]),
        "used_fallback": result["used_fallback_anywhere"],
    }


@app.post("/simulate_failure")
def simulate_failure():
    """Breaks the classification stage for ONE call to demonstrate fail-safe, then restores it."""
    pipeline = _state["pipeline"]
    original = pipeline._classify

    def broken(X_row_2d):
        raise RuntimeError("simulated classifier crash (triggered via API)")

    pipeline._classify = broken
    artifacts = _state["artifacts"]
    X_row = artifacts["X_pool"][0]
    raw_dict = dict(zip(artifacts["feature_names"], X_row.tolist()))
    result = pipeline.process_flow(X_row, raw_feature_dict=raw_dict, source_id=DEMO_SOURCES[0])
    pipeline._classify = original

    return {"stages": _jsonify(result["stages"]), "used_fallback": result["used_fallback_anywhere"]}


@app.get("/enforcement")
def enforcement():
    controller = _state["pipeline"].redirector
    enforcer = controller.enforcer
    return {
        "dry_run": enforcer.dry_run,
        "active_redirects": {k: v["honeypot"] for k, v in enforcer.redirects.items()},
        "active_limits": list(enforcer.limited),
        "recent_scripts": [h["script"] for h in enforcer.history[-10:]],
        "audit": controller.audit[-10:],
    }


@app.get("/zone_defense")
def zone_defense_status():
    defense = _state["pipeline"].zone_defense
    return {"zones": defense.status()} if defense is not None else {"zones": []}


@app.get("/decoys")
def decoys_status():
    _poll_decoys()
    manager = _state["decoy_manager"]
    if manager is None:
        return {"running": False, "zones": []}
    return {"running": True, "zones": manager.status()}


@app.post("/decoys/adapt_personas")
def adapt_personas():
    _poll_decoys()
    changes = _state["pipeline"].adapt_personas()
    return {"changes": changes}
