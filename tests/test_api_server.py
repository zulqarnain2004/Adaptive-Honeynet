import json
import pickle

import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.api_server as api_server
from src.decoys import SERVICE_DEFAULT_PORTS
from src.model_artifacts import save_v2_artifacts, v1_filenames, v2_filenames
from tests.test_model_artifacts import (
    FEATURE_NAMES, _anomaly, _data, _fit_ensemble, _make_legacy, _write_v1,
)

ZONE_CONFIG = {
    "mgmt_networks": ["10.99.0.0/24"],
    "zones": [
        {"id": 0, "name": "web", "networks": ["10.10.0.0/28"], "decoy": "10.20.0.10", "ports": [80], "criticality": "low"},
        {"id": 1, "name": "db", "networks": ["10.10.0.16/28"], "decoy": "10.20.0.11", "ports": [3306], "criticality": "high"},
    ],
}


@pytest.fixture(scope="module")
def parts():
    X, y = _data(seed=3)
    model = _fit_ensemble(X[:500], y[:500])
    anomaly = _anomaly(X[:500], y[:500])
    return model, anomaly, X[:500], y[:500], X[500:], y[500:]


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    monkeypatch.setattr(api_server, "SEARCH_DIRS", [tmp_path])
    monkeypatch.setattr(api_server, "PROCESSED_DIR", tmp_path)
    config_path = tmp_path / "zones.json"
    config_path.write_text(json.dumps(ZONE_CONFIG))
    monkeypatch.setenv("ADM_ZONE_CONFIG", str(config_path))
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    monkeypatch.delenv("ADM_START_DECOYS", raising=False)
    return tmp_path


def _write_model(api_env, parts, legacy=False):
    model, anomaly, X_train, y_train, X_hold, y_hold = parts
    fresh = pickle.loads(pickle.dumps(model))
    if legacy:
        fresh = _make_legacy(fresh, X_train, y_train)
    fresh.calibrate(X_hold, y_hold)
    _write_v1(api_env, fresh, anomaly, X_hold, y_hold)


def test_startup_builds_honeynet_pipeline_with_zones_and_decoys_off(api_env, parts):
    _write_model(api_env, parts)
    with TestClient(api_server.app) as client:
        health = client.get("/health").json()
        assert health["pipeline_ready"] is True and health["model_version"] == "v1"
        assert health["zones"] == 2 and health["decoys_running"] is False

        zones = client.get("/zones").json()["zones"]
        assert {z["name"] for z in zones} == {"web", "db"}

        flow = client.get("/flow/random").json()
        assert flow["stages"]["classification"]["source"] == "ml_pipeline"
        assert flow["stages"]["zone"]["name"] in ("web", "db")
        assert "redirect" in flow["stages"] and "remediation" in flow["stages"]
        assert client.get("/metrics").json()["model_version"] == "v1"


def test_enforcement_is_dry_run_by_default_and_reports_redirects(api_env, parts):
    _write_model(api_env, parts)
    with TestClient(api_server.app) as client:
        for _ in range(30):
            client.get("/flow/random")
        report = client.get("/enforcement").json()
        assert report["dry_run"] is True
        assert all(ip.startswith("10.20.0.") for ip in report["active_redirects"].values())


def test_zone_defense_endpoint_reports_per_zone_state(api_env, parts):
    _write_model(api_env, parts)
    with TestClient(api_server.app) as client:
        report = client.get("/zone_defense").json()
        assert {z["zone"] for z in report["zones"]} == {0, 1}
        assert all(z["state"] == "normal" for z in report["zones"])


def test_decoys_off_by_default_and_adapt_personas_is_a_noop(api_env, parts):
    _write_model(api_env, parts)
    with TestClient(api_server.app) as client:
        status = client.get("/decoys").json()
        assert status["running"] is False and status["zones"] == []
        assert client.post("/decoys/adapt_personas").json() == {"changes": []}


def test_decoys_can_be_started_and_touched_over_real_sockets(api_env, parts, monkeypatch):
    import socket

    _write_model(api_env, parts)
    config = json.loads(json.dumps(ZONE_CONFIG))
    for zone in config["zones"]:
        zone["ports"] = []
    (api_env / "zones.json").write_text(json.dumps(config))
    for service in ("http", "ssh"):
        monkeypatch.setitem(SERVICE_DEFAULT_PORTS, service, 0)
    monkeypatch.setenv("ADM_START_DECOYS", "1")
    monkeypatch.setenv("ADM_DECOY_BIND", "127.0.0.1")
    with TestClient(api_server.app) as client:
        status = client.get("/decoys").json()
        assert status["running"] is True and len(status["zones"]) == 2
        web_ports = next(z["ports"] for z in status["zones"] if z["zone"] == 0)
        assert "http" in web_ports

        sock = socket.create_connection(("127.0.0.1", web_ports["http"]), timeout=3)
        sock.sendall(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        reply = b""
        while b"</html>" not in reply:
            chunk = sock.recv(4096)
            if not chunk:
                break
            reply += chunk
        sock.close()
        assert b"200 OK" in reply

    api_server._state["decoy_manager"].stop()


def test_startup_fails_loudly_when_model_missing(api_env):
    with pytest.raises(Exception, match="artifacts missing"):
        with TestClient(api_server.app):
            pass


def test_startup_fails_loudly_when_zone_config_missing(api_env, parts, monkeypatch):
    _write_model(api_env, parts)
    monkeypatch.setenv("ADM_ZONE_CONFIG", str(api_env / "nope.json"))
    with pytest.raises(FileNotFoundError):
        with TestClient(api_server.app):
            pass


def test_simulate_failure_uses_fallback(api_env, parts):
    _write_model(api_env, parts)
    with TestClient(api_server.app) as client:
        result = client.post("/simulate_failure").json()
        assert result["used_fallback"] is True
        assert "stages" in client.get("/flow/random").json()


def test_v2_artifacts_are_preferred_and_metrics_come_from_them(api_env, parts):
    model, anomaly, X_train, y_train, X_hold, y_hold = parts
    fresh = pickle.loads(pickle.dumps(model))
    save_v2_artifacts("unsw", fresh, X_hold, y_hold, FEATURE_NAMES, api_env, metrics={"accuracy": 0.5, "f1": 0.4})
    with open(api_env / v2_filenames("unsw")["anomaly"], "wb") as f:
        pickle.dump(anomaly, f)
    with TestClient(api_server.app) as client:
        assert client.get("/health").json()["model_version"] == "v2"
        assert client.get("/metrics").json()["accuracy"] == 0.5
