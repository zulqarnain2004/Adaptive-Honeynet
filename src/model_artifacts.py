import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.hitl_threshold import derive_hitl_threshold

DEFAULT_HITL_POLICIES = {
    "unsw": {"t_low": 0.349, "t_high": 0.500},
    "cic": {"t_low": 0.050, "t_high": 0.133},
}


class ArtifactError(RuntimeError):
    pass


def _to_builtin(obj):
    if isinstance(obj, dict):
        return {k: _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def v2_filenames(name: str) -> dict:
    return {
        "ensemble": f"{name}_ensemble_model_v2.pkl",
        "anomaly": f"{name}_anomaly_model_v2.pkl",
        "features": f"{name}_v2_feature_names.txt",
        "thresholds": f"{name}_v2_hitl_thresholds.json",
        "x_pool": f"{name}_v2_X_final_test.npy",
        "y_pool": f"{name}_v2_y_final_test.npy",
        "metrics": f"{name}_v2_metrics.json",
        "behavior_fill": f"{name}_v2_behavior_fill.json",
    }


def v1_filenames(name: str) -> dict:
    return {
        "ensemble": f"{name}_ensemble_model.pkl",
        "anomaly": f"{name}_anomaly_model.pkl",
        "features": f"{name}_selected_features.txt",
        "x_pool": f"{name}_X_final_test.npy",
        "y_pool": f"{name}_y_final_test.npy",
    }


def save_v2_artifacts(name: str, model, X_holdout: np.ndarray, y_holdout: np.ndarray,
                      feature_names: list, out_dir, metrics: dict = None, seed: int = 42,
                      behavior_fill: dict = None) -> dict:
    if len(np.unique(y_holdout)) < 2:
        raise ArtifactError("holdout set must contain both classes to calibrate and derive thresholds")
    if X_holdout.shape[1] != len(feature_names):
        raise ArtifactError(
            f"holdout has {X_holdout.shape[1]} columns but {len(feature_names)} feature names were given"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = v2_filenames(name)

    X_cal, X_final, y_cal, y_final = train_test_split(
        X_holdout, y_holdout, test_size=0.5, stratify=y_holdout, random_state=seed,
    )

    model.calibrate(X_cal, y_cal)
    thresholds = _to_builtin(derive_hitl_threshold(model, X_cal, y_cal))

    with open(out_dir / names["ensemble"], "wb") as f:
        pickle.dump(model, f)
    (out_dir / names["features"]).write_text("\n".join(feature_names) + "\n")
    (out_dir / names["thresholds"]).write_text(json.dumps(thresholds, indent=2))
    np.save(out_dir / names["x_pool"], X_final.astype("float32"))
    np.save(out_dir / names["y_pool"], y_final.astype("int8"))
    if metrics is not None:
        (out_dir / names["metrics"]).write_text(json.dumps(_to_builtin(metrics), indent=2))
    if behavior_fill is not None:
        (out_dir / names["behavior_fill"]).write_text(json.dumps(_to_builtin(behavior_fill), indent=2))

    return thresholds


def _find(filename: str, search_dirs: list):
    for directory in search_dirs:
        candidate = Path(directory) / filename
        if candidate.exists():
            return candidate
    return None


def _read_feature_names(path: Path) -> list:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _validate(ensemble, feature_names: list, X_pool: np.ndarray, y_pool: np.ndarray, label: str):
    if X_pool.ndim != 2:
        raise ArtifactError(f"{label}: test pool must be 2D, got shape {X_pool.shape}")
    if len(X_pool) != len(y_pool):
        raise ArtifactError(f"{label}: test pool has {len(X_pool)} rows but {len(y_pool)} labels")
    if X_pool.shape[1] != len(feature_names):
        raise ArtifactError(
            f"{label}: test pool has {X_pool.shape[1]} columns but {len(feature_names)} feature names"
        )
    expected = getattr(getattr(ensemble, "base_xgb_", None), "n_features_in_", None)
    if expected is not None and expected != len(feature_names):
        raise ArtifactError(
            f"{label}: model expects {expected} features but {len(feature_names)} feature names were found"
        )
    if not hasattr(ensemble, "calibrator_"):
        raise ArtifactError(
            f"{label}: ensemble is not calibrated, so the pipeline would silently fall back to static rules"
        )


def _missing(names: dict, keys: list, search_dirs: list) -> list:
    return [names[k] for k in keys if _find(names[k], search_dirs) is None]


def load_serving_artifacts(dataset: str, search_dirs: list, prefer_version: str = "auto") -> dict:
    if prefer_version not in ("auto", "v1", "v2"):
        raise ArtifactError(f"prefer_version must be auto, v1 or v2, got {prefer_version}")

    search_dirs = [Path(d) for d in search_dirs]
    v2 = v2_filenames(dataset)
    v1 = v1_filenames(dataset)
    v2_required = ["ensemble", "anomaly", "features", "thresholds", "x_pool", "y_pool"]
    v1_required = ["ensemble", "anomaly", "features", "x_pool", "y_pool"]

    missing_v2 = _missing(v2, v2_required, search_dirs)
    missing_v1 = _missing(v1, v1_required, search_dirs)
    searched = ", ".join(str(d) for d in search_dirs)

    fallback_reason = None
    if prefer_version == "v2":
        if missing_v2:
            raise ArtifactError(f"v2 artifacts missing for {dataset}: {missing_v2} (searched {searched})")
        version = "v2"
    elif prefer_version == "v1":
        version = "v1"
    elif not missing_v2:
        version = "v2"
    else:
        version = "v1"
        fallback_reason = f"v2 artifacts incomplete, missing: {missing_v2}"

    names = v2 if version == "v2" else v1
    missing = missing_v2 if version == "v2" else missing_v1
    if missing:
        raise ArtifactError(f"{version} artifacts missing for {dataset}: {missing} (searched {searched})")

    ensemble = _load_pickle(_find(names["ensemble"], search_dirs))
    anomaly = _load_pickle(_find(names["anomaly"], search_dirs))
    feature_names = _read_feature_names(_find(names["features"], search_dirs))
    X_pool = np.load(_find(names["x_pool"], search_dirs))
    y_pool = np.load(_find(names["y_pool"], search_dirs))

    _validate(ensemble, feature_names, X_pool, y_pool, f"{dataset} {version}")

    metrics = None
    behavior_fill = None
    if version == "v2":
        thresholds_full = json.loads(_find(v2["thresholds"], search_dirs).read_text())
        hitl_policy = {"t_low": float(thresholds_full["t_low"]), "t_high": float(thresholds_full["t_high"])}
        metrics_path = _find(v2["metrics"], search_dirs)
        if metrics_path is not None:
            metrics = json.loads(metrics_path.read_text())
        fill_path = _find(v2["behavior_fill"], search_dirs)
        if fill_path is not None:
            behavior_fill = json.loads(fill_path.read_text())
    else:
        if dataset not in DEFAULT_HITL_POLICIES:
            raise ArtifactError(f"no default HITL policy for dataset {dataset}")
        hitl_policy = dict(DEFAULT_HITL_POLICIES[dataset])

    return {
        "version": version,
        "dataset": dataset,
        "ensemble": ensemble,
        "anomaly": anomaly,
        "feature_names": feature_names,
        "hitl_policy": hitl_policy,
        "X_pool": X_pool,
        "y_pool": y_pool,
        "metrics": metrics,
        "behavior_fill": behavior_fill,
        "fallback_reason": fallback_reason,
    }
