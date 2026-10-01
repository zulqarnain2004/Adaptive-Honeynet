"""
Adaptive Deception Mesh — Model Checkpointing & Rollback (Phase 3)

Versioned snapshots of the classifier (and, in principle, the RL policy —
same interface applies), with automatic rollback if a new model's live
performance drops below a threshold. Per the architecture doc's resilience
requirements and the earlier-discussed feature list.
"""

import pickle
import json
import time
from pathlib import Path


class ModelCheckpointManager:
    def __init__(self, checkpoint_dir: Path, model_name: str):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.manifest_path = self.checkpoint_dir / f"{model_name}_manifest.json"
        self._load_manifest()

    def _load_manifest(self):
        if self.manifest_path.exists():
            with open(self.manifest_path) as f:
                self.manifest = json.load(f)
        else:
            self.manifest = {"versions": [], "current_version": None}

    def _save_manifest(self):
        with open(self.manifest_path, "w") as f:
            json.dump(self.manifest, f, indent=2)

    def save_checkpoint(self, model, metrics: dict, set_as_current: bool = True) -> int:
        """
        Saves a new versioned checkpoint. Returns the new version number.
        metrics: e.g. {"accuracy": 0.98, "false_positive_rate": 0.01} —
        stored alongside the model so rollback decisions can be made
        without reloading/re-evaluating every checkpoint.
        """
        version = len(self.manifest["versions"]) + 1
        path = self.checkpoint_dir / f"{self.model_name}_v{version}.pkl"

        with open(path, "wb") as f:
            pickle.dump(model, f)

        entry = {
            "version": version,
            "path": str(path),
            "metrics": metrics,
            "timestamp": time.time(),
        }
        self.manifest["versions"].append(entry)
        if set_as_current:
            self.manifest["current_version"] = version
        self._save_manifest()
        return version

    def set_current(self, version: int):
        self._get_entry(version)
        self.manifest["current_version"] = version
        self._save_manifest()

    def update_metadata(self, version: int, **fields):
        entry = self._get_entry(version)
        entry.update(fields)
        self._save_manifest()

    def entry(self, version: int) -> dict:
        return dict(self._get_entry(version))

    def load_current(self):
        if self.manifest["current_version"] is None:
            raise RuntimeError(f"No checkpoint exists yet for '{self.model_name}'")
        return self.load_version(self.manifest["current_version"])

    def load_version(self, version: int):
        entry = self._get_entry(version)
        with open(entry["path"], "rb") as f:
            return pickle.load(f)

    def _get_entry(self, version: int) -> dict:
        for entry in self.manifest["versions"]:
            if entry["version"] == version:
                return entry
        raise ValueError(f"No checkpoint version {version} found for '{self.model_name}'")

    def rollback_if_degraded(self, new_version: int, metric_name: str = "accuracy",
                               max_allowed_drop: float = 0.02) -> dict:
        """
        Compares new_version's metric against the PREVIOUS current version.
        If the new version's metric dropped by more than max_allowed_drop,
        automatically reverts current_version back to the previous one and
        returns rollback details. Otherwise confirms the new version stays current.
        """
        new_entry = self._get_entry(new_version)
        previous_versions = [v for v in self.manifest["versions"] if v["version"] < new_version]

        if not previous_versions:
            return {"rolled_back": False, "reason": "no previous version to compare against"}

        previous = previous_versions[-1]
        new_metric = new_entry["metrics"].get(metric_name)
        prev_metric = previous["metrics"].get(metric_name)

        if new_metric is None or prev_metric is None:
            return {"rolled_back": False, "reason": f"metric '{metric_name}' missing from one of the versions"}

        drop = prev_metric - new_metric
        if drop > max_allowed_drop:
            self.manifest["current_version"] = previous["version"]
            self._save_manifest()
            return {
                "rolled_back": True,
                "reason": f"{metric_name} dropped by {drop:.4f} (> {max_allowed_drop} threshold)",
                "reverted_to_version": previous["version"],
                "rejected_version": new_version,
            }

        self.manifest["current_version"] = new_version
        self._save_manifest()
        return {"rolled_back": False, "reason": f"{metric_name} change ({-drop:+.4f}) within tolerance", "current_version": new_version}
