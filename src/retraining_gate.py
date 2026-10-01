import hashlib
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.checkpoint_manager import ModelCheckpointManager

TRUSTED_LABEL_SOURCES = {
    "honeypot": 1,
    "client": 0,
    "lab_ledger": None,
    "hitl": None,
}


class GateError(RuntimeError):
    pass


@dataclass
class StagedBatch:
    X: np.ndarray
    y: np.ndarray
    label_sources: np.ndarray
    source_ids: np.ndarray
    ts: float


class StagingStore:
    def __init__(self, n_features: int, clock=time.time):
        self.n_features = n_features
        self.clock = clock
        self._X = []
        self._y = []
        self._sources = []
        self._ids = []
        self.rejected = Counter()

    def add(self, X: np.ndarray, y, label_source: str, source_ids=None) -> int:
        if label_source not in TRUSTED_LABEL_SOURCES:
            self.rejected[f"untrusted_label_source:{label_source}"] += len(X)
            raise GateError(f"label source {label_source!r} is not trusted; allowed: {sorted(TRUSTED_LABEL_SOURCES)}")
        X = np.asarray(X, dtype="float32")
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise GateError(f"expected (n, {self.n_features}) features, got {X.shape}")
        y = np.asarray(y, dtype="int8")
        if y.shape != (len(X),):
            raise GateError("labels must be one per row")
        if not np.isin(y, (0, 1)).all():
            raise GateError("labels must be 0 or 1")
        forced = TRUSTED_LABEL_SOURCES[label_source]
        if forced is not None and (y != forced).any():
            n_bad = int((y != forced).sum())
            self.rejected[f"label_contradicts_source:{label_source}"] += n_bad
            raise GateError(f"{n_bad} rows contradict the fixed label of source {label_source!r}")
        ids = np.array([""] * len(X), dtype=object) if source_ids is None else np.asarray(source_ids, dtype=object)
        if len(ids) != len(X):
            raise GateError("source_ids must be one per row")
        self._X.append(X)
        self._y.append(y)
        self._sources.append(np.array([label_source] * len(X), dtype=object))
        self._ids.append(ids)
        return len(X)

    def __len__(self) -> int:
        return sum(len(x) for x in self._X)

    def snapshot(self) -> StagedBatch:
        if not self._X:
            return StagedBatch(np.zeros((0, self.n_features), "float32"), np.zeros(0, "int8"),
                               np.array([], dtype=object), np.array([], dtype=object), self.clock())
        return StagedBatch(
            np.vstack(self._X), np.concatenate(self._y), np.concatenate(self._sources),
            np.concatenate(self._ids), self.clock(),
        )

    def clear(self):
        self._X, self._y, self._sources, self._ids = [], [], [], []


@dataclass
class PoisoningFilterConfig:
    max_per_source_fraction: float = 0.05
    min_per_source_cap: int = 20
    max_duplicates_per_row: int = 3
    outlier_z: float = 12.0
    min_per_class: int = 20


class PoisoningFilter:
    def __init__(self, reference_X: np.ndarray, config: PoisoningFilterConfig = None):
        self.config = config or PoisoningFilterConfig()
        reference_X = np.asarray(reference_X, dtype="float64")
        self.median = np.median(reference_X, axis=0)
        mad = np.median(np.abs(reference_X - self.median), axis=0)
        iqr = np.subtract(*np.percentile(reference_X, [75, 25], axis=0))
        self.scale = np.where(mad > 1e-9, mad * 1.4826, np.where(iqr > 1e-9, iqr / 1.349, 1.0))

    def apply(self, batch: StagedBatch):
        cfg = self.config
        n = len(batch.X)
        keep = np.ones(n, dtype=bool)
        report = {"input": n, "dropped_outliers": 0, "dropped_duplicates": 0, "dropped_source_cap": 0}
        if n == 0:
            report.update(kept=0, class_counts={0: 0, 1: 0}, ok=False, reason="no data")
            return batch, report

        z = np.abs((batch.X.astype("float64") - self.median) / self.scale)
        outlier = (z > cfg.outlier_z).any(axis=1) | ~np.isfinite(batch.X).all(axis=1)
        report["dropped_outliers"] = int(outlier.sum())
        keep &= ~outlier

        seen = Counter()
        for i in np.where(keep)[0]:
            digest = hashlib.blake2b(batch.X[i].tobytes() + bytes([int(batch.y[i])]), digest_size=8).digest()
            seen[digest] += 1
            if seen[digest] > cfg.max_duplicates_per_row:
                keep[i] = False
                report["dropped_duplicates"] += 1

        cap = max(cfg.min_per_source_cap, int(cfg.max_per_source_fraction * max(1, keep.sum())))
        per_source = Counter()
        for i in np.where(keep)[0]:
            sid = batch.source_ids[i]
            if sid == "":
                continue
            per_source[sid] += 1
            if per_source[sid] > cap:
                keep[i] = False
                report["dropped_source_cap"] += 1

        filtered = StagedBatch(batch.X[keep], batch.y[keep], batch.label_sources[keep], batch.source_ids[keep], batch.ts)
        counts = {0: int((filtered.y == 0).sum()), 1: int((filtered.y == 1).sum())}
        report["kept"] = int(keep.sum())
        report["class_counts"] = counts
        report["per_source_cap"] = cap
        report["ok"] = min(counts.values()) >= cfg.min_per_class
        report["reason"] = None if report["ok"] else f"fewer than {cfg.min_per_class} samples in a class"
        return filtered, report


def evaluate_model(model, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict:
    scorer = getattr(model, "predict_proba_calibrated", None)
    if scorer is not None and hasattr(model, "calibrator_"):
        proba = np.asarray(scorer(X))
    else:
        proba = np.asarray(model.predict_proba(X))
        if proba.ndim == 2:
            proba = proba[:, 1]
    pred = (proba >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    auc = float(roc_auc_score(y, proba)) if len(np.unique(y)) == 2 else float("nan")
    return {
        "n": int(len(y)), "accuracy": (tp + tn) / max(1, len(y)), "precision": precision, "recall": recall,
        "f1": f1, "fpr": fpr, "roc_auc": auc,
    }


@dataclass
class GateThresholds:
    min_new_gain_f1: float = 0.0
    max_old_regression_f1: float = 0.02
    max_old_regression_recall: float = 0.03
    max_fpr_increase: float = 0.01
    auto_min_new_gain_f1: float = 0.02
    auto_max_old_regression_f1: float = 0.005
    max_new_fraction: float = 0.5
    holdout_fraction: float = 0.3
    calibration_fraction: float = 0.2


@dataclass
class TriggerConfig:
    min_new_samples: int = 500
    min_interval_seconds: float = 24 * 3600.0
    drift_verdicts: tuple = ("CRITICAL_DRIFT_RETRAIN_RECOMMENDED",)


class RetrainingGate:
    def __init__(self, current_model, trainer, checkpoint: ModelCheckpointManager, base_data: tuple,
                 reference_sets: dict, staging: StagingStore, poison_filter: PoisoningFilter,
                 thresholds: GateThresholds = None, trigger: TriggerConfig = None, mode: str = "manual",
                 on_promote=None, clock=time.time, seed: int = 42):
        if mode not in ("manual", "auto"):
            raise ValueError("mode must be manual or auto")
        if not reference_sets:
            raise ValueError("at least one fixed reference set is required")
        self.current_model = current_model
        self.trainer = trainer
        self.checkpoint = checkpoint
        self.base_X, self.base_y = base_data
        self.reference_sets = reference_sets
        self.staging = staging
        self.poison_filter = poison_filter
        self.thresholds = thresholds or GateThresholds()
        self.trigger = trigger or TriggerConfig()
        self.mode = mode
        self.on_promote = on_promote
        self.clock = clock
        self.seed = seed
        self.audit = []
        self.drift_flag = None
        self.last_run_ts = None
        self.pending = {}
        self.previous_version = None
        if checkpoint.manifest["current_version"] is None:
            baseline = self._evaluate_all(current_model)
            checkpoint.save_checkpoint(current_model, self._flat(baseline), set_as_current=True)

    def _log(self, event: str, **details):
        entry = {"event": event, "ts": self.clock(), **details}
        self.audit.append(entry)
        return entry

    @staticmethod
    def _flat(all_metrics: dict) -> dict:
        flat = {}
        for name, metrics in all_metrics.items():
            for key, value in metrics.items():
                flat[f"{name}.{key}"] = value
        if "reference" in all_metrics:
            flat["f1"] = all_metrics["reference"]["f1"]
            flat["accuracy"] = all_metrics["reference"]["accuracy"]
            flat["false_positive_rate"] = all_metrics["reference"]["fpr"]
        return flat

    def _evaluate_all(self, model, extra_sets: dict = None) -> dict:
        sets = dict(self.reference_sets)
        if extra_sets:
            sets.update(extra_sets)
        return {name: evaluate_model(model, X, y) for name, (X, y) in sets.items()}

    def notify_drift(self, verdict: str):
        if verdict in self.trigger.drift_verdicts:
            self.drift_flag = verdict
            self._log("drift_flagged", verdict=verdict)

    def should_run(self) -> tuple:
        now = self.clock()
        if self.last_run_ts is not None and now - self.last_run_ts < self.trigger.min_interval_seconds:
            return False, "cooldown"
        if self.drift_flag:
            return True, f"drift:{self.drift_flag}"
        if len(self.staging) >= self.trigger.min_new_samples:
            return True, "enough_new_samples"
        return False, "no_trigger"

    def run_cycle(self, force: bool = False) -> dict:
        run, reason = (True, "forced") if force else self.should_run()
        if not run:
            return {"status": "skipped", "reason": reason}

        self.last_run_ts = self.clock()
        batch = self.staging.snapshot()
        filtered, filter_report = self.poison_filter.apply(batch)
        self._log("filter", **filter_report)
        if not filter_report["ok"]:
            return {"status": "rejected_by_filter", "reason": filter_report["reason"], "filter": filter_report}

        th = self.thresholds
        idx = np.arange(len(filtered.X))
        fit_idx, hold_idx = train_test_split(
            idx, test_size=th.holdout_fraction, stratify=filtered.y, random_state=self.seed,
        )
        fit_idx, cal_idx = train_test_split(
            fit_idx, test_size=th.calibration_fraction, stratify=filtered.y[fit_idx], random_state=self.seed,
        )
        if len(np.unique(filtered.y[hold_idx])) < 2 or len(np.unique(filtered.y[cal_idx])) < 2:
            return {"status": "rejected_by_filter", "reason": "holdout or calibration split lacks a class", "filter": filter_report}

        max_new = int(th.max_new_fraction / max(1e-9, 1 - th.max_new_fraction) * len(self.base_X))
        new_fit = fit_idx
        if len(new_fit) > max_new > 0:
            rng = np.random.RandomState(self.seed)
            new_fit = rng.choice(new_fit, size=max_new, replace=False)

        X_train = np.vstack([self.base_X, filtered.X[new_fit]])
        y_train = np.concatenate([self.base_y, filtered.y[new_fit]])
        try:
            candidate = self.trainer(X_train, y_train)
            if hasattr(candidate, "calibrate"):
                candidate.calibrate(filtered.X[cal_idx], filtered.y[cal_idx])
        except Exception as exc:
            self._log("train_failed", error=str(exc))
            return {"status": "train_failed", "reason": str(exc)}

        new_holdout = {"new_holdout": (filtered.X[hold_idx], filtered.y[hold_idx])}
        current_metrics = self._evaluate_all(self.current_model, new_holdout)
        candidate_metrics = self._evaluate_all(candidate, new_holdout)
        checks = self._gate_checks(current_metrics, candidate_metrics)
        passed = all(c["passed"] for c in checks.values())
        auto_ok = passed and all(c["passed"] for c in self._auto_checks(current_metrics, candidate_metrics).values())

        report = {
            "filter": filter_report, "current": current_metrics, "candidate": candidate_metrics,
            "checks": checks, "passed": passed,
        }
        if not passed:
            self._log("gate_failed", checks={k: v["passed"] for k, v in checks.items()})
            report.update(status="rejected_by_gate")
            return report

        version = self.checkpoint.save_checkpoint(candidate, self._flat(candidate_metrics), set_as_current=False)
        self.checkpoint.update_metadata(version, status="pending_approval")
        self.pending[version] = {"report": report, "created": self.clock()}
        self.staging.clear()
        self.drift_flag = None
        report["version"] = version

        if self.mode == "auto" and auto_ok:
            self.approve(version, analyst="auto")
            report["status"] = "promoted"
            report["approved_by"] = "auto"
        else:
            report["status"] = "pending_approval"
            self._log("pending_approval", version=version)
        return report

    def _gate_checks(self, current: dict, candidate: dict) -> dict:
        th = self.thresholds
        checks = {}
        cur_new, cand_new = current["new_holdout"], candidate["new_holdout"]
        gain = cand_new["f1"] - cur_new["f1"]
        checks["new_data_gain"] = {"passed": gain >= th.min_new_gain_f1, "value": gain, "required": th.min_new_gain_f1}
        for name in self.reference_sets:
            cur, cand = current[name], candidate[name]
            f1_drop = cur["f1"] - cand["f1"]
            rec_drop = cur["recall"] - cand["recall"]
            fpr_rise = cand["fpr"] - cur["fpr"]
            checks[f"{name}.f1_regression"] = {"passed": f1_drop <= th.max_old_regression_f1, "value": f1_drop, "allowed": th.max_old_regression_f1}
            checks[f"{name}.recall_regression"] = {"passed": rec_drop <= th.max_old_regression_recall, "value": rec_drop, "allowed": th.max_old_regression_recall}
            checks[f"{name}.fpr_increase"] = {"passed": fpr_rise <= th.max_fpr_increase, "value": fpr_rise, "allowed": th.max_fpr_increase}
        checks["new_data_fpr_increase"] = {
            "passed": cand_new["fpr"] - cur_new["fpr"] <= th.max_fpr_increase,
            "value": cand_new["fpr"] - cur_new["fpr"], "allowed": th.max_fpr_increase,
        }
        finite = all(np.isfinite([m["f1"], m["fpr"]]).all() for m in candidate.values())
        checks["finite_metrics"] = {"passed": bool(finite)}
        return checks

    def _auto_checks(self, current: dict, candidate: dict) -> dict:
        th = self.thresholds
        checks = {
            "auto_new_gain": {"passed": candidate["new_holdout"]["f1"] - current["new_holdout"]["f1"] >= th.auto_min_new_gain_f1},
        }
        for name in self.reference_sets:
            checks[f"auto_{name}_regression"] = {
                "passed": current[name]["f1"] - candidate[name]["f1"] <= th.auto_max_old_regression_f1,
            }
        return checks

    def approve(self, version: int, analyst: str) -> dict:
        if version not in self.pending:
            raise GateError(f"version {version} is not pending approval")
        model = self.checkpoint.load_version(version)
        self.previous_version = self.checkpoint.manifest["current_version"]
        self.checkpoint.set_current(version)
        self.checkpoint.update_metadata(version, status="promoted", approved_by=analyst)
        self.current_model = model
        del self.pending[version]
        if self.on_promote is not None:
            self.on_promote(model)
        self._log("promoted", version=version, analyst=analyst)
        return {"status": "promoted", "version": version, "approved_by": analyst}

    def reject(self, version: int, analyst: str, reason: str = "") -> dict:
        if version not in self.pending:
            raise GateError(f"version {version} is not pending approval")
        self.checkpoint.update_metadata(version, status="rejected", rejected_by=analyst, reason=reason)
        del self.pending[version]
        self._log("rejected", version=version, analyst=analyst, reason=reason)
        return {"status": "rejected", "version": version}

    def monitor_live(self, X_live: np.ndarray, y_live: np.ndarray, max_f1_drop: float = 0.05,
                     max_fpr_rise: float = 0.03) -> dict:
        current_version = self.checkpoint.manifest["current_version"]
        if self.previous_version is None or current_version == self.previous_version:
            return {"rolled_back": False, "reason": "no recent promotion to monitor"}
        previous = self.checkpoint.load_version(self.previous_version)
        live_now = evaluate_model(self.current_model, X_live, y_live)
        live_prev = evaluate_model(previous, X_live, y_live)
        f1_drop = live_prev["f1"] - live_now["f1"]
        fpr_rise = live_now["fpr"] - live_prev["fpr"]
        if f1_drop > max_f1_drop or fpr_rise > max_fpr_rise:
            self.checkpoint.set_current(self.previous_version)
            self.checkpoint.update_metadata(current_version, status="rolled_back")
            self.current_model = previous
            if self.on_promote is not None:
                self.on_promote(previous)
            self._log("rolled_back", from_version=current_version, to_version=self.previous_version,
                      f1_drop=f1_drop, fpr_rise=fpr_rise)
            reverted_to = self.previous_version
            self.previous_version = None
            return {"rolled_back": True, "reverted_to_version": reverted_to, "f1_drop": f1_drop, "fpr_rise": fpr_rise}
        return {"rolled_back": False, "f1_drop": f1_drop, "fpr_rise": fpr_rise}

    def status(self) -> dict:
        return {
            "mode": self.mode,
            "current_version": self.checkpoint.manifest["current_version"],
            "pending_versions": sorted(self.pending),
            "staged_samples": len(self.staging),
            "drift_flag": self.drift_flag,
            "last_run_ts": self.last_run_ts,
            "recent_audit": self.audit[-10:],
        }
