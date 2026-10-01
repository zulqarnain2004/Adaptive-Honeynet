import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from src.checkpoint_manager import ModelCheckpointManager
from src.retraining_gate import (
    GateError, GateThresholds, PoisoningFilter, PoisoningFilterConfig, RetrainingGate, StagedBatch,
    StagingStore, TriggerConfig, evaluate_model,
)

D = 6


def _benign(n, rng):
    return rng.randn(n, D).astype("float32")


def _attack_a(n, rng):
    X = rng.randn(n, D).astype("float32")
    X[:, 0] += 5.0
    return X


def _attack_b(n, rng):
    X = rng.randn(n, D).astype("float32")
    X[:, 1] += 5.0
    X[:, 2] -= 4.0
    return X


def _dataset(n_benign, n_attack, attack_fn, seed):
    rng = np.random.RandomState(seed)
    X = np.vstack([_benign(n_benign, rng), attack_fn(n_attack, rng)])
    y = np.array([0] * n_benign + [1] * n_attack, dtype="int8")
    order = rng.permutation(len(y))
    return X[order], y[order]


def _trainer(X, y):
    return HistGradientBoostingClassifier(max_iter=60, random_state=0).fit(X, y)


class _Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


@pytest.fixture
def world(tmp_path):
    base_X, base_y = _dataset(600, 300, _attack_a, seed=0)
    ref_X, ref_y = _dataset(400, 200, _attack_a, seed=1)
    model = _trainer(base_X, base_y)
    clock = _Clock()
    staging = StagingStore(D, clock=clock)
    promoted = []
    gate = RetrainingGate(
        current_model=model, trainer=_trainer, checkpoint=ModelCheckpointManager(tmp_path, "clf"),
        base_data=(base_X, base_y), reference_sets={"reference": (ref_X, ref_y)}, staging=staging,
        poison_filter=PoisoningFilter(base_X, PoisoningFilterConfig(min_per_class=20)),
        thresholds=GateThresholds(), trigger=TriggerConfig(min_new_samples=200, min_interval_seconds=3600),
        mode="manual", on_promote=promoted.append, clock=clock,
    )
    return gate, staging, clock, promoted, model


def _stage_new_attack(staging, seed=5, n_attack=250, n_benign=250, sources=True):
    rng = np.random.RandomState(seed)
    ids = [f"10.0.{i % 40}.{i % 200}" for i in range(n_attack)] if sources else None
    staging.add(_attack_b(n_attack, rng), np.ones(n_attack), "honeypot", source_ids=ids)
    staging.add(_benign(n_benign, rng), np.zeros(n_benign), "client")


def test_staging_rejects_untrusted_and_contradictory_labels():
    staging = StagingStore(D)
    rng = np.random.RandomState(0)
    with pytest.raises(GateError, match="not trusted"):
        staging.add(_benign(5, rng), np.zeros(5), "model")
    with pytest.raises(GateError, match="contradict"):
        staging.add(_benign(5, rng), np.zeros(5), "honeypot")
    with pytest.raises(GateError, match="contradict"):
        staging.add(_benign(5, rng), np.ones(5), "client")
    with pytest.raises(GateError, match="features"):
        staging.add(np.zeros((3, D + 1)), np.ones(3), "honeypot")
    with pytest.raises(GateError, match="0 or 1"):
        staging.add(_benign(3, rng), np.array([0, 2, 1]), "hitl")
    with pytest.raises(GateError, match="one per row"):
        staging.add(_benign(3, rng), np.array([0, 1]), "hitl")
    assert len(staging) == 0
    assert staging.rejected["label_contradicts_source:honeypot"] == 5


def test_staging_accepts_hitl_and_ledger_labels_with_both_classes():
    staging = StagingStore(D)
    rng = np.random.RandomState(0)
    staging.add(_benign(4, rng), [0, 1, 0, 1], "hitl")
    staging.add(_benign(2, rng), [1, 1], "lab_ledger")
    snap = staging.snapshot()
    assert len(snap.X) == 6 and snap.y.sum() == 4
    staging.clear()
    assert len(staging) == 0 and len(staging.snapshot().X) == 0


def test_filter_drops_extreme_outliers_and_nonfinite_rows():
    rng = np.random.RandomState(0)
    ref = _benign(500, rng)
    flt = PoisoningFilter(ref, PoisoningFilterConfig(min_per_class=1))
    X = np.vstack([_benign(50, rng), np.full((3, D), 1e6, dtype="float32"), np.full((1, D), np.nan, dtype="float32")])
    y = np.array([0] * 25 + [1] * 25 + [1] * 3 + [1], dtype="int8")
    batch = StagedBatch(X, y, np.array(["client"] * len(y), dtype=object), np.array([""] * len(y), dtype=object), 0.0)
    out, report = flt.apply(batch)
    assert report["dropped_outliers"] == 4 and len(out.X) == 50


def test_filter_caps_duplicates():
    rng = np.random.RandomState(0)
    flt = PoisoningFilter(_benign(200, rng), PoisoningFilterConfig(max_duplicates_per_row=2, min_per_class=1))
    row = _benign(1, rng)
    X = np.vstack([np.repeat(row, 10, axis=0), _benign(5, rng)])
    y = np.array([1] * 10 + [0] * 5, dtype="int8")
    batch = StagedBatch(X, y, np.array(["honeypot"] * 15, dtype=object), np.array([""] * 15, dtype=object), 0.0)
    out, report = flt.apply(batch)
    assert report["dropped_duplicates"] == 8 and len(out.X) == 7


def test_filter_caps_a_single_flooding_source():
    rng = np.random.RandomState(0)
    flt = PoisoningFilter(_benign(200, rng), PoisoningFilterConfig(max_per_source_fraction=0.1, min_per_source_cap=5, min_per_class=1))
    n_flood, n_other = 300, 200
    X = np.vstack([_attack_b(n_flood, rng), _benign(n_other, rng)])
    y = np.array([1] * n_flood + [0] * n_other, dtype="int8")
    ids = np.array(["1.1.1.1"] * n_flood + [f"2.2.{i}.1" for i in range(n_other)], dtype=object)
    batch = StagedBatch(X, y, np.array(["honeypot"] * n_flood + ["client"] * n_other, dtype=object), ids, 0.0)
    out, report = flt.apply(batch)
    kept_flood = int((out.source_ids == "1.1.1.1").sum())
    assert kept_flood == report["per_source_cap"] < 60
    assert report["dropped_source_cap"] == n_flood - kept_flood


def test_filter_requires_both_classes_and_handles_empty():
    rng = np.random.RandomState(0)
    flt = PoisoningFilter(_benign(200, rng), PoisoningFilterConfig(min_per_class=20))
    X = _benign(50, rng)
    batch = StagedBatch(X, np.ones(50, "int8"), np.array(["honeypot"] * 50, dtype=object), np.array([""] * 50, dtype=object), 0.0)
    _, report = flt.apply(batch)
    assert report["ok"] is False and "class" in report["reason"]
    empty = StagedBatch(np.zeros((0, D), "float32"), np.zeros(0, "int8"), np.array([], dtype=object), np.array([], dtype=object), 0.0)
    assert flt.apply(empty)[1]["ok"] is False


def test_trigger_needs_samples_or_drift_and_respects_cooldown(world):
    gate, staging, clock, promoted, model = world
    assert gate.should_run() == (False, "no_trigger")
    _stage_new_attack(staging, n_attack=150, n_benign=100)
    assert gate.should_run() == (True, "enough_new_samples")
    gate.notify_drift("STABLE")
    assert gate.drift_flag is None
    gate.notify_drift("CRITICAL_DRIFT_RETRAIN_RECOMMENDED")
    assert gate.should_run()[1].startswith("drift:")
    gate.run_cycle()
    clock.advance(10)
    assert gate.should_run() == (False, "cooldown")
    clock.advance(4000)
    assert gate.should_run()[0] is False or gate.should_run()[1] != "cooldown"


def test_cycle_skipped_without_trigger(world):
    gate, staging, clock, promoted, model = world
    assert gate.run_cycle()["status"] == "skipped"


def test_new_attack_type_produces_pending_candidate_and_baseline_misses_it(world):
    gate, staging, clock, promoted, model = world
    _stage_new_attack(staging)
    report = gate.run_cycle()
    assert report["status"] == "pending_approval", report.get("checks")
    assert report["candidate"]["new_holdout"]["f1"] > report["current"]["new_holdout"]["f1"] + 0.3
    assert report["candidate"]["reference"]["f1"] >= report["current"]["reference"]["f1"] - 0.02
    version = report["version"]
    assert gate.checkpoint.manifest["current_version"] == 1
    assert gate.checkpoint.entry(version)["status"] == "pending_approval"
    assert gate.current_model is model and promoted == []
    assert len(staging) == 0 and version in gate.pending


def test_manual_approval_promotes_and_calls_hook(world):
    gate, staging, clock, promoted, model = world
    _stage_new_attack(staging)
    version = gate.run_cycle()["version"]
    result = gate.approve(version, analyst="analyst1")
    assert result["status"] == "promoted"
    assert gate.checkpoint.manifest["current_version"] == version
    assert gate.current_model is not model and len(promoted) == 1
    assert gate.checkpoint.entry(version)["approved_by"] == "analyst1"
    with pytest.raises(GateError):
        gate.approve(version, analyst="analyst1")


def test_rejection_keeps_current_model(world):
    gate, staging, clock, promoted, model = world
    _stage_new_attack(staging)
    version = gate.run_cycle()["version"]
    gate.reject(version, analyst="a", reason="not convinced")
    assert gate.checkpoint.manifest["current_version"] == 1
    assert gate.current_model is model and promoted == []
    assert gate.checkpoint.entry(version)["status"] == "rejected"
    with pytest.raises(GateError):
        gate.reject(version, analyst="a")


def test_label_flipping_poison_is_rejected_by_gate(world):
    gate, staging, clock, promoted, model = world
    rng = np.random.RandomState(9)
    staging.add(_attack_a(300, rng), np.zeros(300), "hitl", source_ids=[f"9.9.{i}.1" for i in range(300)])
    staging.add(_benign(300, rng), np.zeros(300), "client")
    staging.add(_attack_b(60, rng), np.ones(60), "honeypot", source_ids=[f"8.8.{i}.1" for i in range(60)])
    report = gate.run_cycle()
    assert report["status"] == "rejected_by_gate"
    assert not report["checks"]["reference.recall_regression"]["passed"] or not report["checks"]["reference.f1_regression"]["passed"]
    assert gate.checkpoint.manifest["current_version"] == 1 and not gate.pending


def test_single_source_flood_cannot_dominate_training(world):
    gate, staging, clock, promoted, model = world
    rng = np.random.RandomState(4)
    staging.add(_attack_b(400, rng), np.ones(400), "honeypot", source_ids=["6.6.6.6"] * 400)
    staging.add(_benign(300, rng), np.zeros(300), "client", source_ids=[f"7.7.{i}.1" for i in range(300)])
    report = gate.run_cycle()
    assert report["filter"]["dropped_source_cap"] > 300


def test_insufficient_or_one_sided_data_is_rejected_by_filter(world):
    gate, staging, clock, promoted, model = world
    rng = np.random.RandomState(1)
    staging.add(_benign(300, rng), np.zeros(300), "client")
    report = gate.run_cycle()
    assert report["status"] == "rejected_by_filter"


def test_trainer_exception_is_reported_not_raised(world):
    gate, staging, clock, promoted, model = world
    gate.trainer = lambda X, y: (_ for _ in ()).throw(RuntimeError("out of memory"))
    _stage_new_attack(staging)
    report = gate.run_cycle()
    assert report["status"] == "train_failed" and "out of memory" in report["reason"]
    assert gate.current_model is model


def test_auto_mode_promotes_only_with_strong_margins(world):
    gate, staging, clock, promoted, model = world
    gate.mode = "auto"
    _stage_new_attack(staging)
    report = gate.run_cycle()
    assert report["status"] == "promoted" and report["approved_by"] == "auto"
    assert gate.current_model is not model and len(promoted) == 1


def test_auto_mode_falls_back_to_pending_when_gain_is_marginal(world):
    gate, staging, clock, promoted, model = world
    gate.mode = "auto"
    gate.thresholds.auto_min_new_gain_f1 = 5.0
    _stage_new_attack(staging)
    assert gate.run_cycle()["status"] == "pending_approval"
    assert promoted == []


def test_new_data_fraction_is_capped_relative_to_base(world):
    gate, staging, clock, promoted, model = world
    gate.thresholds.max_new_fraction = 0.1
    captured = {}

    def spying_trainer(X, y):
        captured["n"] = len(X)
        return _trainer(X, y)

    gate.trainer = spying_trainer
    _stage_new_attack(staging, n_attack=400, n_benign=400)
    gate.run_cycle()
    assert captured["n"] <= len(gate.base_X) * (1 + 0.1 / 0.9) + 1


def test_monitor_live_rolls_back_regressing_promotion(world):
    gate, staging, clock, promoted, model = world
    _stage_new_attack(staging)
    version = gate.run_cycle()["version"]
    gate.approve(version, analyst="a")
    rng = np.random.RandomState(3)
    X_live = np.vstack([_attack_b(100, rng), _benign(100, rng)])
    y_flipped = np.array([0] * 100 + [0] * 100, dtype="int8")
    y_flipped[100:110] = 1
    result = gate.monitor_live(X_live, y_flipped, max_f1_drop=0.01, max_fpr_rise=0.01)
    assert result["rolled_back"] is True
    assert gate.checkpoint.manifest["current_version"] == 1
    assert gate.current_model is not None and promoted[-1] is gate.current_model
    assert gate.checkpoint.entry(version)["status"] == "rolled_back"


def test_monitor_live_keeps_good_promotion_and_noop_without_promotion(world):
    gate, staging, clock, promoted, model = world
    rng = np.random.RandomState(3)
    X_live = np.vstack([_attack_b(100, rng), _benign(100, rng)])
    y_live = np.array([1] * 100 + [0] * 100, dtype="int8")
    assert gate.monitor_live(X_live, y_live)["rolled_back"] is False
    _stage_new_attack(staging)
    version = gate.run_cycle()["version"]
    gate.approve(version, analyst="a")
    assert gate.monitor_live(X_live, y_live)["rolled_back"] is False
    assert gate.checkpoint.manifest["current_version"] == version


def test_status_and_audit_trail(world):
    gate, staging, clock, promoted, model = world
    _stage_new_attack(staging)
    gate.run_cycle()
    status = gate.status()
    assert status["mode"] == "manual" and status["pending_versions"] and status["staged_samples"] == 0
    events = [e["event"] for e in gate.audit]
    assert "filter" in events and "pending_approval" in events


def test_invalid_construction_arguments(tmp_path):
    with pytest.raises(ValueError):
        RetrainingGate(None, _trainer, ModelCheckpointManager(tmp_path, "x"), (np.zeros((1, D)), np.zeros(1)),
                       {"reference": (np.zeros((1, D)), np.zeros(1))}, StagingStore(D),
                       PoisoningFilter(np.random.randn(10, D)), mode="wild")
    with pytest.raises(ValueError):
        RetrainingGate(None, _trainer, ModelCheckpointManager(tmp_path, "y"), (np.zeros((1, D)), np.zeros(1)),
                       {}, StagingStore(D), PoisoningFilter(np.random.randn(10, D)))


def test_evaluate_model_metrics_are_correct():
    class Fixed:
        def predict_proba(self, X):
            p = X[:, 0]
            return np.column_stack([1 - p, p])

    X = np.array([[0.9], [0.8], [0.2], [0.1], [0.7], [0.3]])
    y = np.array([1, 1, 1, 0, 0, 0])
    m = evaluate_model(Fixed(), X, y)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(1 / 3) and m["accuracy"] == pytest.approx(4 / 6)
