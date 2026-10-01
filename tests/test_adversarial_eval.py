import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from src.adversarial_eval import (
    FeatureConstraints, adversarial_training, blackbox_search, compare_defense, evasion_report, fgsm_transfer,
    pgd_transfer, run_robustness_suite, save_report, train_surrogate,
)
from src.csp_astar_planner import CSPAStarPlanner, NetworkTopology
from src.pipeline_orchestrator import IntegratedPipeline
from src.rl_probe import compare_move_bait, run_move_bait_probe
from tests.test_pipeline_rl_state import _SettableModel, _StubAnomalyModel, _StubExplainer

D = 8
NAMES = [f"f{i}" for i in range(D)]


def _make(n_b, n_a, seed):
    rng = np.random.RandomState(seed)
    Xb = rng.randn(n_b, D)
    Xa = rng.randn(n_a, D)
    Xa[:, 0] += 3.0
    Xa[:, 1] += 2.0
    Xa[:, 2] -= 1.5
    return np.vstack([Xb, Xa]).astype("float32"), np.array([0] * n_b + [1] * n_a)


def _trainer(X, y):
    return HistGradientBoostingClassifier(max_iter=60, random_state=0).fit(X, y)


@pytest.fixture(scope="module")
def world():
    Xtr, ytr = _make(1200, 600, 0)
    Xte, yte = _make(400, 300, 1)
    cons = FeatureConstraints.from_data(NAMES, Xtr, increase_only=[])
    model = _trainer(Xtr, ytr)
    surrogate = train_surrogate(Xtr, ytr)
    return Xtr, ytr, Xte[yte == 1], cons, model, surrogate


def test_constraints_default_patterns_mark_volume_features_increase_only():
    cons = FeatureConstraints.from_data(["total_fwd_packets", "fwd_iat_mean_ms", "ratio", "duration_sec"], np.random.randn(50, 4))
    assert list(cons.increase_only) == [True, True, False, True]
    assert cons.controllable.all()


def test_controllable_subset_freezes_other_features():
    X = np.random.RandomState(0).randn(50, D)
    cons = FeatureConstraints.from_data(NAMES, X, controllable=["f0", "f1"], increase_only=[])
    adv = cons.project(X, X + 10.0, eps=1.0)
    assert np.allclose(adv[:, 2:], X[:, 2:])
    assert (np.abs(adv[:, :2] - X[:, :2]) > 0).any()


def test_projection_respects_epsilon_direction_and_bounds():
    X = np.random.RandomState(1).randn(200, 3)
    cons = FeatureConstraints.from_data(["a", "b_bytes", "c"], X, increase_only=["b_bytes"])
    adv = cons.project(X, X + np.array([100.0, -100.0, -100.0]), eps=0.5)
    assert (adv[:, 1] >= X[:, 1] - 1e-12).all()
    assert (np.abs(adv - X) <= 0.5 * cons.scale + 1e-9).all()
    assert (adv <= np.maximum(cons.upper, X) + 1e-9).all() and (adv >= np.minimum(cons.lower, X) - 1e-9).all()
    assert cons.perturbation_size(X, adv).max() <= 0.5 + 1e-9


def test_mismatched_names_rejected():
    with pytest.raises(ValueError):
        FeatureConstraints.from_data(["a"], np.zeros((3, 2)))


def test_transfer_attacks_lower_scores_and_stay_within_budget(world):
    Xtr, ytr, Xa, cons, model, surrogate = world
    for eps in (0.5, 1.0):
        for attack in (fgsm_transfer, pgd_transfer):
            adv = attack(surrogate, Xa, cons, eps)
            assert cons.perturbation_size(Xa, adv).max() <= eps + 1e-9
            assert model.predict_proba(adv.astype("float32"))[:, 1].mean() < model.predict_proba(Xa)[:, 1].mean()


def test_zero_epsilon_changes_nothing(world):
    Xtr, ytr, Xa, cons, model, surrogate = world
    assert np.allclose(fgsm_transfer(surrogate, Xa, cons, 0.0), Xa)
    adv, used = blackbox_search(lambda X: model.predict_proba(X.astype("float32"))[:, 1], Xa, cons, 0.0, queries=5)
    assert np.allclose(adv, Xa)


def test_evasion_rises_monotonically_with_budget(world):
    Xtr, ytr, Xa, cons, model, surrogate = world
    suite = run_robustness_suite(model, Xa, cons, surrogate, eps_list=(0.25, 1.0, 3.0), queries=60)
    for attack in ("fgsm_transfer", "pgd_transfer", "blackbox_search"):
        rates = [suite[str(e)][attack]["evasion_rate"] for e in (0.25, 1.0, 3.0)]
        assert rates == sorted(rates)
    assert suite["3.0"]["pgd_transfer"]["evasion_rate"] > 0.9
    assert suite["0.25"]["pgd_transfer"]["evasion_rate"] < 0.5
    assert suite["1.0"]["blackbox_search"]["queries_used"] > 0


def test_blackbox_only_uses_the_query_budget_and_never_worsens_scores(world):
    Xtr, ytr, Xa, cons, model, surrogate = world
    score = lambda X: model.predict_proba(X.astype("float32"))[:, 1]
    adv, used = blackbox_search(score, Xa, cons, 1.0, queries=25, seed=3)
    assert used <= 25
    assert (score(adv) <= score(Xa) + 1e-6).all()


def test_defense_in_depth_counts_escalated_and_anomalous_evasions(world):
    Xtr, ytr, Xa, cons, model, surrogate = world
    adv = pgd_transfer(surrogate, Xa, cons, 1.0)

    class AllAnomalous:
        def flag(self, X):
            return np.ones(len(X), dtype=int)

    plain = evasion_report(model, Xa, adv, cons)
    covered = evasion_report(model, Xa, adv, cons, anomaly_model=AllAnomalous())
    assert plain["evasion_rate"] == covered["evasion_rate"] > 0
    assert covered["evaded_but_escalated_or_anomalous"] == 1.0 and covered["residual_undetected_rate"] == 0.0
    assert plain["residual_undetected_rate"] == pytest.approx(plain["evasion_rate"])
    banded = evasion_report(model, Xa, adv, cons, hitl_band=(0.0, 0.5))
    assert banded["evaded_but_escalated_or_anomalous"] == 1.0


def test_report_with_no_evasions_is_well_formed(world):
    Xtr, ytr, Xa, cons, model, surrogate = world
    report = evasion_report(model, Xa, Xa.astype("float64"), cons)
    assert report["evasion_rate"] == 0.0 and report["evaded_but_escalated_or_anomalous"] is None


def test_adversarial_training_improves_robustness_without_hurting_clean_recall(world):
    Xtr, ytr, Xa, cons, model, surrogate = world
    result = compare_defense(_trainer, Xtr, ytr, Xa, cons, surrogate, eps_list=(0.5,))["0.5"]
    base, hard = result["baseline"], result["adversarially_trained"]
    assert hard["worst_recall_after_attack"] > base["worst_recall_after_attack"] + 0.05
    assert hard["recall_clean"] >= base["recall_clean"] - 0.02


def test_adversarial_training_augments_only_attack_rows(world):
    Xtr, ytr, Xa, cons, model, surrogate = world
    seen = {}

    def spy(X, y):
        seen["n"], seen["pos"] = len(X), int(np.sum(y))
        return _trainer(X, y)

    adversarial_training(spy, Xtr, ytr, cons, surrogate, eps=0.5, model_for_search=model, queries=10)
    n_attack = int(ytr.sum())
    assert seen["n"] == len(Xtr) + 3 * n_attack and seen["pos"] == n_attack * 4


def test_save_report_writes_json(tmp_path, world):
    Xtr, ytr, Xa, cons, model, surrogate = world
    suite = run_robustness_suite(model, Xa[:30], cons, surrogate, eps_list=(0.5,), queries=5)
    save_report(suite, tmp_path / "r.json")
    assert (tmp_path / "r.json").read_text().startswith("{")


class _HeatFollower:
    action_dim = 5

    def act_greedy(self, state):
        heat = state[5:10]
        return int(np.argmax(heat)) if heat.max() > 0 else 0


def _bait_pipeline(cooldown, reserve):
    model = _SettableModel()
    model.confidence = 0.95
    return IntegratedPipeline(
        ensemble_model=model, anomaly_model=_StubAnomalyModel(), explainer=_StubExplainer(),
        csp_planner=CSPAStarPlanner(NetworkTopology(n_zones=5, seed=3)), rl_agent=_HeatFollower(),
        hitl_policy={"t_low": 0.3, "t_high": 0.9}, feature_names=["f0", "f1"],
        min_flows_between_moves=cooldown, min_budget_to_move=reserve,
    )


def test_move_bait_drains_budget_without_guards_and_guards_limit_it():
    row = np.zeros(2, dtype="float32")
    results = compare_move_bait(_bait_pipeline, row, cooldowns=(0, 20), reserves=(0.0, 0.5), n_flows=150)
    unguarded = results["cooldown=0,reserve=0.0"]
    cooled = results["cooldown=20,reserve=0.0"]
    reserved = results["cooldown=0,reserve=0.5"]
    assert unguarded["moves"] > cooled["moves"] * 2
    assert cooled["moves"] <= 150 // 20 + 1
    assert cooled["moves_refused_by_guard"] > 0
    assert reserved["min_resource_budget"] >= 0.5 - 0.11
    assert unguarded["min_resource_budget"] < reserved["min_resource_budget"]


def test_probe_reports_expected_fields():
    out = run_move_bait_probe(_bait_pipeline(0, 0.0), np.zeros(2, dtype="float32"), n_flows=20)
    assert {"flows", "moves", "moves_per_100_flows", "min_resource_budget", "moves_refused_by_guard"} <= set(out)
    assert out["moves_per_100_flows"] == pytest.approx(100.0 * out["moves"] / 20)


def test_cli_runs_on_pickled_model_and_npz(tmp_path):
    import json
    import pickle

    from src.adversarial_eval import main

    Xtr, ytr = _make(600, 300, 0)
    Xte, yte = _make(200, 150, 1)
    model = _trainer(Xtr, ytr)
    with open(tmp_path / "m.pkl", "wb") as f:
        pickle.dump(model, f)
    (tmp_path / "names.txt").write_text("\n".join(NAMES) + "\n")
    np.savez(tmp_path / "d.npz", X_train=Xtr, y_train=ytr, X_test=Xte, y_test=yte)
    (tmp_path / "t.json").write_text(json.dumps({"t_low": 0.2, "t_high": 0.6}))
    main(["--model", str(tmp_path / "m.pkl"), "--features", str(tmp_path / "names.txt"), "--npz", str(tmp_path / "d.npz"),
          "--thresholds", str(tmp_path / "t.json"), "--controllable", "f0,f1,f2", "--eps", "0.5", "1.0",
          "--queries", "20", "--out", str(tmp_path / "out.json")])
    report = json.loads((tmp_path / "out.json").read_text())
    assert set(report["robustness"]) == {"0.5", "1.0"}
    assert report["controllable"] == ["f0", "f1", "f2"]
