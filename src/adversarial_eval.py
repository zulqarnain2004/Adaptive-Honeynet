import json
from dataclasses import dataclass

import numpy as np

from src.numpy_mlp import NumpyMLP

INCREASE_ONLY_PATTERNS = ("packets", "bytes", "duration", "iat", "dur", "pkt", "len")


@dataclass
class FeatureConstraints:
    names: list
    controllable: np.ndarray
    increase_only: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    scale: np.ndarray

    @classmethod
    def from_data(cls, names, X, controllable=None, increase_only=None, quantile: float = 0.005):
        X = np.asarray(X, dtype="float64")
        n = X.shape[1]
        if len(names) != n:
            raise ValueError("names must match the number of columns")
        ctrl = np.ones(n, dtype=bool)
        if controllable is not None:
            ctrl = np.array([name in set(controllable) for name in names])
        if increase_only is None:
            inc = np.array([any(p in name.lower() for p in INCREASE_ONLY_PATTERNS) for name in names])
        else:
            inc = np.array([name in set(increase_only) for name in names])
        std = X.std(axis=0)
        return cls(
            names=list(names), controllable=ctrl, increase_only=inc & ctrl,
            lower=np.quantile(X, quantile, axis=0), upper=np.quantile(X, 1 - quantile, axis=0),
            scale=np.where(std > 1e-9, std, 1.0),
        )

    def project(self, X_orig: np.ndarray, X_adv: np.ndarray, eps: float) -> np.ndarray:
        delta = X_adv - X_orig
        delta = np.where(self.controllable, delta, 0.0)
        delta = np.where(self.increase_only, np.maximum(delta, 0.0), delta)
        limit = eps * self.scale
        delta = np.clip(delta, -limit, limit)
        adv = X_orig + delta
        lower = np.minimum(self.lower, X_orig)
        upper = np.maximum(self.upper, X_orig)
        return np.clip(adv, lower, upper)

    def perturbation_size(self, X_orig: np.ndarray, X_adv: np.ndarray) -> np.ndarray:
        return np.abs((X_adv - X_orig) / self.scale).max(axis=1)


def train_surrogate(X, y, seed: int = 0, epochs: int = 40, hidden=(32, 16)) -> NumpyMLP:
    surrogate = NumpyMLP(X.shape[1], hidden=hidden, seed=seed)
    surrogate.fit(X, y, epochs=epochs)
    return surrogate


def fgsm_transfer(surrogate: NumpyMLP, X: np.ndarray, constraints: FeatureConstraints, eps: float) -> np.ndarray:
    X = np.asarray(X, dtype="float64")
    grad = surrogate.input_gradient(X)
    adv = X - eps * constraints.scale * np.sign(grad)
    return constraints.project(X, adv, eps)


def pgd_transfer(surrogate: NumpyMLP, X: np.ndarray, constraints: FeatureConstraints, eps: float,
                 steps: int = 10, alpha_fraction: float = 0.25) -> np.ndarray:
    X = np.asarray(X, dtype="float64")
    adv = X.copy()
    for _ in range(steps):
        grad = surrogate.input_gradient(adv)
        adv = adv - alpha_fraction * eps * constraints.scale * np.sign(grad)
        adv = constraints.project(X, adv, eps)
    return adv


def blackbox_search(score_fn, X: np.ndarray, constraints: FeatureConstraints, eps: float, threshold: float = 0.5,
                    queries: int = 200, subset: int = 3, seed: int = 0) -> tuple:
    rng = np.random.RandomState(seed)
    X = np.asarray(X, dtype="float64")
    best = X.copy()
    best_score = np.asarray(score_fn(best), dtype="float64")
    ctrl_idx = np.where(constraints.controllable)[0]
    if len(ctrl_idx) == 0:
        return best, 0
    used = 0
    for _ in range(queries):
        active = best_score >= threshold
        if not active.any():
            break
        candidate = best.copy()
        n_active = int(active.sum())
        chosen = np.stack([rng.choice(ctrl_idx, size=min(subset, len(ctrl_idx)), replace=False) for _ in range(n_active)])
        noise = rng.uniform(-1, 1, size=chosen.shape) * eps * constraints.scale[chosen]
        rows = np.where(active)[0]
        for k in range(chosen.shape[1]):
            candidate[rows, chosen[:, k]] = best[rows, chosen[:, k]] + noise[:, k]
        candidate = constraints.project(X, candidate, eps)
        cand_score = np.asarray(score_fn(candidate), dtype="float64")
        improved = active & (cand_score < best_score)
        best[improved] = candidate[improved]
        best_score[improved] = cand_score[improved]
        used += 1
    return best, used


def _score_fn(model):
    scorer = getattr(model, "predict_proba_calibrated", None)
    if scorer is not None and hasattr(model, "calibrator_"):
        return lambda X: np.asarray(scorer(np.asarray(X, dtype="float32")))
    return lambda X: np.asarray(model.predict_proba(np.asarray(X, dtype="float32")))[:, 1]


def evasion_report(model, X_attack: np.ndarray, X_adv: np.ndarray, constraints: FeatureConstraints,
                   threshold: float = 0.5, hitl_band: tuple = None, anomaly_model=None) -> dict:
    score = _score_fn(model)
    before = score(X_attack)
    after = score(X_adv)
    detected_before = before >= threshold
    detected_after = after >= threshold
    n_detected = int(detected_before.sum())
    evaded = detected_before & ~detected_after
    report = {
        "n_attacks": int(len(X_attack)), "recall_before": float(detected_before.mean()),
        "recall_after": float(detected_after.mean()),
        "evasion_rate": float(evaded.sum() / n_detected) if n_detected else 0.0,
        "median_perturbation_in_std": float(np.median(constraints.perturbation_size(X_attack, X_adv))),
    }
    if evaded.any():
        caught_by_band = np.zeros(len(X_adv), dtype=bool)
        if hitl_band is not None:
            caught_by_band = (after >= hitl_band[0]) & (after < hitl_band[1])
        caught_by_anomaly = np.zeros(len(X_adv), dtype=bool)
        if anomaly_model is not None:
            caught_by_anomaly = np.asarray(anomaly_model.flag(np.asarray(X_adv, dtype="float32"))).astype(bool)
        covered = evaded & (caught_by_band | caught_by_anomaly)
        report["evaded_but_escalated_or_anomalous"] = float(covered.sum() / evaded.sum())
        report["residual_undetected_rate"] = float((evaded & ~covered).sum() / n_detected)
    else:
        report["evaded_but_escalated_or_anomalous"] = None
        report["residual_undetected_rate"] = 0.0
    return report


def run_robustness_suite(model, X_attack: np.ndarray, constraints: FeatureConstraints, surrogate: NumpyMLP,
                         eps_list=(0.25, 0.5, 1.0, 2.0), threshold: float = 0.5, hitl_band: tuple = None,
                         anomaly_model=None, queries: int = 150, seed: int = 0) -> dict:
    score = _score_fn(model)
    suite = {}
    for eps in eps_list:
        entry = {}
        entry["fgsm_transfer"] = evasion_report(
            model, X_attack, fgsm_transfer(surrogate, X_attack, constraints, eps), constraints, threshold, hitl_band, anomaly_model)
        entry["pgd_transfer"] = evasion_report(
            model, X_attack, pgd_transfer(surrogate, X_attack, constraints, eps), constraints, threshold, hitl_band, anomaly_model)
        adv, used = blackbox_search(score, X_attack, constraints, eps, threshold, queries=queries, seed=seed)
        entry["blackbox_search"] = evasion_report(model, X_attack, adv, constraints, threshold, hitl_band, anomaly_model)
        entry["blackbox_search"]["queries_used"] = used
        suite[str(eps)] = entry
    return suite


def adversarial_training(trainer, X, y, constraints: FeatureConstraints, surrogate: NumpyMLP, eps: float,
                         model_for_search=None, threshold: float = 0.5, queries: int = 100,
                         attack_fraction: float = 1.0, seed: int = 0):
    X = np.asarray(X, dtype="float64")
    y = np.asarray(y)
    attack_idx = np.where(y == 1)[0]
    rng = np.random.RandomState(seed)
    chosen = rng.choice(attack_idx, size=max(1, int(attack_fraction * len(attack_idx))), replace=False)
    X_att = X[chosen]
    adv_parts = [pgd_transfer(surrogate, X_att, constraints, eps), fgsm_transfer(surrogate, X_att, constraints, eps)]
    if model_for_search is not None:
        searched, _ = blackbox_search(_score_fn(model_for_search), X_att, constraints, eps, threshold, queries=queries, seed=seed)
        adv_parts.append(searched)
    X_aug = np.vstack([X.astype("float32")] + [p.astype("float32") for p in adv_parts])
    y_aug = np.concatenate([y] + [np.ones(len(X_att), dtype=y.dtype) for _ in adv_parts])
    return trainer(X_aug, y_aug)


def compare_defense(trainer, X_train, y_train, X_attack_test, constraints, surrogate, eps_list=(0.5, 1.0),
                    threshold: float = 0.5, seed: int = 0) -> dict:
    baseline = trainer(X_train, y_train)
    hardened = adversarial_training(trainer, X_train, y_train, constraints, surrogate, eps=max(eps_list),
                                    model_for_search=baseline, threshold=threshold, seed=seed)
    out = {}
    for eps in eps_list:
        row = {}
        for name, model in (("baseline", baseline), ("adversarially_trained", hardened)):
            adaptive = run_robustness_suite(model, X_attack_test, constraints, surrogate, eps_list=(eps,),
                                            threshold=threshold, queries=120, seed=seed + 1)[str(eps)]
            row[name] = {
                "recall_clean": adaptive["fgsm_transfer"]["recall_before"],
                "worst_recall_after_attack": min(a["recall_after"] for a in adaptive.values()),
                "worst_evasion_rate": max(a["evasion_rate"] for a in adaptive.values()),
            }
        out[str(eps)] = row
    return out


def save_report(report: dict, path) -> None:
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=float)


def _load_names(path) -> list:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def main(argv=None):
    import argparse
    import pickle

    parser = argparse.ArgumentParser(description="Adversarial robustness evaluation of a trained detector")
    parser.add_argument("--model", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--npz", required=True)
    parser.add_argument("--anomaly", default=None)
    parser.add_argument("--thresholds", default=None)
    parser.add_argument("--controllable", default=None)
    parser.add_argument("--eps", type=float, nargs="*", default=[0.25, 0.5, 1.0, 2.0])
    parser.add_argument("--queries", type=int, default=150)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    with open(args.model, "rb") as f:
        model = pickle.load(f)
    anomaly = None
    if args.anomaly:
        with open(args.anomaly, "rb") as f:
            anomaly = pickle.load(f)
    band = None
    if args.thresholds:
        with open(args.thresholds) as f:
            t = json.load(f)
        band = (float(t["t_low"]), float(t["t_high"]))

    names = _load_names(args.features)
    data = np.load(args.npz)
    X_train, y_train, X_test, y_test = data["X_train"], data["y_train"], data["X_test"], data["y_test"]
    controllable = args.controllable.split(",") if args.controllable else None
    constraints = FeatureConstraints.from_data(names, X_train, controllable=controllable)
    surrogate = train_surrogate(X_train, y_train)
    suite = run_robustness_suite(model, X_test[y_test == 1], constraints, surrogate, eps_list=tuple(args.eps),
                                 hitl_band=band, anomaly_model=anomaly, queries=args.queries)
    save_report({"robustness": suite, "controllable": controllable or "all features"}, args.out)
    print(json.dumps(suite, indent=2, default=float))


if __name__ == "__main__":
    main()
