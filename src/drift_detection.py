"""
Adaptive Deception Mesh — Drift Detection (Phase 3)

Statistical monitoring of feature distributions over time, using
Population Stability Index (PSI) — a standard, interpretable drift metric
(common thresholds: <0.1 = no significant shift, 0.1-0.25 = moderate
shift worth watching, >0.25 = significant shift, retraining likely
needed). This is what should trigger retraining rather than blindly
continuous-learning, per the earlier architecture discussion.
"""

import numpy as np


def _psi_for_feature(baseline: np.ndarray, current: np.ndarray, n_bins: int = 10, correct_bias: bool = False) -> float:
    """PSI for a single feature. Bins are defined by the BASELINE distribution's
    quantiles, then both baseline and current are binned against those same edges."""
    baseline = baseline[~np.isnan(baseline)]
    current = current[~np.isnan(current)]

    quantiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.unique(np.percentile(baseline, quantiles))
    if len(bin_edges) < 3:
        return 0.0  # degenerate feature (near-constant) — treat as no meaningful drift signal

    baseline_counts, _ = np.histogram(baseline, bins=bin_edges)
    current_counts, _ = np.histogram(current, bins=bin_edges)

    baseline_pct = baseline_counts / max(len(baseline), 1)
    current_pct = current_counts / max(len(current), 1)

    # Avoid log(0) / div-by-zero with a small epsilon
    eps = 1e-4
    baseline_pct = np.where(baseline_pct == 0, eps, baseline_pct)
    current_pct = np.where(current_pct == 0, eps, current_pct)

    psi = float(np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct)))
    if correct_bias:
        n_used_bins = len(bin_edges) - 1
        expected_noise = (n_used_bins - 1) * (1.0 / max(len(baseline), 1) + 1.0 / max(len(current), 1))
        psi = max(0.0, psi - expected_noise)
    return psi


class DriftDetector:
    def __init__(self, baseline_X: np.ndarray, feature_names: list = None,
                 warning_threshold: float = 0.1, critical_threshold: float = 0.25,
                 correct_small_sample_bias: bool = True, min_samples: int = 200):
        self.baseline_X = baseline_X
        self.feature_names = feature_names or [f"feature_{i}" for i in range(baseline_X.shape[1])]
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.correct_small_sample_bias = correct_small_sample_bias
        self.min_samples = min_samples

    def check(self, current_X: np.ndarray) -> dict:
        """Returns per-feature PSI scores plus an overall drift verdict."""
        n_features = self.baseline_X.shape[1]
        if len(current_X) < self.min_samples:
            return {
                "verdict": "INSUFFICIENT_DATA", "max_psi": 0.0, "n_features_critical": 0,
                "n_features_warning": 0, "per_feature_psi": {}, "n_samples": int(len(current_X)),
            }
        psi_scores = {}
        for i in range(n_features):
            name = self.feature_names[i]
            psi_scores[name] = _psi_for_feature(
                self.baseline_X[:, i], current_X[:, i], correct_bias=self.correct_small_sample_bias,
            )

        max_psi = max(psi_scores.values()) if psi_scores else 0.0
        n_critical = sum(1 for v in psi_scores.values() if v > self.critical_threshold)
        n_warning = sum(1 for v in psi_scores.values() if self.warning_threshold < v <= self.critical_threshold)

        if max_psi > self.critical_threshold:
            verdict = "CRITICAL_DRIFT_RETRAIN_RECOMMENDED"
        elif max_psi > self.warning_threshold:
            verdict = "MODERATE_DRIFT_MONITOR"
        else:
            verdict = "STABLE"

        return {
            "verdict": verdict,
            "max_psi": max_psi,
            "n_features_critical": n_critical,
            "n_features_warning": n_warning,
            "per_feature_psi": psi_scores,
        }
