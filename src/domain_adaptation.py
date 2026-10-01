"""
Adaptive Deception Mesh — Domain Adaptation for Cross-Dataset Generalization
(Improvement 1, post-Phase 3)

Context: cross_dataset_findings.txt documented that a model trained on one
of {UNSW-NB15, CIC-IDS2018} generalizes worse than random to the other
(ROC-AUC well below 0.5 in both directions), because several common
features have OPPOSITE relationships to the attack label across the two
datasets (e.g. total_fwd_packets is lower for attacks in UNSW-NB15 but
higher for attacks in CIC-IDS2018).

That is a genuine distribution-shift problem, not something per-feature
rescaling alone can fix — if the sign of the relationship between a
feature and the label flips between domains, no monotonic transform of
that feature will make the two domains agree. So this module does two
things:

1. Per-source standardization (z-score each dataset independently before
   merging) — removes scale/location shift so the two domains sit in a
   comparable numeric range. Necessary but not sufficient on its own.

2. CORAL (CORrelation ALignment) — a lightweight domain-adaptation
   technique (Sun & Saenko, 2016) that re-colors the source domain's
   feature covariance to match the target domain's covariance, aligning
   second-order feature *relationships* (not just marginal scale) between
   domains. This is what actually addresses inverted feature-label
   relationships: CORAL doesn't know about labels, but by matching how
   features co-vary across domains it pulls the two distributions into a
   shared representation before the classifier ever sees a label.

Usage is intentionally explicit about the limitation: CORAL aligns
*feature* distributions, not label semantics. If the underlying attack
taxonomies are genuinely disjoint concepts (a low-volume probe vs. a
high-volume flood), no unsupervised alignment fully closes that gap —
this is a mitigation, not a guarantee, which is why real/live traffic
(Phases 8-11) remains part of the plan rather than a fallback.

CONFIRMED ON REAL DATA (see results/cross_dataset_findings.txt): a
single-feature synthetic worst-case test initially suggested CORAL
provides zero benefit for this dataset pair. Retraining on the actual
UNSW-NB15/CIC-IDS2018 data (properly held-out, zero-label-exposure
evaluation) showed that was too pessimistic — CORAL moved cross-dataset
ROC-AUC from worse-than-random (0.41, 0.27) to meaningfully-better-than-
random (0.64, 0.58). Real multi-feature data apparently has enough
non-inverted signal for CORAL to exploit, even though full generalization
(matching same-domain ~99% ROC-AUC) remains out of reach.
"""

import numpy as np


class PerSourceStandardizer:
    """Fits independent mean/std per source domain, transforms to z-scores."""

    def __init__(self):
        self.stats_ = {}

    def fit(self, X: np.ndarray, source: str):
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < 1e-8] = 1.0
        self.stats_[source] = (mean, std)
        return self

    def transform(self, X: np.ndarray, source: str) -> np.ndarray:
        if source not in self.stats_:
            raise ValueError(f"No fitted stats for source '{source}'. Call fit() first.")
        mean, std = self.stats_[source]
        return (X - mean) / std

    def fit_transform(self, X: np.ndarray, source: str) -> np.ndarray:
        return self.fit(X, source).transform(X, source)


def _regularized_covariance(X: np.ndarray, eps: float = 1e-5, max_samples: int = 200_000) -> np.ndarray:
    """
    Covariance is a statistical estimate — it doesn't need every row to be
    accurate, and np.cov() internally upcasts to float64, which can
    exhaust memory on large datasets (e.g. millions of rows) even though
    the final covariance matrix itself is tiny. Subsampling avoids that
    without meaningfully changing the estimate.
    """
    if X.shape[0] > max_samples:
        idx = np.random.RandomState(42).choice(X.shape[0], max_samples, replace=False)
        X = X[idx]
    d = X.shape[1]
    cov = np.cov(X, rowvar=False) + eps * np.eye(d)
    return cov


def _matrix_sqrt_inv(cov: np.ndarray) -> np.ndarray:
    """Symmetric matrix inverse square root via eigendecomposition."""
    eigval, eigvec = np.linalg.eigh(cov)
    eigval = np.clip(eigval, 1e-8, None)
    return eigvec @ np.diag(eigval ** -0.5) @ eigvec.T


def _matrix_sqrt(cov: np.ndarray) -> np.ndarray:
    eigval, eigvec = np.linalg.eigh(cov)
    eigval = np.clip(eigval, 0, None)
    return eigvec @ np.diag(eigval ** 0.5) @ eigvec.T


def coral_align(X_source: np.ndarray, X_target: np.ndarray) -> np.ndarray:
    """
    Re-colors X_source so its feature covariance matches X_target's.

    Both inputs should already be per-source standardized (zero mean, unit
    variance per feature) so this step focuses purely on cross-feature
    correlation structure rather than redoing scale alignment.

    Returns X_source transformed into the target's correlation structure.
    Whitens the source (removes its own correlation structure), then
    re-colors with the target's correlation structure — standard CORAL.

    NOTE: this recomputes both covariances from whatever arrays are
    passed in. For a proper held-out evaluation (fit alignment on
    TRAINING data only, then apply the SAME fitted transform to unseen
    TEST data), use CoralAligner instead — calling this function
    directly on test data would refit the alignment on the test set
    itself, which is a data-leakage risk in an evaluation pipeline.
    """
    cov_s = _regularized_covariance(X_source)
    cov_t = _regularized_covariance(X_target)

    whiten = _matrix_sqrt_inv(cov_s)
    recolor = _matrix_sqrt(cov_t)

    X_whitened = X_source @ whiten
    X_aligned = X_whitened @ recolor
    return X_aligned.astype(X_source.dtype)


class CoralAligner:
    """
    Stateful CORAL alignment: fit the whitening/recoloring transform on
    TRAINING data only, then apply that SAME fixed transform to new
    (e.g. held-out test) data — unlike calling coral_align() directly,
    which recomputes covariance from whatever you pass it and would
    silently leak test-set statistics into the alignment if used for
    evaluation.
    """

    def __init__(self):
        self.whiten_ = None
        self.recolor_ = None
        self.dtype_ = None

    def fit(self, X_source_train: np.ndarray, X_target_train: np.ndarray) -> "CoralAligner":
        cov_s = _regularized_covariance(X_source_train)
        cov_t = _regularized_covariance(X_target_train)
        self.whiten_ = _matrix_sqrt_inv(cov_s)
        self.recolor_ = _matrix_sqrt(cov_t)
        self.dtype_ = X_source_train.dtype
        return self

    def transform(self, X_source_new: np.ndarray) -> np.ndarray:
        if self.whiten_ is None:
            raise RuntimeError("Call fit() before transform().")
        return (X_source_new @ self.whiten_ @ self.recolor_).astype(self.dtype_)

    def fit_transform(self, X_source_train: np.ndarray, X_target_train: np.ndarray) -> np.ndarray:
        return self.fit(X_source_train, X_target_train).transform(X_source_train)


def build_harmonized_training_set(
    X_unsw: np.ndarray, y_unsw: np.ndarray,
    X_cic: np.ndarray, y_cic: np.ndarray,
    align_direction: str = "unsw_to_cic",
):
    """
    Produces a merged, domain-adapted training set from both datasets'
    common-feature matrices (as built by common_features.py).

    align_direction:
      "unsw_to_cic" -> UNSW-NB15 is re-colored to match CIC-IDS2018's
                        covariance structure (use when the deployment/
                        target traffic looks more CIC-like)
      "cic_to_unsw" -> the reverse
      "mutual"      -> both datasets are whitened to a shared identity
                        covariance (no single dataset dominates the
                        target structure)

    Returns (X_merged, y_merged, standardizer) — standardizer must be
    reused (via .transform(X, source=...)) on any new data from either
    source before feeding it to a model trained on X_merged.
    """
    standardizer = PerSourceStandardizer()
    X_unsw_std = standardizer.fit_transform(X_unsw, source="unsw")
    X_cic_std = standardizer.fit_transform(X_cic, source="cic")

    if align_direction == "unsw_to_cic":
        X_unsw_aligned = coral_align(X_unsw_std, X_cic_std)
        X_cic_aligned = X_cic_std
    elif align_direction == "cic_to_unsw":
        X_cic_aligned = coral_align(X_cic_std, X_unsw_std)
        X_unsw_aligned = X_unsw_std
    elif align_direction == "mutual":
        identity_target = np.eye(X_unsw_std.shape[1])

        def _whiten_to_identity(X):
            cov = _regularized_covariance(X)
            return X @ _matrix_sqrt_inv(cov)

        X_unsw_aligned = _whiten_to_identity(X_unsw_std)
        X_cic_aligned = _whiten_to_identity(X_cic_std)
    else:
        raise ValueError(f"Unknown align_direction: {align_direction}")

    X_merged = np.vstack([X_unsw_aligned, X_cic_aligned]).astype("float32")
    y_merged = np.concatenate([y_unsw, y_cic]).astype("int8")
    return X_merged, y_merged, standardizer
