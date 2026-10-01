"""
Adaptive Deception Mesh — Anomaly Module (Phase 2, Step 8)

Isolation Forest for scaled-down, unknown-pattern ("zero-day-adjacent")
flagging — per the earlier decision: NOT full zero-day detection, just a
secondary signal for traffic that doesn't match known patterns. Output is
routed to HITL for human triage, never used for autonomous action.

Trained UNSUPERVISED on the same feature set as the classifier, but only on
BENIGN traffic — Isolation Forest learns what "normal" looks like, then
flags anything that isolates easily (i.e., looks statistically unusual)
regardless of whether it matches a known attack signature.
"""

import numpy as np
from sklearn.ensemble import IsolationForest


class AnomalyModule:
    def __init__(self, contamination: float = 0.05, random_state: int = 42, n_estimators: int = 100):
        """
        contamination: expected proportion of anomalies in the training
        data. Since we train ONLY on benign traffic, this should be small —
        it represents the assumed noise/mislabeling rate in the benign
        set, not the real-world attack rate.
        """
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=n_estimators,
            n_jobs=1,
        )
        self.is_fitted_ = False

    def fit(self, X_benign: np.ndarray):
        """Fit on benign-only traffic — this is what defines 'normal' for the model."""
        self.model.fit(X_benign)
        self.is_fitted_ = True
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """
        Lower (more negative) score = more anomalous. Useful for the HITL
        gateway to rank/prioritize flagged traffic rather than treating
        all flags as equally urgent.
        """
        return self.model.decision_function(X)

    # -----------------------------------------------------------------
    # Recalibration against real/unknown-pattern traffic (improvement 4)
    # -----------------------------------------------------------------
    def recalibrate(
        self, X_reference: np.ndarray, y_reference: np.ndarray = None,
        target_flag_rate: float = None, refit_contamination: bool = True,
    ):
        """
        Adjusts the module's operating threshold using a sample of real
        (or semi-labeled) traffic collected after initial training —
        e.g. from the planned live honeypot / red-team exercise — rather
        than the benign-only synthetic data it was originally fit on.

        This is a THRESHOLD recalibration, not a refit of the underlying
        trees: the Isolation Forest's structure still reflects whatever it
        learned as "normal" during .fit(), but the decision boundary
        (which anomaly_score cutoff counts as "flagged") gets tuned to
        match the actual flag rate observed on reference traffic, which is
        the piece most likely to drift once the module sees real-world
        data instead of a synthetic benign set.

        Two supported modes:

        1. y_reference provided (semi-labeled reference traffic, e.g. from
           a red-team exercise where ground truth is known): picks the
           anomaly_score threshold that best separates the known-anomalous
           rows from the known-normal rows (maximizes Youden's J
           statistic, tpr - fpr).

        2. target_flag_rate provided instead (no labels — just a desired
           operating point, e.g. "flag the most anomalous 3% of live
           traffic"): sets the threshold to the corresponding percentile
           of observed anomaly scores on X_reference.

        If refit_contamination is True and y_reference is given, also
        updates self.model's contamination parameter to match the
        reference data's actual anomaly rate, so a subsequent full refit
        (if one is ever run) starts from a better prior.

        Sets self.threshold_, which .flag() uses in place of the
        Isolation Forest's default -1/1 boundary once recalibrated.
        """
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before recalibrate().")
        if y_reference is None and target_flag_rate is None:
            raise ValueError("Provide either y_reference or target_flag_rate.")

        scores = self.anomaly_score(X_reference)

        if y_reference is not None:
            y_reference = np.asarray(y_reference)
            thresholds = np.unique(scores)
            best_j, best_threshold = -np.inf, np.median(scores)
            for t in thresholds:
                pred = (scores <= t).astype("int8")
                tp = np.sum((pred == 1) & (y_reference == 1))
                fn = np.sum((pred == 0) & (y_reference == 1))
                fp = np.sum((pred == 1) & (y_reference == 0))
                tn = np.sum((pred == 0) & (y_reference == 0))
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                j = tpr - fpr
                if j > best_j:
                    best_j, best_threshold = j, t
            self.threshold_ = float(best_threshold)

            if refit_contamination:
                self.model.set_params(contamination=float(np.clip(y_reference.mean(), 1e-4, 0.5)))
        else:
            self.threshold_ = float(np.percentile(scores, target_flag_rate * 100))

        return self

    def flag(self, X: np.ndarray) -> np.ndarray:
        """
        Returns 1 for flagged (anomalous / unknown-pattern) traffic, 0
        otherwise. Uses the recalibrated threshold_ (set via
        recalibrate()) when available; otherwise falls back to the
        Isolation Forest's native -1/1 decision boundary.
        """
        if hasattr(self, "threshold_"):
            return (self.anomaly_score(X) <= self.threshold_).astype("int8")
        raw = self.model.predict(X)  # -1 = anomaly, 1 = normal
        return (raw == -1).astype("int8")


if __name__ == "__main__":
    import pickle
    from sklearn.model_selection import train_test_split
    from pathlib import Path

    PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

    print("=== Training anomaly module on UNSW-NB15 (benign traffic only) ===")
    X = np.load(PROCESSED_DIR / "unsw_X.npy")
    y = np.load(PROCESSED_DIR / "unsw_y.npy")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    del X, y

    X_train_benign = X_train[y_train == 0]
    print(f"Training on {X_train_benign.shape[0]:,} benign samples")

    anomaly_model = AnomalyModule(contamination=0.05)
    anomaly_model.fit(X_train_benign)

    flags = anomaly_model.flag(X_test)
    print(f"\nFlag rate on held-out test set: {flags.mean():.4f}")
    print(f"Flag rate on ACTUAL benign test traffic: {flags[y_test == 0].mean():.4f}")
    print(f"Flag rate on ACTUAL attack test traffic: {flags[y_test == 1].mean():.4f}")
    print("(higher flag rate on attack traffic than benign traffic confirms the module")
    print(" is picking up a real signal, not just noise)")

    with open(PROCESSED_DIR / "unsw_anomaly_model.pkl", "wb") as f:
        pickle.dump(anomaly_model, f)
    print("\nSaved: unsw_anomaly_model.pkl")
