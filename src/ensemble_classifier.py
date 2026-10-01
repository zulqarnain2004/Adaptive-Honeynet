"""
Adaptive Deception Mesh — Stacked Ensemble Classifier (Phase 2, Step 6;
extended post-Phase 3 for ensemble diversity)

Base learners: XGBoost + LightGBM + RandomForest.

XGBoost and LightGBM are both tree-based (enabling SHAP's fast
TreeExplainer downstream — per the earlier explainability decision), but
they are both GRADIENT-BOOSTED trees — they build sequentially, each tree
correcting the previous ensemble's residual errors, so they tend to make
correlated mistakes on the same hard examples. RandomForest is a BAGGING
method: trees are built independently and in parallel on bootstrap
samples with random feature subsets, so its errors are less correlated
with the boosting models'. Adding it as a third base learner is the
"ensemble diversity" improvement — it's still tree-based (so
shap.TreeExplainer still applies), but its failure modes differ from
XGBoost/LightGBM's, which is what should make the stacked ensemble more
robust than XGB+LGB alone, especially on traffic patterns the boosting
models are both structurally biased against.

Meta-learner: Logistic Regression, trained on OUT-OF-FOLD base-learner
predictions (proper stacking — prevents the meta-learner from leaking
information via base learners that have already seen the training labels).

Class imbalance handled via class weights (Step 5) passed directly to each
base learner's training, not via resampling (SMOTE) — per the earlier
decision.
"""

import gc
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)
import xgboost as xgb
import lightgbm as lgb


class StackedEnsembleClassifier:
    def __init__(self, class_weights: dict = None, n_folds: int = 5, random_state: int = 42,
                 xgb_params: dict = None, lgb_params: dict = None, rf_params: dict = None):
        self.class_weights = class_weights or {}
        self.n_folds = n_folds
        self.random_state = random_state

        self.xgb_params = xgb_params or dict(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            tree_method="hist", n_jobs=1, random_state=random_state,
            eval_metric="logloss",
        )
        self.lgb_params = lgb_params or dict(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            n_jobs=1, random_state=random_state, verbose=-1,
        )
        self.rf_params = rf_params or dict(
            n_estimators=200, max_depth=12, n_jobs=1,
            random_state=random_state,
        )

        self.base_xgb_ = None
        self.base_lgb_ = None
        self.base_rf_ = None
        self.meta_learner_ = None

    def _sample_weight(self, y: np.ndarray) -> np.ndarray:
        if not self.class_weights:
            return None
        return np.array([self.class_weights.get(int(v), 1.0) for v in y], dtype="float32")

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True):
        n = len(y)
        oof_preds = np.zeros((n, 3), dtype="float32")  # [:, 0]=xgb [:, 1]=lgb [:, 2]=rf

        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)

        for fold_i, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, y_train = X[train_idx], y[train_idx]
            X_val = X[val_idx]
            sw = self._sample_weight(y_train)

            xgb_model = xgb.XGBClassifier(**self.xgb_params)
            xgb_model.fit(X_train, y_train, sample_weight=sw)
            oof_preds[val_idx, 0] = xgb_model.predict_proba(X_val)[:, 1]

            lgb_model = lgb.LGBMClassifier(**self.lgb_params)
            lgb_model.fit(X_train, y_train, sample_weight=sw)
            oof_preds[val_idx, 1] = lgb_model.predict_proba(X_val)[:, 1]

            # class_weight="balanced" mirrors the sample-weight behavior
            # used for xgb/lgb, computed from the fold's own class ratio.
            rf_class_weight = self.class_weights or "balanced"
            rf_model = RandomForestClassifier(class_weight=rf_class_weight, **self.rf_params)
            rf_model.fit(X_train, y_train)
            oof_preds[val_idx, 2] = rf_model.predict_proba(X_val)[:, 1]

            if verbose:
                print(f"  fold {fold_i+1}/{self.n_folds} done")

            del X_train, y_train, X_val, xgb_model, lgb_model, rf_model
            gc.collect()

        # Meta-learner trained on out-of-fold base predictions (no leakage)
        self.meta_learner_ = LogisticRegression(max_iter=1000)
        self.meta_learner_.fit(oof_preds, y)

        # Retrain base learners on the FULL dataset for final deployment use
        if verbose:
            print("  retraining base learners on full data...")
        sw_full = self._sample_weight(y)
        self.base_xgb_ = xgb.XGBClassifier(**self.xgb_params)
        self.base_xgb_.fit(X, y, sample_weight=sw_full)
        self.base_lgb_ = lgb.LGBMClassifier(**self.lgb_params)
        self.base_lgb_.fit(X, y, sample_weight=sw_full)
        rf_class_weight_full = self.class_weights or "balanced"
        self.base_rf_ = RandomForestClassifier(class_weight=rf_class_weight_full, **self.rf_params)
        self.base_rf_.fit(X, y)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        columns = [
            self.base_xgb_.predict_proba(X)[:, 1],
            self.base_lgb_.predict_proba(X)[:, 1],
        ]
        rf_model = getattr(self, "base_rf_", None)
        if rf_model is not None:
            columns.append(rf_model.predict_proba(X)[:, 1])
        return self.meta_learner_.predict_proba(np.column_stack(columns))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype("int8")

    # -----------------------------------------------------------------
    # Step 7: Isotonic regression confidence calibration
    # -----------------------------------------------------------------
    def calibrate(self, X_cal: np.ndarray, y_cal: np.ndarray):
        """
        Fits an isotonic regression calibrator on a HELD-OUT calibration
        set (not the training data — calibrating on training data would
        produce overconfident, biased calibration since the model has
        already memorized patterns in that data).

        After calling this, use predict_proba_calibrated() instead of
        predict_proba() to get confidence scores that reflect true
        empirical probability — this is what the HITL gateway's
        confidence threshold should actually be based on.
        """
        from sklearn.isotonic import IsotonicRegression

        raw_proba = self.predict_proba(X_cal)[:, 1]
        self.calibrator_ = IsotonicRegression(out_of_bounds="clip")
        self.calibrator_.fit(raw_proba, y_cal)
        return self

    def predict_proba_calibrated(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "calibrator_"):
            raise RuntimeError("Call .calibrate(X_cal, y_cal) before requesting calibrated probabilities.")
        raw_proba = self.predict_proba(X)[:, 1]
        return self.calibrator_.predict(raw_proba)


def evaluate(y_true, y_pred, y_proba=None, label: str = "") -> dict:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    metrics["false_positive_rate"] = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print(f"\n--- Evaluation: {label} ---")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print(f"  confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    return metrics
