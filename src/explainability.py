"""
Adaptive Deception Mesh — Explainability Module (Phase 2, Step 9)

Uses SHAP's TreeExplainer against the ensemble's XGBoost base learner —
fast, exact SHAP values (not the slow model-agnostic KernelExplainer),
per the earlier decision to use tree-based base learners specifically to
enable this.

Explains the FINAL classification decision only (not every intermediate
RL/CSP step) — per the Tier 1 fallback scoping decision.
"""

import numpy as np
import shap


class ExplainabilityModule:
    def __init__(self, ensemble_model, feature_names: list):
        """
        ensemble_model: a fitted StackedEnsembleClassifier.

        IMPROVED VERSION: the actual prediction comes from XGBoost +
        LightGBM + RandomForest combined via a logistic-regression
        meta-learner — SHAP on any one base learner alone only explains a
        third of that pipeline. This version computes TreeExplainer SHAP
        values for all three tree-based base learners (RandomForest
        supports shap.TreeExplainer the same as the gradient-boosted
        models do), then combines them using the meta-learner's own
        logistic-regression coefficients as weights — since the
        meta-learner's decision is a logistic function of a LINEAR combination
        of the base learners' probability outputs, this weighted sum is an
        approximate attribution, not an exact one: XGBoost and LightGBM SHAP
        values are in log-odds units while RandomForest values are in
        probability units, the meta-learner weights were fit on probabilities,
        and the final sigmoid and isotonic calibration are not reflected.
        The ranking of influential features is reliable; the magnitudes are
        indicative only.
        """
        self.feature_names = feature_names
        self.explainer_xgb = shap.TreeExplainer(ensemble_model.base_xgb_)
        self.explainer_lgb = shap.TreeExplainer(ensemble_model.base_lgb_)
        rf_model = getattr(ensemble_model, "base_rf_", None)
        self.explainer_rf = shap.TreeExplainer(rf_model) if rf_model is not None else None

        # Meta-learner coefficients: coef_[0] = [w_xgb, w_lgb, w_rf]
        meta_coef = ensemble_model.meta_learner_.coef_[0]
        self.w_xgb = float(meta_coef[0])
        self.w_lgb = float(meta_coef[1])
        self.w_rf = float(meta_coef[2]) if self.explainer_rf is not None and len(meta_coef) > 2 else 0.0

    def _combined_shap(self, X: np.ndarray) -> np.ndarray:
        shap_xgb = self._positive_class_shap(self.explainer_xgb.shap_values(X))
        shap_lgb = self._positive_class_shap(self.explainer_lgb.shap_values(X))
        combined = self.w_xgb * shap_xgb + self.w_lgb * shap_lgb
        if self.explainer_rf is not None:
            shap_rf = self._positive_class_shap(self.explainer_rf.shap_values(X))
            combined = combined + self.w_rf * shap_rf
        return combined

    @staticmethod
    def _positive_class_shap(raw_shap) -> np.ndarray:
        """
        Normalizes shap.TreeExplainer output across model types. Gradient-
        boosted models (XGBoost/LightGBM) typically return a single 2D
        array already in the positive-class direction. RandomForest (a
        scikit-learn voting-style classifier) can return either a 2D array
        or a list/3D array with one slice per class — in that case we take
        the positive-class (index 1) slice.
        """
        if isinstance(raw_shap, list):
            return np.asarray(raw_shap[1])
        arr = np.asarray(raw_shap)
        if arr.ndim == 3:  # (n_samples, n_features, n_classes)
            return arr[:, :, 1]
        return arr

    def explain(self, X: np.ndarray, top_k: int = 5) -> list:
        """
        Returns a list (one entry per row in X) of the top_k contributing
        features and their ENSEMBLE-LEVEL SHAP values (meta-learner-
        weighted combination of all base learners) — this is what gets
        shown to the HITL analyst.
        """
        combined_shap = self._combined_shap(X)

        results = []
        for i in range(X.shape[0]):
            row_shap = combined_shap[i]
            top_idx = np.argsort(np.abs(row_shap))[::-1][:top_k]
            explanation = [
                {"feature": self.feature_names[j], "shap_value": float(row_shap[j]), "feature_value": float(X[i, j])}
                for j in top_idx
            ]
            results.append(explanation)
        return results

    def global_importance(self, X_sample: np.ndarray) -> dict:
        """Mean |ensemble-weighted SHAP value| per feature across a sample."""
        combined_shap = self._combined_shap(X_sample)
        mean_abs = np.abs(combined_shap).mean(axis=0)
        return dict(sorted(zip(self.feature_names, mean_abs.tolist()), key=lambda x: -x[1]))


if __name__ == "__main__":
    import pickle
    from pathlib import Path

    PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

    print("=== SHAP explainability on UNSW-NB15 model ===")
    with open(PROCESSED_DIR / "unsw_ensemble_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open(PROCESSED_DIR / "unsw_selected_features.txt") as f:
        feature_names = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(feature_names)} feature names")

    X = np.load(PROCESSED_DIR / "unsw_X_final_test.npy")
    y = np.load(PROCESSED_DIR / "unsw_y_final_test.npy")

    # Explain a small sample: a few attack cases, a few benign cases
    attack_idx = np.where(y == 1)[0][:3]
    benign_idx = np.where(y == 0)[0][:3]
    sample_idx = np.concatenate([attack_idx, benign_idx])
    X_sample = X[sample_idx]
    y_sample = y[sample_idx]

    explainer = ExplainabilityModule(model, feature_names)
    explanations = explainer.explain(X_sample, top_k=5)

    for i, (exp, true_label) in enumerate(zip(explanations, y_sample)):
        print(f"\n--- Sample {i} (true label: {'ATTACK' if true_label == 1 else 'BENIGN'}) ---")
        for e in exp:
            direction = "pushes toward ATTACK" if e["shap_value"] > 0 else "pushes toward BENIGN"
            print(f"  {e['feature']} = {e['feature_value']:.3f}  |  SHAP={e['shap_value']:.4f} ({direction})")

    print("\n=== Global feature importance (500-sample estimate) ===")
    rng = np.random.RandomState(42)
    global_sample_idx = rng.choice(len(y), size=500, replace=False)
    importance = explainer.global_importance(X[global_sample_idx])
    for feat, score in list(importance.items())[:10]:
        print(f"  {feat}: {score:.4f}")
