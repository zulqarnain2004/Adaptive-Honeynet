"""
Adaptive Deception Mesh — Retrain With Improvements
Run this LOCALLY once you have the real datasets downloaded and processed.

Prerequisites (run once, in order):
    pip install -r requirements.txt
    python3 -m src.load_unsw_nb15
    python3 -m src.load_cic_ids2018
    python3 -m src.validation          # builds unsw_common_X.npy / cic_common_X.npy

This script picks up from there. It:
  1. Loads the common-feature matrices (unsw_common_X.npy / cic_common_X.npy)
     produced by validation.build_common_feature_matrices()
  2. Re-derives the common-feature DataFrames (needed because
     behavior_features.py operates on named columns, not the raw numpy
     matrix) and adds the 9 behavior-based features on top
  3. Runs cross-fold stable feature selection over common + behavior
     features combined
  4. Trains the 3-base-learner stacked ensemble (XGB+LGB+RF) on each
     dataset separately (matches how the original Phase 2 ensemble was
     evaluated) — this gives you REAL updated accuracy/ROC-AUC numbers
  5. Re-runs the cross-dataset check TWICE: once with no domain
     adaptation (baseline, should reproduce the documented failure) and
     once with CORAL domain adaptation applied — per the tested finding
     in domain_adaptation.py's docstring, expect this to NOT fix it, but
     this run produces the real (not synthetic) numbers for your report
  6. Recalibrates the anomaly module using a held-out labeled split as
     stand-in "reference traffic" (a live/red-team collection would be
     the real reference once the VPS exists — this is the best proxy
     available offline)
  7. Writes a full results report to results/retrain_report.txt and
     saves updated models to results/*_v2.pkl

Usage:
    python3 -m src.retrain_with_improvements
    python3 -m src.retrain_with_improvements --sample 100000   # quick correctness check
    python3 -m src.retrain_with_improvements --n-jobs 4        # override auto-detected core count

PERFORMANCE NOTE: the original StackedEnsembleClassifier defaults to
n_jobs=1 for every base learner (that constraint came from a
single-core dev sandbox — see ensemble_classifier.py's docstring). On a
normal multi-core machine that leaves most of your CPU idle. This
script overrides n_jobs to use all available cores by default (via
--n-jobs / os.cpu_count()) unless you pass --n-jobs 1 explicitly.
"""

import argparse
import gc
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.common_features import (
    extract_common_features_unsw, extract_common_features_cic, COMMON_FEATURE_MAP,
)
from src.behavior_features import add_behavior_features, behavior_fill_values, select_stable_features, BEHAVIOR_FEATURE_NAMES
from src.domain_adaptation import PerSourceStandardizer, CoralAligner
from src.ensemble_classifier import StackedEnsembleClassifier
from src.anomaly_module import AnomalyModule
from src.model_artifacts import save_v2_artifacts

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                         help="If set, subsamples each dataset to this many rows before "
                              "training — use for a fast correctness check (e.g. 100000) "
                              "before committing to a full run on millions of rows.")
    parser.add_argument("--n-jobs", type=int, default=None,
                         help="CPU cores to use per model. Defaults to all available cores "
                              "(os.cpu_count()). Pass 1 to reproduce the original "
                              "single-core dev-sandbox behavior.")
    return parser.parse_args()


def _make_ensemble_params(n_jobs: int):
    return (
        dict(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method="hist",
             n_jobs=n_jobs, random_state=42, eval_metric="logloss"),
        dict(n_estimators=100, max_depth=6, learning_rate=0.1, n_jobs=n_jobs,
             random_state=42, verbose=-1),
        dict(n_estimators=200, max_depth=12, n_jobs=n_jobs, random_state=42),
    )


def _log(report_lines: list, msg: str):
    print(msg)
    report_lines.append(msg)


def load_common_dataframe(source: str) -> pd.DataFrame:
    """
    Re-derives the common-feature DataFrame (named columns) from the raw
    processed parquet, since behavior_features.py needs column names, not
    the flattened one-hot numpy matrix validation.py saved.
    """
    if source == "unsw":
        raw = pd.read_parquet(PROCESSED_DIR / "unsw_nb15_clean.parquet")
        common = extract_common_features_unsw(raw)
    elif source == "cic":
        cic_cols_needed = list({c["cic"] for c in COMMON_FEATURE_MAP.values()}) + ["label_binary"]
        raw = pd.read_parquet(PROCESSED_DIR / "cic_ids2018_clean.parquet", columns=cic_cols_needed)
        common = extract_common_features_cic(raw)
    else:
        raise ValueError(source)
    del raw
    gc.collect()
    return common


def to_numeric_matrix(df_with_behavior: pd.DataFrame):
    """Common + behavior features -> numeric matrix, dropping the
    categorical protocol column (already captured indirectly by the
    common-feature numeric fields; a full one-hot pass happens only in
    validation.py's cross-dataset alignment step, kept separate here to
    keep this script simple)."""
    feature_cols = [c for c in COMMON_FEATURE_MAP.keys() if c != "protocol"] + BEHAVIOR_FEATURE_NAMES
    feature_cols = [c for c in feature_cols if c in df_with_behavior.columns]
    X = df_with_behavior[feature_cols].astype("float32").values
    y = df_with_behavior["Label"].astype("int8").values
    return X, y, feature_cols


def evaluate(model: StackedEnsembleClassifier, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype("int8")
    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }


def main():
    args = _parse_args()
    n_jobs = args.n_jobs or os.cpu_count() or 1
    xgb_params, lgb_params, rf_params = _make_ensemble_params(n_jobs)

    report = []
    t0 = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)
    _log(report, f"Using n_jobs={n_jobs} per model" + (f" | sampling to {args.sample:,} rows/dataset" if args.sample else ""))

    # ---------------------------------------------------------------
    # Step 1-2: load + add behavior features
    # ---------------------------------------------------------------
    _log(report, "=== Loading common-feature data + adding behavior features ===")
    unsw_common = load_common_dataframe("unsw")
    unsw_fill = behavior_fill_values(unsw_common)
    unsw_common = add_behavior_features(unsw_common, fill_values=unsw_fill)
    _log(report, f"UNSW-NB15: {len(unsw_common):,} rows, {unsw_common.shape[1]} columns after behavior features")

    cic_common = load_common_dataframe("cic")
    cic_fill = behavior_fill_values(cic_common)
    cic_common = add_behavior_features(cic_common, fill_values=cic_fill)
    _log(report, f"CIC-IDS2018: {len(cic_common):,} rows, {cic_common.shape[1]} columns after behavior features")

    X_unsw, y_unsw, feature_names = to_numeric_matrix(unsw_common)
    X_cic, y_cic, _ = to_numeric_matrix(cic_common)
    del unsw_common, cic_common
    gc.collect()

    if args.sample:
        rng = np.random.RandomState(42)
        if len(y_unsw) > args.sample:
            idx = rng.choice(len(y_unsw), args.sample, replace=False)
            X_unsw, y_unsw = X_unsw[idx], y_unsw[idx]
        if len(y_cic) > args.sample:
            idx = rng.choice(len(y_cic), args.sample, replace=False)
            X_cic, y_cic = X_cic[idx], y_cic[idx]
        _log(report, f"Subsampled: UNSW={len(y_unsw):,} rows, CIC={len(y_cic):,} rows")

    # ---------------------------------------------------------------
    # Step 3: stable feature selection (report only — using all features
    # for training below, since dropping to top-k here would need
    # re-deriving X with fewer columns; report is what matters for NFR
    # documentation)
    # ---------------------------------------------------------------
    _log(report, "\n=== Cross-fold stable feature selection (UNSW-NB15 sample) ===")
    sample_n = min(50_000, len(y_unsw))
    sample_idx = np.random.RandomState(42).choice(len(y_unsw), sample_n, replace=False)
    selected, stability_report = select_stable_features(
        X_unsw[sample_idx], y_unsw[sample_idx], feature_names, n_folds=5, top_k=10,
    )
    _log(report, f"Top-10 stable features: {selected}")

    # ---------------------------------------------------------------
    # Step 4: train stacked ensemble on each dataset (real accuracy numbers)
    # ---------------------------------------------------------------
    results = {}
    for name, X, y in [("unsw", X_unsw, y_unsw), ("cic", X_cic, y_cic)]:
        _log(report, f"\n=== Training stacked ensemble on {name.upper()} (with behavior features) ===")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42,
        )
        model = StackedEnsembleClassifier(
            n_folds=5, xgb_params=xgb_params, lgb_params=lgb_params, rf_params=rf_params,
        )
        model.fit(X_train, y_train, verbose=True)
        metrics = evaluate(model, X_test, y_test)
        _log(report, f"{name.upper()} v2 (behavior features + 3-learner ensemble): {json.dumps(metrics, indent=2)}")
        results[name] = metrics

        save_v2_artifacts(name, model, X_test, y_test, feature_names, RESULTS_DIR, metrics=metrics,
                          behavior_fill=unsw_fill if name == "unsw" else cic_fill)

        if name == "unsw":
            model_unsw = model
        else:
            model_cic = model
        gc.collect()

    # ---------------------------------------------------------------
    # Step 5: cross-dataset check, with and without domain adaptation
    # ---------------------------------------------------------------
    _log(report, "\n=== Cross-dataset generalization: BASELINE (no domain adaptation) ===")
    auc_unsw_to_cic_baseline = roc_auc_score(y_cic, model_unsw.predict_proba(X_cic)[:, 1])
    auc_cic_to_unsw_baseline = roc_auc_score(y_unsw, model_cic.predict_proba(X_unsw)[:, 1])
    _log(report, f"UNSW-trained -> CIC test: ROC-AUC = {auc_unsw_to_cic_baseline:.4f}")
    _log(report, f"CIC-trained -> UNSW test: ROC-AUC = {auc_cic_to_unsw_baseline:.4f}")

    _log(report, "\n=== Cross-dataset generalization: WITH CORAL domain adaptation ===")
    _log(report, "(Held-out evaluation: alignment + model fit on TRAIN splits only,")
    _log(report, " evaluated on TEST splits neither the model nor the alignment saw.)")

    X_unsw_tr, X_unsw_te, y_unsw_tr, y_unsw_te = train_test_split(
        X_unsw, y_unsw, test_size=0.2, stratify=y_unsw, random_state=42,
    )
    X_cic_tr, X_cic_te, y_cic_tr, y_cic_te = train_test_split(
        X_cic, y_cic, test_size=0.2, stratify=y_cic, random_state=42,
    )

    standardizer = PerSourceStandardizer()
    X_unsw_tr_std = standardizer.fit_transform(X_unsw_tr, source="unsw")
    X_cic_tr_std = standardizer.fit_transform(X_cic_tr, source="cic")

    aligner = CoralAligner()
    X_unsw_tr_aligned = aligner.fit_transform(X_unsw_tr_std, X_cic_tr_std)

    X_merged_train = np.vstack([X_unsw_tr_aligned, X_cic_tr_std]).astype("float32")
    y_merged_train = np.concatenate([y_unsw_tr, y_cic_tr]).astype("int8")

    model_merged = StackedEnsembleClassifier(
        n_folds=5, xgb_params=xgb_params, lgb_params=lgb_params, rf_params=rf_params,
    )
    model_merged.fit(X_merged_train, y_merged_train, verbose=True)

    X_cic_te_std = standardizer.transform(X_cic_te, source="cic")
    X_unsw_te_std = standardizer.transform(X_unsw_te, source="unsw")
    X_unsw_te_aligned = aligner.transform(X_unsw_te_std)

    auc_aligned_unsw_to_cic = roc_auc_score(y_cic_te, model_merged.predict_proba(X_cic_te_std)[:, 1])
    auc_aligned_cic_eval_on_unsw = roc_auc_score(y_unsw_te, model_merged.predict_proba(X_unsw_te_aligned)[:, 1])
    _log(report, f"Merged-model on HELD-OUT CIC test: ROC-AUC = {auc_aligned_unsw_to_cic:.4f}")
    _log(report, f"Merged-model on HELD-OUT aligned-UNSW test: ROC-AUC = {auc_aligned_cic_eval_on_unsw:.4f}")

    with open(RESULTS_DIR / "cross_dataset_merged_model_v2.pkl", "wb") as f:
        pickle.dump({"model": model_merged, "standardizer": standardizer, "aligner": aligner}, f)

    # ---------------------------------------------------------------
    # Step 6: anomaly module recalibration against a held-out labeled split
    # ---------------------------------------------------------------
    _log(report, "\n=== Anomaly module: fit + recalibrate ===")
    X_unsw_train, X_unsw_ref, y_unsw_train, y_unsw_ref = train_test_split(
        X_unsw, y_unsw, test_size=0.15, stratify=y_unsw, random_state=7,
    )
    benign_only = X_unsw_train[y_unsw_train == 0]
    anomaly_model = AnomalyModule(contamination=0.05)
    anomaly_model.fit(benign_only)

    X_recal, X_eval, y_recal, y_eval = train_test_split(
        X_unsw_ref, y_unsw_ref, test_size=0.5, stratify=y_unsw_ref, random_state=42,
    )

    def _flag_rates(flags, labels):
        recall = flags[labels == 1].mean() if (labels == 1).any() else float("nan")
        fpr = flags[labels == 0].mean() if (labels == 0).any() else float("nan")
        return recall, fpr

    pre_recall, pre_fpr = _flag_rates(anomaly_model.flag(X_eval), y_eval)
    _log(report, f"Anomaly module on held-out half BEFORE recalibration: recall {pre_recall:.4f}, false positive rate {pre_fpr:.4f}")

    anomaly_model.recalibrate(X_recal, y_reference=y_recal)
    post_recall, post_fpr = _flag_rates(anomaly_model.flag(X_eval), y_eval)
    _log(report, f"Anomaly module on held-out half AFTER recalibration: recall {post_recall:.4f}, false positive rate {post_fpr:.4f}")

    with open(RESULTS_DIR / "unsw_anomaly_model_v2.pkl", "wb") as f:
        pickle.dump(anomaly_model, f)

    # ---------------------------------------------------------------
    # Write full report
    # ---------------------------------------------------------------
    elapsed = time.time() - t0
    _log(report, f"\n=== Done in {elapsed/60:.1f} minutes ===")
    with open(RESULTS_DIR / "retrain_report.txt", "w") as f:
        f.write("\n".join(report))
    print(f"\nFull report written to {RESULTS_DIR / 'retrain_report.txt'}")


if __name__ == "__main__":
    main()
