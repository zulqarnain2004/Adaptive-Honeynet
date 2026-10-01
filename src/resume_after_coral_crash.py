"""
Adaptive Deception Mesh — Resume After CORAL Memory Crash

If retrain_with_improvements.py crashed during the CORAL merged-model
step (a numpy MemoryError computing covariance over millions of rows),
your per-dataset models were ALREADY SAVED before the crash
(results/unsw_ensemble_model_v2.pkl, results/cic_ensemble_model_v2.pkl)
— so there's no need to redo the multi-hour ensemble training.

This script:
  1. Reloads the two already-trained v2 models
  2. Re-derives X_unsw / X_cic / y_unsw / y_cic (fast — just feature
     engineering, not training)
  3. Runs the CORAL merged-model step (now memory-safe — see the
     max_samples fix in domain_adaptation.py's _regularized_covariance)
  4. Runs anomaly module recalibration
  5. Appends these results to results/retrain_report.txt

Usage:
    python3 -m src.resume_after_coral_crash
    python3 -m src.resume_after_coral_crash --n-jobs 4
"""

import argparse
import gc
import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.retrain_with_improvements import (
    load_common_dataframe, to_numeric_matrix, _log, _make_ensemble_params,
)
from src.behavior_features import add_behavior_features
from src.domain_adaptation import PerSourceStandardizer, CoralAligner
from src.ensemble_classifier import StackedEnsembleClassifier
from src.anomaly_module import AnomalyModule

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--sample", type=int, default=None,
                         help="Subsample each dataset to this many rows before the CORAL "
                              "step. Valid for this specific test — CORAL's ability to fix "
                              "a sign-inverted feature-label relationship is a structural "
                              "property, not something more rows changes. Use this to get "
                              "a fast, still-valid answer instead of an 8.6M-row training run.")
    return parser.parse_args()


def main():
    args = _parse_args()
    n_jobs = args.n_jobs or os.cpu_count() or 1
    xgb_params, lgb_params, rf_params = _make_ensemble_params(n_jobs)

    report = []
    _log(report, f"=== Resuming after CORAL crash (n_jobs={n_jobs}) ===")

    _log(report, "Loading previously trained v2 models...")
    with open(RESULTS_DIR / "unsw_ensemble_model_v2.pkl", "rb") as f:
        model_unsw = pickle.load(f)
    with open(RESULTS_DIR / "cic_ensemble_model_v2.pkl", "rb") as f:
        model_cic = pickle.load(f)

    _log(report, "Re-deriving feature matrices (fast, no retraining)...")
    unsw_common = add_behavior_features(load_common_dataframe("unsw"))
    cic_common = add_behavior_features(load_common_dataframe("cic"))
    X_unsw, y_unsw, _ = to_numeric_matrix(unsw_common)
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

    # --- Cross-dataset baseline (re-confirm, cheap) ---
    _log(report, "\n=== Cross-dataset generalization: BASELINE (no domain adaptation) ===")
    auc_unsw_to_cic = roc_auc_score(y_cic, model_unsw.predict_proba(X_cic)[:, 1])
    auc_cic_to_unsw = roc_auc_score(y_unsw, model_cic.predict_proba(X_unsw)[:, 1])
    _log(report, f"UNSW-trained -> CIC test: ROC-AUC = {auc_unsw_to_cic:.4f}")
    _log(report, f"CIC-trained -> UNSW test: ROC-AUC = {auc_cic_to_unsw:.4f}")

    # --- CORAL merged model (now memory-safe AND leak-free) ---
    _log(report, "\n=== Cross-dataset generalization: WITH CORAL domain adaptation ===")
    _log(report, "(Proper held-out evaluation: alignment + model fit on TRAIN splits only,")
    _log(report, " evaluated on TEST splits the model/alignment never saw.)")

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
    _log(report, f"Merged TRAINING set: {X_merged_train.shape[0]:,} rows (held-out test sets excluded)")

    model_merged = StackedEnsembleClassifier(
        n_folds=5, xgb_params=xgb_params, lgb_params=lgb_params, rf_params=rf_params,
    )
    model_merged.fit(X_merged_train, y_merged_train, verbose=True)

    # Transform the HELD-OUT test sets using the standardizer/aligner
    # fitted on train data only — no leakage.
    X_cic_te_std = standardizer.transform(X_cic_te, source="cic")
    X_unsw_te_std = standardizer.transform(X_unsw_te, source="unsw")
    X_unsw_te_aligned = aligner.transform(X_unsw_te_std)

    auc_merged_on_cic = roc_auc_score(y_cic_te, model_merged.predict_proba(X_cic_te_std)[:, 1])
    auc_merged_on_unsw_aligned = roc_auc_score(y_unsw_te, model_merged.predict_proba(X_unsw_te_aligned)[:, 1])
    _log(report, f"Merged-model on HELD-OUT CIC test: ROC-AUC = {auc_merged_on_cic:.4f}")
    _log(report, f"Merged-model on HELD-OUT aligned-UNSW test: ROC-AUC = {auc_merged_on_unsw_aligned:.4f}")

    with open(RESULTS_DIR / "cross_dataset_merged_model_v2.pkl", "wb") as f:
        pickle.dump({"model": model_merged, "standardizer": standardizer, "aligner": aligner}, f)

    del X_merged_train, y_merged_train, model_merged
    gc.collect()

    # ---------------------------------------------------------------
    # CORAL ZERO-SHOT transfer test — the actual question we set out to
    # answer, matching the baseline's experimental design (train on ONE
    # domain only, zero label exposure to the other) but with CORAL
    # alignment applied. The "merged" model above trains on BOTH
    # domains' labels together, so doing well on CIC there isn't
    # surprising — it directly saw real CIC training labels. This test
    # removes that: the classifier only ever sees UNSW (aligned) labels.
    # ---------------------------------------------------------------
    _log(report, "\n=== Cross-dataset generalization: CORAL ZERO-SHOT (matches baseline's design) ===")
    _log(report, "(Classifier trained ONLY on aligned UNSW labels — zero CIC label exposure —")
    _log(report, " then evaluated on real CIC. This is the actual test of whether CORAL")
    _log(report, " alignment enables transfer, matching the baseline's zero-shot framing.)")

    model_zeroshot = StackedEnsembleClassifier(
        n_folds=5, xgb_params=xgb_params, lgb_params=lgb_params, rf_params=rf_params,
    )
    model_zeroshot.fit(X_unsw_tr_aligned, y_unsw_tr, verbose=True)

    auc_zeroshot_unsw_to_cic = roc_auc_score(y_cic_te, model_zeroshot.predict_proba(X_cic_te_std)[:, 1])
    _log(report, f"CORAL zero-shot, UNSW(aligned)-trained -> CIC held-out test: ROC-AUC = {auc_zeroshot_unsw_to_cic:.4f}")
    _log(report, f"(compare to BASELINE UNSW-trained -> CIC test: ROC-AUC = {auc_unsw_to_cic:.4f})")

    del model_zeroshot
    gc.collect()

    # Reverse direction: align CIC train to UNSW's covariance, train
    # only on that, test on real held-out UNSW.
    aligner_reverse = CoralAligner()
    X_cic_tr_aligned_to_unsw = aligner_reverse.fit_transform(X_cic_tr_std, X_unsw_tr_std)
    model_zeroshot_rev = StackedEnsembleClassifier(
        n_folds=5, xgb_params=xgb_params, lgb_params=lgb_params, rf_params=rf_params,
    )
    model_zeroshot_rev.fit(X_cic_tr_aligned_to_unsw, y_cic_tr, verbose=True)
    auc_zeroshot_cic_to_unsw = roc_auc_score(y_unsw_te, model_zeroshot_rev.predict_proba(X_unsw_te_std)[:, 1])
    _log(report, f"CORAL zero-shot, CIC(aligned)-trained -> UNSW held-out test: ROC-AUC = {auc_zeroshot_cic_to_unsw:.4f}")
    _log(report, f"(compare to BASELINE CIC-trained -> UNSW test: ROC-AUC = {auc_cic_to_unsw:.4f})")

    del model_zeroshot_rev
    gc.collect()

    # --- Anomaly recalibration ---
    _log(report, "\n=== Anomaly module: fit + recalibrate ===")
    X_unsw_train, X_unsw_ref, y_unsw_train, y_unsw_ref = train_test_split(
        X_unsw, y_unsw, test_size=0.15, stratify=y_unsw, random_state=7,
    )
    benign_only = X_unsw_train[y_unsw_train == 0]
    anomaly_model = AnomalyModule(contamination=0.05)
    anomaly_model.fit(benign_only)

    pre_flags = anomaly_model.flag(X_unsw_ref)
    pre_recall = pre_flags[y_unsw_ref == 1].mean() if (y_unsw_ref == 1).any() else float("nan")
    _log(report, f"Anomaly module recall BEFORE recalibration: {pre_recall:.4f}")

    anomaly_model.recalibrate(X_unsw_ref, y_reference=y_unsw_ref)
    post_flags = anomaly_model.flag(X_unsw_ref)
    post_recall = post_flags[y_unsw_ref == 1].mean() if (y_unsw_ref == 1).any() else float("nan")
    _log(report, f"Anomaly module recall AFTER recalibration: {post_recall:.4f}")

    with open(RESULTS_DIR / "unsw_anomaly_model_v2.pkl", "wb") as f:
        pickle.dump(anomaly_model, f)

    # --- Append to the existing report ---
    report_path = RESULTS_DIR / "retrain_report.txt"
    with open(report_path, "a") as f:
        f.write("\n\n" + "\n".join(report))
    print(f"\nAppended results to {report_path}")


if __name__ == "__main__":
    main()
