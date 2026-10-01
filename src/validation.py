"""
Adaptive Deception Mesh — Validation Strategy (Step 4) + Class Weighting (Step 5)
"""

import gc
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def get_stratified_kfold(n_splits: int = 5, random_state: int = 42) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def describe_folds(X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> None:
    skf = get_stratified_kfold(n_splits=n_splits)
    for i, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        print(f"  Fold {i+1}: train attack ratio={y[train_idx].mean():.4f} "
              f"({len(train_idx):,} rows) | test attack ratio={y[test_idx].mean():.4f} ({len(test_idx):,} rows)")


def build_common_feature_matrices() -> None:
    """
    Memory-conscious rewrite: process each dataset's common-feature
    extraction FULLY SEPARATELY (not holding both large DataFrames in
    memory at once, which caused an OOM). The protocol one-hot encoder is
    fit on just the small set of unique protocol values from each dataset
    (cheap to gather independently) rather than requiring both full
    DataFrames to be in memory simultaneously.
    """
    from src.common_features import (
        extract_common_features_unsw,
        extract_common_features_cic,
        COMMON_FEATURE_MAP,
        _harmonize_protocol_unsw,
        _harmonize_protocol_cic,
    )
    from sklearn.preprocessing import OneHotEncoder

    # --- Gather unique protocol values cheaply (small, single-column reads) ---
    unsw_proto_col = pd.read_parquet(PROCESSED_DIR / "unsw_nb15_clean.parquet", columns=["proto"])["proto"]
    unsw_protos = set(_harmonize_protocol_unsw(unsw_proto_col).unique())
    del unsw_proto_col
    gc.collect()

    cic_proto_col = pd.read_parquet(PROCESSED_DIR / "cic_ids2018_clean.parquet", columns=["Protocol"])["Protocol"]
    cic_protos = set(_harmonize_protocol_cic(cic_proto_col).unique())
    del cic_proto_col
    gc.collect()

    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.float32)
    all_protos_df = pd.DataFrame({"protocol": sorted(unsw_protos | cic_protos)})
    encoder.fit(all_protos_df)
    proto_names = encoder.get_feature_names_out(["protocol"])

    numeric_cols = [k for k in COMMON_FEATURE_MAP.keys() if k != "protocol"]

    def _finalize(df):
        proto_encoded = encoder.transform(df[["protocol"]].astype(str))
        numeric = df[numeric_cols].astype("float32").values
        X = np.hstack([numeric, proto_encoded]).astype("float32")
        y = df["Label"].astype("int8").values
        return X, y

    # --- Process UNSW-NB15 fully, save, and free before touching CIC ---
    print("Building UNSW-NB15 common-feature matrix...")
    unsw = pd.read_parquet(PROCESSED_DIR / "unsw_nb15_clean.parquet")
    unsw_common = extract_common_features_unsw(unsw)
    del unsw
    gc.collect()
    unsw_cd_X, unsw_cd_y = _finalize(unsw_common)
    del unsw_common
    gc.collect()
    np.save(PROCESSED_DIR / "unsw_common_X.npy", unsw_cd_X)
    np.save(PROCESSED_DIR / "unsw_common_y.npy", unsw_cd_y)
    print(f"UNSW-NB15 common-feature matrix: {unsw_cd_X.shape}")
    del unsw_cd_X, unsw_cd_y
    gc.collect()

    # --- Now process CIC-IDS2018 fully, independently ---
    print("Building CIC-IDS2018 common-feature matrix...")
    cic_cols_needed = list({c["cic"] for c in COMMON_FEATURE_MAP.values()}) + ["label_binary"]
    cic = pd.read_parquet(PROCESSED_DIR / "cic_ids2018_clean.parquet", columns=cic_cols_needed)
    cic_common = extract_common_features_cic(cic)
    del cic
    gc.collect()
    cic_cd_X, cic_cd_y = _finalize(cic_common)
    del cic_common
    gc.collect()
    np.save(PROCESSED_DIR / "cic_common_X.npy", cic_cd_X)
    np.save(PROCESSED_DIR / "cic_common_y.npy", cic_cd_y)
    print(f"CIC-IDS2018 common-feature matrix: {cic_cd_X.shape}")

    feature_names = numeric_cols + list(proto_names)
    with open(PROCESSED_DIR / "common_feature_names.txt", "w") as f:
        f.write("\n".join(feature_names))
    print(f"Shared feature columns ({len(feature_names)}): {feature_names}")


def cross_dataset_check_alignment() -> bool:
    unsw_X = np.load(PROCESSED_DIR / "unsw_common_X.npy")
    cic_X = np.load(PROCESSED_DIR / "cic_common_X.npy")
    aligned = unsw_X.shape[1] == cic_X.shape[1]
    print(f"UNSW-NB15 common X: {unsw_X.shape} | CIC-IDS2018 common X: {cic_X.shape} | aligned: {aligned}")
    return aligned


def compute_class_weights(y: np.ndarray) -> dict:
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return dict(zip(classes.tolist(), weights.tolist()))


if __name__ == "__main__":
    print("=== Stratified K-Fold sanity check (UNSW-NB15) ===")
    unsw_X = np.load(PROCESSED_DIR / "unsw_X.npy")
    unsw_y = np.load(PROCESSED_DIR / "unsw_y.npy")
    describe_folds(unsw_X, unsw_y, n_splits=5)

    print("\n=== Class weights (Step 5) ===")
    unsw_weights = compute_class_weights(unsw_y)
    print("UNSW-NB15 class weights:", unsw_weights)
    del unsw_X, unsw_y
    gc.collect()

    cic_y = np.load(PROCESSED_DIR / "cic_y.npy")
    cic_weights = compute_class_weights(cic_y)
    print("CIC-IDS2018 class weights:", cic_weights)
    del cic_y
    gc.collect()

    print("\n=== Building common-feature matrices for cross-dataset validation ===")
    build_common_feature_matrices()

    print("\n=== Alignment check ===")
    cross_dataset_check_alignment()
