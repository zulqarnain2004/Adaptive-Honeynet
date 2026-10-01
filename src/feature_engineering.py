"""
Adaptive Deception Mesh — Feature Engineering Pipeline
Phase 2, Step 3 (leakage-fixed version).

prepare_unsw_train_test() / prepare_cic_train_test() split into train/test
FIRST, then fit protocol bucketing and mutual-information feature
selection using ONLY the training split — the test split never
influences which features get chosen.
"""

import gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

UNSW_CATEGORICAL_COLS = ["proto", "state", "service"]
UNSW_DROP_COLS = ["attack_cat"]
UNSW_TARGET = "Label"


def prepare_unsw_train_test(df: pd.DataFrame, test_size: float = 0.2, top_k: int = 30,
                              sample_for_selection: int = 200_000, max_proto_categories: int = 10,
                              random_state: int = 42):
    df = df.copy()
    y_full = df[UNSW_TARGET].astype("int8").values
    feature_df_full = df.drop(columns=UNSW_DROP_COLS + [UNSW_TARGET])

    train_idx, test_idx = train_test_split(
        np.arange(len(y_full)), test_size=test_size, stratify=y_full, random_state=random_state
    )

    train_df = feature_df_full.iloc[train_idx].reset_index(drop=True)
    test_df = feature_df_full.iloc[test_idx].reset_index(drop=True)
    y_train = y_full[train_idx]
    y_test = y_full[test_idx]

    train_df["proto"] = train_df["proto"].astype(str)
    top_protos = train_df["proto"].value_counts().nlargest(max_proto_categories).index
    train_df["proto"] = train_df["proto"].where(train_df["proto"].isin(top_protos), "other")
    test_df["proto"] = test_df["proto"].astype(str)
    test_df["proto"] = test_df["proto"].where(test_df["proto"].isin(top_protos), "other")

    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.float32)
    cat_encoded_train = encoder.fit_transform(train_df[UNSW_CATEGORICAL_COLS].astype(str))
    cat_encoded_test = encoder.transform(test_df[UNSW_CATEGORICAL_COLS].astype(str))
    cat_feature_names = encoder.get_feature_names_out(UNSW_CATEGORICAL_COLS)

    numeric_cols = [c for c in train_df.columns if c not in UNSW_CATEGORICAL_COLS]
    all_feature_names = numeric_cols + list(cat_feature_names)

    numeric_train_full = train_df[numeric_cols].astype("float32").values
    numeric_test_full = test_df[numeric_cols].astype("float32").values

    rng = np.random.RandomState(random_state)
    n_train = len(y_train)
    sel_idx = (rng.choice(n_train, size=sample_for_selection, replace=False)
               if n_train > sample_for_selection else np.arange(n_train))

    X_sel_sample = np.hstack([numeric_train_full[sel_idx], cat_encoded_train[sel_idx]]).astype("float32")
    y_sel_sample = y_train[sel_idx]

    mi_scores = mutual_info_classif(X_sel_sample, y_sel_sample, random_state=random_state, n_jobs=1)
    top_k = min(top_k, len(all_feature_names))
    top_idx = np.argsort(mi_scores)[::-1][:top_k]
    selected_names = [all_feature_names[i] for i in top_idx]
    del X_sel_sample, y_sel_sample
    gc.collect()

    def _build_X(numeric_full, cat_encoded):
        numeric_idx = [i for i in top_idx if i < len(numeric_cols)]
        cat_idx = [i - len(numeric_cols) for i in top_idx if i >= len(numeric_cols)]
        col_lookup = {}
        for i in numeric_idx:
            col_lookup[i] = numeric_full[:, i]
        for i in cat_idx:
            orig_i = i + len(numeric_cols)
            col_lookup[orig_i] = cat_encoded[:, i]
        return np.column_stack([col_lookup[i] for i in top_idx]).astype("float32")

    X_train = _build_X(numeric_train_full, cat_encoded_train)
    X_test = _build_X(numeric_test_full, cat_encoded_test)

    del numeric_train_full, numeric_test_full, cat_encoded_train, cat_encoded_test
    gc.collect()

    return X_train, X_test, y_train, y_test, selected_names, encoder


CIC_META_COLS = ["Label", "attack_scenario", "source_day"]
CIC_TARGET = "label_binary"


def prepare_cic_train_test(parquet_path: Path, subsample_size: int = 1_600_000, test_size: float = 0.2,
                             top_k: int = 30, sample_for_selection: int = 200_000, random_state: int = 42):
    schema_names = pq.ParquetFile(parquet_path).schema_arrow.names
    feature_cols = [c for c in schema_names if c not in CIC_META_COLS + [CIC_TARGET]]

    y_full_table = pq.read_table(parquet_path, columns=[CIC_TARGET])
    y_full = y_full_table.column(CIC_TARGET).to_numpy(zero_copy_only=False).astype("int8")
    del y_full_table
    gc.collect()

    n_total = len(y_full)
    rng = np.random.RandomState(random_state)
    all_idx = np.arange(n_total)
    if n_total > subsample_size:
        _, sub_idx = train_test_split(all_idx, test_size=subsample_size, stratify=y_full, random_state=random_state)
    else:
        sub_idx = all_idx

    y_sub = y_full[sub_idx]
    train_pos, test_pos = train_test_split(
        np.arange(len(sub_idx)), test_size=test_size, stratify=y_sub, random_state=random_state
    )
    train_idx = np.sort(sub_idx[train_pos])
    test_idx = np.sort(sub_idx[test_pos])
    y_train = y_full[train_idx]
    y_test = y_full[test_idx]
    del y_full, y_sub
    gc.collect()

    train_sample_idx = (rng.choice(train_idx, size=sample_for_selection, replace=False)
                         if len(train_idx) > sample_for_selection else train_idx)
    train_sample_idx_sorted = np.sort(train_sample_idx)
    mask_sample = np.zeros(n_total, dtype=bool)
    mask_sample[train_sample_idx_sorted] = True

    sample_cols = {}
    for col in feature_cols:
        col_table = pq.read_table(parquet_path, columns=[col])
        col_np = col_table.column(col).to_numpy(zero_copy_only=False)
        sample_cols[col] = col_np[mask_sample].astype("float32")
        del col_table, col_np
    X_sample = np.column_stack([sample_cols[c] for c in feature_cols])

    y_full_lookup = np.zeros(n_total, dtype="int8") - 1
    y_full_lookup[train_idx] = y_train
    y_sample = y_full_lookup[train_sample_idx_sorted]
    del sample_cols, mask_sample, y_full_lookup
    gc.collect()

    mi_scores = mutual_info_classif(X_sample, y_sample, random_state=random_state, n_jobs=1)
    top_k = min(top_k, len(feature_cols))
    top_idx = np.argsort(mi_scores)[::-1][:top_k]
    selected_names = [feature_cols[i] for i in top_idx]
    del X_sample, y_sample
    gc.collect()

    train_mask = np.zeros(n_total, dtype=bool)
    train_mask[train_idx] = True
    test_mask = np.zeros(n_total, dtype=bool)
    test_mask[test_idx] = True

    X_train = np.empty((len(train_idx), len(selected_names)), dtype="float32")
    X_test = np.empty((len(test_idx), len(selected_names)), dtype="float32")
    for j, name in enumerate(selected_names):
        col_table = pq.read_table(parquet_path, columns=[name])
        col_np = col_table.column(name).to_numpy(zero_copy_only=False)
        X_train[:, j] = col_np[train_mask].astype("float32")
        X_test[:, j] = col_np[test_mask].astype("float32")
        del col_table, col_np
        gc.collect()

    return X_train, X_test, y_train, y_test, selected_names


if __name__ == "__main__":
    print("=== UNSW-NB15 leakage-free feature engineering ===")
    unsw = pd.read_parquet(PROCESSED_DIR / "unsw_nb15_clean.parquet")
    X_train, X_test, y_train, y_test, names_unsw, _ = prepare_unsw_train_test(unsw)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print("Selected features:", names_unsw)
    np.save(PROCESSED_DIR / "unsw_X_train.npy", X_train)
    np.save(PROCESSED_DIR / "unsw_X_test.npy", X_test)
    np.save(PROCESSED_DIR / "unsw_y_train.npy", y_train)
    np.save(PROCESSED_DIR / "unsw_y_test.npy", y_test)
    with open(PROCESSED_DIR / "unsw_selected_features.txt", "w") as f:
        f.write("\n".join(names_unsw))
    del unsw, X_train, X_test, y_train, y_test
    gc.collect()

    print("\n=== CIC-IDS2018 leakage-free feature engineering ===")
    X_train, X_test, y_train, y_test, names_cic = prepare_cic_train_test(PROCESSED_DIR / "cic_ids2018_clean.parquet")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print("Selected features:", names_cic)
    np.save(PROCESSED_DIR / "cic_X_train.npy", X_train)
    np.save(PROCESSED_DIR / "cic_X_test.npy", X_test)
    np.save(PROCESSED_DIR / "cic_y_train.npy", y_train)
    np.save(PROCESSED_DIR / "cic_y_test.npy", y_test)
    with open(PROCESSED_DIR / "cic_selected_features.txt", "w") as f:
        f.write("\n".join(names_cic))
