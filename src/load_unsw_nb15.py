"""
Adaptive Deception Mesh — UNSW-NB15 loader & consolidator
Phase 2, Step 2.
"""

import gc
import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
TMP_DIR = PROCESSED_DIR / "_unsw_parts_tmp"

UNSW_PARTS = ["UNSW-NB15_1.csv", "UNSW-NB15_2.csv", "UNSW-NB15_3.csv", "UNSW-NB15_4.csv"]
FEATURES_FILE = "NUSW-NB15_features.csv"
CATEGORICAL_COLS = ["proto", "state", "service", "attack_cat"]
DROP_COLS = ["srcip", "dstip"]


def get_column_names() -> list:
    feat = pd.read_csv(RAW_DIR / FEATURES_FILE, encoding="latin1")
    return feat["Name"].str.strip().tolist()


def _parse_port(value) -> float:
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    try:
        if s.lower().startswith("0x"):
            return int(s, 16)
        return int(float(s))
    except (ValueError, TypeError):
        return np.nan


def _clean_part(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    for c in ["sport", "dsport"]:
        if c in df.columns:
            df[c] = df[c].apply(_parse_port)
            df[c] = df[c].fillna(-1).astype("int32")

    if "attack_cat" in df.columns:
        df["attack_cat"] = df["attack_cat"].fillna("Normal")
        df["attack_cat"] = df["attack_cat"].astype(str).str.strip()
        df["attack_cat"] = df["attack_cat"].replace(
            {"": "Normal", "-": "Normal", "nan": "Normal", "Backdoors": "Backdoor"}
        )

    for c in ["proto", "state", "service"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()

    if "Label" in df.columns:
        df["Label"] = pd.to_numeric(df["Label"], errors="coerce").fillna(0).astype("int8")

    for c in df.columns:
        if c in CATEGORICAL_COLS or c == "Label":
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df[c] = pd.to_numeric(df[c], downcast="integer")
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="float")

    return df


def build_processed_dataset() -> Path:
    col_names = get_column_names()
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    part_paths = []
    for part in UNSW_PARTS:
        path = RAW_DIR / part
        print(f"Processing {part} ...")
        df = pd.read_csv(path, header=None, names=col_names, encoding="latin1", low_memory=False)
        df = _clean_part(df)
        tmp_path = TMP_DIR / f"{part.replace('.csv', '')}.parquet"
        df.to_parquet(tmp_path, index=False)
        part_paths.append(tmp_path)
        print(f"  -> {df.shape[0]:,} rows, saved to {tmp_path.name}")
        del df
        gc.collect()

    print("\nConcatenating cleaned parts...")
    frames = [pd.read_parquet(p) for p in part_paths]
    full = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()

    print(f"UNSW-NB15 consolidated: {full.shape[0]:,} rows x {full.shape[1]} cols")

    before = full.shape[0]
    full = full.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {before - full.shape[0]:,} duplicate rows -> {full.shape[0]:,} rows remain")

    for c in CATEGORICAL_COLS:
        if c in full.columns:
            full[c] = full[c].astype("category")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "unsw_nb15_clean.parquet"
    full.to_parquet(out_path, index=False)
    print(f"Saved final cleaned dataset to: {out_path}")
    summarize(full)
    return out_path


def summarize(df: pd.DataFrame) -> None:
    print("\n--- UNSW-NB15 Summary ---")
    print(f"Shape: {df.shape}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Total nulls: {df.isnull().sum().sum()}")
    if "Label" in df.columns:
        print("\nLabel distribution:")
        print(df["Label"].value_counts())


if __name__ == "__main__":
    build_processed_dataset()
