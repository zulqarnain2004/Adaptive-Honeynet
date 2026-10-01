"""
Adaptive Deception Mesh — Attack-Behavior-Based Feature Engineering
(Improvement 2, post-Phase 3)

The original feature_engineering.py selects the top-k features per
dataset via mutual information over each dataset's NATIVE columns
(UNSW-NB15's Argus/Bro fields, CIC-IDS2018's CICFlowMeter fields). Those
selected features tend to be dataset-specific statistical artifacts
(e.g. raw byte/packet counts whose scale and even sign of relationship
to the label differ across capture tools and traffic mixes — this is
exactly what cross_dataset_findings.txt found).

This module instead derives features from the COMMON feature set
(common_features.py's 10 shared fields, already unit-harmonized) that
describe attack *behavior* — ratios and shape descriptors that are more
likely to hold similar meaning regardless of which tool captured the
flow. These are meant to sit ALONGSIDE the common features (not replace
them), giving the classifier behavior-level signal in addition to raw
harmonized volumes.

All features operate row-wise on the DataFrame produced by
extract_common_features_unsw() / extract_common_features_cic() in
common_features.py, so they apply identically to both datasets.
"""

import numpy as np
import pandas as pd

BEHAVIOR_FEATURE_NAMES = [
    "fwd_bwd_packet_ratio",
    "fwd_bwd_byte_ratio",
    "bytes_per_packet_fwd",
    "bytes_per_packet_bwd",
    "packets_per_sec",
    "bytes_per_sec",
    "iat_asymmetry",
    "size_asymmetry",
    "fwd_iat_burstiness",
]


def _safe_div(numerator: pd.Series, denominator: pd.Series, fill: float = 0.0) -> pd.Series:
    denom = denominator.replace(0, np.nan)
    result = (numerator / denom).replace([np.inf, -np.inf], np.nan)
    return result.fillna(fill)


BEHAVIOR_FILL_KEYS = [
    "fwd_bwd_packet_ratio",
    "fwd_bwd_byte_ratio",
    "packets_per_sec",
    "bytes_per_sec",
]


def behavior_fill_values(common_df: pd.DataFrame) -> dict:
    total_packets = common_df["total_fwd_packets"] + common_df["total_bwd_packets"]
    total_bytes = common_df["total_fwd_bytes"] + common_df["total_bwd_bytes"]
    return {
        "fwd_bwd_packet_ratio": float(common_df["total_fwd_packets"].median()),
        "fwd_bwd_byte_ratio": float(common_df["total_fwd_bytes"].median()),
        "packets_per_sec": float(total_packets.median()),
        "bytes_per_sec": float(total_bytes.median()),
    }


def add_behavior_features(common_df: pd.DataFrame, fill_values: dict = None) -> pd.DataFrame:
    """
    Takes the output of extract_common_features_unsw/cic (a DataFrame with
    the 10 COMMON_FEATURE_MAP columns + protocol + Label) and appends
    behavior-based columns. Returns a new DataFrame (input not mutated).
    """
    df = common_df.copy()
    fills = fill_values if fill_values is not None else behavior_fill_values(df)
    missing_keys = [k for k in BEHAVIOR_FILL_KEYS if k not in fills]
    if missing_keys:
        raise ValueError(f"fill_values missing keys: {missing_keys}")

    # Directional balance: attacks (especially floods/scans) often skew
    # heavily one-directional in a way legitimate sessions don't.
    df["fwd_bwd_packet_ratio"] = _safe_div(df["total_fwd_packets"], df["total_bwd_packets"], fill=fills["fwd_bwd_packet_ratio"])
    df["fwd_bwd_byte_ratio"] = _safe_div(df["total_fwd_bytes"], df["total_bwd_bytes"], fill=fills["fwd_bwd_byte_ratio"])

    # Per-packet payload shape: distinguishes small-packet scans/floods
    # from bulk-transfer-like traffic, independent of absolute volume.
    df["bytes_per_packet_fwd"] = _safe_div(df["total_fwd_bytes"], df["total_fwd_packets"])
    df["bytes_per_packet_bwd"] = _safe_div(df["total_bwd_bytes"], df["total_bwd_packets"])

    # Rate features: volume normalized by duration, which is closer to
    # "how aggressive is this flow" than raw counts (raw counts are what
    # showed the inverted cross-dataset relationship).
    total_packets = df["total_fwd_packets"] + df["total_bwd_packets"]
    total_bytes = df["total_fwd_bytes"] + df["total_bwd_bytes"]
    df["packets_per_sec"] = _safe_div(total_packets, df["duration_sec"], fill=fills["packets_per_sec"])
    df["bytes_per_sec"] = _safe_div(total_bytes, df["duration_sec"], fill=fills["bytes_per_sec"])

    # Timing/size asymmetry: how differently the forward and backward
    # directions of the flow behave — automated/scripted attack traffic
    # tends to be far more symmetric or far more skewed than organic
    # human-driven sessions, in a way that's scale-independent.
    df["iat_asymmetry"] = _safe_div(
        (df["fwd_iat_mean_ms"] - df["bwd_iat_mean_ms"]).abs(),
        (df["fwd_iat_mean_ms"] + df["bwd_iat_mean_ms"]),
    )
    df["size_asymmetry"] = _safe_div(
        (df["fwd_mean_pkt_size"] - df["bwd_mean_pkt_size"]).abs(),
        (df["fwd_mean_pkt_size"] + df["bwd_mean_pkt_size"]),
    )

    # Burstiness proxy: packet count relative to mean inter-arrival time —
    # high packet count with low mean IAT indicates bursty/automated
    # sending, a behavioral signature rather than a volume signature.
    df["fwd_iat_burstiness"] = _safe_div(df["total_fwd_packets"], (df["fwd_iat_mean_ms"] + 1.0))

    return df


def select_stable_features(
    X: np.ndarray, y: np.ndarray, feature_names: list,
    n_folds: int = 5, top_k: int = 20, random_state: int = 42,
):
    """
    Re-run of mutual-information feature selection with a stability check
    across folds, per improvement 2's "importance stability" requirement.

    Computes MI-based importance independently on each of n_folds
    stratified subsets, ranks features within each fold, then keeps the
    top_k features by MEAN RANK across folds (more robust than a single
    full-data MI score, which can be dominated by one fold's quirks).

    Returns (selected_names, stability_report) where stability_report
    maps each candidate feature to its rank standard deviation across
    folds (lower = more stable — a feature that's useful regardless of
    which subset of data you look at).
    """
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    rank_matrix = np.zeros((n_folds, len(feature_names)))

    for fold_i, (idx, _) in enumerate(skf.split(X, y)):
        mi_scores = mutual_info_classif(X[idx], y[idx], random_state=random_state, n_jobs=1)
        ranks = np.argsort(np.argsort(-mi_scores))  # 0 = best
        rank_matrix[fold_i] = ranks

    mean_rank = rank_matrix.mean(axis=0)
    std_rank = rank_matrix.std(axis=0)

    order = np.argsort(mean_rank)
    top_k = min(top_k, len(feature_names))
    selected_idx = order[:top_k]
    selected_names = [feature_names[i] for i in selected_idx]

    stability_report = {
        feature_names[i]: {"mean_rank": float(mean_rank[i]), "rank_std": float(std_rank[i])}
        for i in range(len(feature_names))
    }
    return selected_names, stability_report
