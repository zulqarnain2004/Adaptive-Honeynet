"""
Adaptive Deception Mesh — Common Feature Mapping
For cross-dataset validation (NFR-8). See earlier design notes: UNSW-NB15
(Argus/Bro) and CIC-IDS2018 (CICFlowMeter) don't share a native schema.
"""

import pandas as pd

COMMON_FEATURE_MAP = {
    "protocol":            {"unsw": "proto",  "cic": "Protocol"},
    "duration_sec":         {"unsw": "dur",    "cic": "Flow Duration"},
    "total_fwd_packets":    {"unsw": "Spkts",  "cic": "Total Fwd Packets"},
    "total_bwd_packets":    {"unsw": "Dpkts",  "cic": "Total Backward Packets"},
    "total_fwd_bytes":      {"unsw": "sbytes", "cic": "Fwd Packets Length Total"},
    "total_bwd_bytes":      {"unsw": "dbytes", "cic": "Bwd Packets Length Total"},
    "fwd_mean_pkt_size":    {"unsw": "smeansz","cic": "Avg Fwd Segment Size"},
    "bwd_mean_pkt_size":    {"unsw": "dmeansz","cic": "Avg Bwd Segment Size"},
    "fwd_iat_mean_ms":      {"unsw": "Sintpkt","cic": "Fwd IAT Mean"},
    "bwd_iat_mean_ms":      {"unsw": "Dintpkt","cic": "Bwd IAT Mean"},
}

IANA_PROTOCOL_MAP = {6: "tcp", 17: "udp", 1: "icmp"}


def _harmonize_protocol_unsw(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.lower()
    return s.where(s.isin(["tcp", "udp", "icmp"]), other="other")


def _harmonize_protocol_cic(series: pd.Series) -> pd.Series:
    return series.map(IANA_PROTOCOL_MAP).fillna("other")


def extract_common_features_unsw(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for common_name, cols in COMMON_FEATURE_MAP.items():
        out[common_name] = df[cols["unsw"]]
    out["protocol"] = _harmonize_protocol_unsw(out["protocol"])
    out["Label"] = df["Label"].astype("int8")
    return out


def extract_common_features_cic(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for common_name, cols in COMMON_FEATURE_MAP.items():
        out[common_name] = df[cols["cic"]]
    out["protocol"] = _harmonize_protocol_cic(out["protocol"])
    out["duration_sec"] = out["duration_sec"] / 1_000_000.0
    out["fwd_iat_mean_ms"] = out["fwd_iat_mean_ms"] / 1_000.0
    out["bwd_iat_mean_ms"] = out["bwd_iat_mean_ms"] / 1_000.0
    out["Label"] = df["label_binary"].astype("int8")
    return out
