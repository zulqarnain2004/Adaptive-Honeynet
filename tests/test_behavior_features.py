import numpy as np
import pandas as pd
import pytest

from src.behavior_features import add_behavior_features, select_stable_features, BEHAVIOR_FEATURE_NAMES


def _make_common_df(n=100, seed=0):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        "protocol": rng.choice(["tcp", "udp", "other"], size=n),
        "duration_sec": rng.uniform(0.001, 10, size=n),
        "total_fwd_packets": rng.randint(1, 100, size=n),
        "total_bwd_packets": rng.randint(0, 100, size=n),
        "total_fwd_bytes": rng.uniform(40, 5000, size=n),
        "total_bwd_bytes": rng.uniform(0, 5000, size=n),
        "fwd_mean_pkt_size": rng.uniform(40, 1500, size=n),
        "bwd_mean_pkt_size": rng.uniform(0, 1500, size=n),
        "fwd_iat_mean_ms": rng.uniform(0, 500, size=n),
        "bwd_iat_mean_ms": rng.uniform(0, 500, size=n),
        "Label": rng.randint(0, 2, size=n).astype("int8"),
    })
    return df


def test_add_behavior_features_adds_all_expected_columns():
    df = _make_common_df()
    out = add_behavior_features(df)
    for col in BEHAVIOR_FEATURE_NAMES:
        assert col in out.columns
    # original columns preserved
    assert "Label" in out.columns
    assert len(out) == len(df)


def test_add_behavior_features_does_not_mutate_input():
    df = _make_common_df()
    df_copy = df.copy()
    add_behavior_features(df)
    pd.testing.assert_frame_equal(df, df_copy)


def test_add_behavior_features_handles_zero_division_safely():
    df = _make_common_df(n=20)
    # force some zero denominators
    df.loc[0, "total_bwd_packets"] = 0
    df.loc[1, "total_bwd_bytes"] = 0
    df.loc[2, "duration_sec"] = 0
    df.loc[3, "fwd_iat_mean_ms"] = -1.0  # would only be an issue if unguarded
    out = add_behavior_features(df)
    assert np.isfinite(out[BEHAVIOR_FEATURE_NAMES].values).all()
    assert not out[BEHAVIOR_FEATURE_NAMES].isna().any().any()


def test_select_stable_features_returns_requested_count_and_report():
    rng = np.random.RandomState(42)
    n, d = 400, 15
    X = rng.normal(size=(n, d)).astype("float32")
    # make a few features actually informative
    y = (X[:, 0] + X[:, 1] * 0.5 + rng.normal(scale=0.1, size=n) > 0).astype("int8")
    names = [f"f{i}" for i in range(d)]

    selected, report = select_stable_features(X, y, names, n_folds=3, top_k=5)
    assert len(selected) == 5
    assert set(report.keys()) == set(names)
    for v in report.values():
        assert "mean_rank" in v and "rank_std" in v
    # the informative feature should rank among the selected
    assert "f0" in selected
