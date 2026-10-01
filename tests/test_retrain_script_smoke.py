"""
Smoke test for src.retrain_with_improvements — doesn't run main() (which
needs real processed parquet files), but verifies the helper functions
(to_numeric_matrix, evaluate) work correctly against data shaped like
what load_common_dataframe() + add_behavior_features() would produce.
This catches wiring bugs (column mismatches, wrong feature counts)
before you spend real time running the full script on real data.
"""

import numpy as np
import pandas as pd
import pytest

from src.behavior_features import add_behavior_features
from src.common_features import COMMON_FEATURE_MAP
from src.retrain_with_improvements import to_numeric_matrix, evaluate
from src.ensemble_classifier import StackedEnsembleClassifier


def _make_fake_common_df(n=200, seed=0):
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


def test_to_numeric_matrix_shapes_and_excludes_protocol():
    df = add_behavior_features(_make_fake_common_df())
    X, y, feature_cols = to_numeric_matrix(df)

    expected_n_features = (len(COMMON_FEATURE_MAP) - 1) + 9  # minus protocol, plus 9 behavior features
    assert X.shape == (len(df), expected_n_features)
    assert y.shape == (len(df),)
    assert "protocol" not in feature_cols
    assert np.isfinite(X).all()


def test_to_numeric_matrix_consistent_columns_across_two_dataframes():
    """The real script builds X_unsw and X_cic from separately-loaded
    DataFrames — this checks their feature_cols always come out
    identical/ordered the same way, which is required for cross-dataset
    comparison to be valid."""
    df_a = add_behavior_features(_make_fake_common_df(seed=1))
    df_b = add_behavior_features(_make_fake_common_df(seed=2))
    _, _, cols_a = to_numeric_matrix(df_a)
    _, _, cols_b = to_numeric_matrix(df_b)
    assert cols_a == cols_b


def test_evaluate_returns_expected_metric_keys():
    rng = np.random.RandomState(0)
    X = rng.randn(300, 6).astype("float32")
    y = ((X[:, 0] + rng.randn(300) * 0.2) > 0).astype("int8")

    model = StackedEnsembleClassifier(n_folds=3)
    model.fit(X, y, verbose=False)
    metrics = evaluate(model, X, y)

    for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0
