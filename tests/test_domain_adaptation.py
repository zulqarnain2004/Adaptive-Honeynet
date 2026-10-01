import numpy as np
import pytest

from src.domain_adaptation import (
    PerSourceStandardizer, coral_align, build_harmonized_training_set,
)


def _make_shifted_domains(seed=0, n=500, d=6):
    rng = np.random.RandomState(seed)
    # Source domain: standard normal
    X_a = rng.normal(loc=0.0, scale=1.0, size=(n, d))
    # Target domain: different scale/offset AND different correlation
    # structure (mixes features together) — mimics UNSW vs CIC divergence.
    mix = rng.normal(size=(d, d))
    X_b = rng.normal(loc=5.0, scale=3.0, size=(n, d)) @ mix
    return X_a.astype("float32"), X_b.astype("float32")


def test_per_source_standardizer_zero_mean_unit_var():
    X_a, X_b = _make_shifted_domains()
    std = PerSourceStandardizer()
    Xa_t = std.fit_transform(X_a, source="a")
    Xb_t = std.fit_transform(X_b, source="b")
    assert np.allclose(Xa_t.mean(axis=0), 0, atol=1e-5)
    assert np.allclose(Xa_t.std(axis=0), 1, atol=1e-5)
    assert np.allclose(Xb_t.mean(axis=0), 0, atol=1e-5)
    assert np.allclose(Xb_t.std(axis=0), 1, atol=1e-5)


def test_standardizer_requires_fit_before_transform():
    std = PerSourceStandardizer()
    with pytest.raises(ValueError):
        std.transform(np.zeros((5, 3)), source="unknown")


def test_coral_align_reduces_covariance_distance():
    X_a, X_b = _make_shifted_domains()
    std = PerSourceStandardizer()
    Xa_std = std.fit_transform(X_a, source="a")
    Xb_std = std.fit_transform(X_b, source="b")

    cov_before = np.cov(Xa_std, rowvar=False)
    cov_target = np.cov(Xb_std, rowvar=False)
    dist_before = np.linalg.norm(cov_before - cov_target)

    Xa_aligned = coral_align(Xa_std, Xb_std)
    cov_after = np.cov(Xa_aligned, rowvar=False)
    dist_after = np.linalg.norm(cov_after - cov_target)

    # CORAL should bring the source covariance much closer to the target's
    assert dist_after < dist_before * 0.1


def test_build_harmonized_training_set_shapes_and_directions():
    X_a, X_b = _make_shifted_domains(n=300)
    y_a = np.random.RandomState(1).randint(0, 2, size=300).astype("int8")
    y_b = np.random.RandomState(2).randint(0, 2, size=300).astype("int8")

    for direction in ["unsw_to_cic", "cic_to_unsw", "mutual"]:
        X_merged, y_merged, standardizer = build_harmonized_training_set(
            X_a, y_a, X_b, y_b, align_direction=direction,
        )
        assert X_merged.shape == (600, X_a.shape[1])
        assert y_merged.shape == (600,)
        assert set(np.unique(y_merged)).issubset({0, 1})
        # standardizer must be reusable on new data from either source
        transformed = standardizer.transform(X_a[:10], source="unsw")
        assert transformed.shape == (10, X_a.shape[1])


def test_coral_cannot_fix_sign_inverted_label_relationship():
    """
    Documents a real, tested limitation (see results/cross_dataset_findings.txt):
    CORAL aligns feature CO-VARIANCE across domains, not feature-to-LABEL
    relationships. When a feature's relationship to the label has opposite
    sign in each domain (the actual UNSW-NB15/CIC-IDS2018 finding), CORAL
    alignment does not recover cross-domain generalization — this test
    reproduces that failure mode on synthetic data and confirms alignment
    doesn't help, so a regression here would be a false claim of a fix
    that doesn't work.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    rng = np.random.RandomState(42)
    n, d = 1500, 4

    X_a = rng.normal(0, 1, size=(n, d)).astype("float32")
    y_a = (rng.random(n) < 0.3).astype("int8")
    X_a[:, 0] = np.where(y_a == 1, rng.normal(-1.5, 0.5, n), rng.normal(0.5, 0.5, n))

    X_b = rng.normal(3, 2, size=(n, d)).astype("float32")
    y_b = (rng.random(n) < 0.3).astype("int8")
    X_b[:, 0] = np.where(y_b == 1, rng.normal(6, 1.0, n), rng.normal(2, 1.0, n))  # opposite sign vs. X_a

    std = PerSourceStandardizer()
    Xa_std = std.fit_transform(X_a, source="a")
    Xb_std = std.fit_transform(X_b, source="b")
    Xa_aligned = coral_align(Xa_std, Xb_std)

    clf_baseline = LogisticRegression(max_iter=1000).fit(Xa_std, y_a)
    auc_baseline = roc_auc_score(y_b, clf_baseline.predict_proba(Xb_std)[:, 1])

    clf_aligned = LogisticRegression(max_iter=1000).fit(Xa_aligned, y_a)
    auc_aligned = roc_auc_score(y_b, clf_aligned.predict_proba(Xb_std)[:, 1])

    # Both should be well below random (0.5) — sign inversion makes the
    # model confidently wrong, and CORAL should not have rescued this.
    assert auc_baseline < 0.3
    assert auc_aligned < 0.3


def test_unknown_align_direction_raises():
    X_a, X_b = _make_shifted_domains(n=50)
    y_a = np.zeros(50, dtype="int8")
    y_b = np.zeros(50, dtype="int8")
    with pytest.raises(ValueError):
        build_harmonized_training_set(X_a, y_a, X_b, y_b, align_direction="bogus")
