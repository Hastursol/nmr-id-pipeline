"""Tests for RQ5: prediction sets, out-of-library detection and near misses."""
import numpy as np
import pytest

from nmrid.reliability import (conformal_threshold, conformal_trials, family_matrix, max_score_auroc,
                               near_miss, out_of_library_trials, set_analogue_share, set_metrics,
                               tanimoto_matrix)


def _toy_scores(n, k, rng, signal=2.0):
    y = rng.integers(0, k, n)
    S = rng.normal(0, 1, (n, k))
    S[np.arange(n), y] += signal
    return S, y


def test_threshold_order_statistic():
    s = np.arange(1, 20)  # 19 calibration scores 1..19
    # n = 19, alpha = 0.1: k = ceil(20 * 0.9) = 18 -> 18th largest score = 2
    assert conformal_threshold(s, 0.10) == 2.0
    # alpha too small for n: every compound is included
    assert conformal_threshold(s[:5], 0.01) == -np.inf


def test_marginal_coverage_guarantee():
    rng = np.random.default_rng(0)
    alpha, covs = 0.1, []
    for _ in range(300):
        S, y = _toy_scores(400, 30, rng, signal=1.5)
        t = conformal_threshold(S[:200][np.arange(200), y[:200]], alpha)
        covs.append(set_metrics(S[200:], y[200:], t)["coverage"])
    mean = np.mean(covs)
    assert mean >= 1 - alpha - 0.01  # valid ...
    assert mean <= 1 - alpha + 1 / 201 + 0.01  # ... and not much larger than needed


def test_set_metrics_and_empty_sets():
    S = np.array([[0.9, 0.1, 0.0], [0.2, 0.3, 0.1], [0.6, 0.7, 0.0]])
    y = np.array([0, 1, 1])
    m = set_metrics(S, y, 0.5)
    assert m["coverage"] == pytest.approx(2 / 3)
    assert m["empty"] == pytest.approx(1 / 3)
    assert m["singleton"] == pytest.approx(1 / 3)
    assert m["mean_size"] == pytest.approx(1.0)
    assert m["singleton_correct"] == 1.0


def test_conformal_trials_shapes():
    rng = np.random.default_rng(1)
    S, y = _toy_scores(200, 10, rng)
    Sn = S + rng.normal(0, 1.0, S.shape)
    df = conformal_trials(S, y, [0.05, 0.1], n_trials=5, shifted={"noisy": (Sn, y, True)})
    assert len(df) == 5 * 2 * 2
    assert set(df.condition) == {"clean", "noisy"}


def test_out_of_library_detection():
    rng = np.random.default_rng(2)
    S_in, y_in = _toy_scores(300, 20, rng, signal=4.0)
    S_out = rng.normal(0, 1, (300, 20))  # no compound stands out
    assert max_score_auroc(S_in, S_out) > 0.9
    df = out_of_library_trials(S_in, y_in, S_out, [0.05], n_trials=10)
    assert df.coverage.mean() > 0.9
    assert df.ood_empty.mean() > 0.5


def test_near_miss_percentiles():
    sim = np.array([[1.0, 0.9, 0.1, 0.2],
                    [0.9, 1.0, 0.2, 0.1],
                    [0.1, 0.2, 1.0, 0.8],
                    [0.2, 0.1, 0.8, 1.0]])
    y = np.array([0, 1, 2, 3])
    nearest = near_miss(y, np.array([1, 0, 3, 2]), sim)
    assert nearest["mean_percentile"] == pytest.approx(100 * (2 / 3 + 0.5 / 3))
    assert nearest["analogue_share"] == 1.0
    far = near_miss(y, np.array([2, 3, 0, 1]), sim)
    assert far["analogue_share"] == 0.0
    assert far["mean_percentile"] < 30
    S = np.eye(4) + 0.6 * (sim > 0.5) * (1 - np.eye(4))
    assert set_analogue_share(S, y, 0.5, sim) == 1.0


def test_family_and_tanimoto():
    F = family_matrix([0, 0, 1])
    assert F[0, 1] == 1 and F[0, 2] == 0
    M = tanimoto_matrix(["CCO", "CCO", "c1ccccc1"])
    if M is None:
        pytest.skip("RDKit not installed")
    assert M[0, 1] == pytest.approx(1.0)
    assert M[0, 2] < 0.3


def test_cluster_bootstrap_interval_covers_mean():
    from nmrid.stats import cluster_bootstrap, interval, topk_correct
    rng = np.random.default_rng(3)
    clusters = np.repeat(np.arange(100), 3)
    v = (rng.random(300) < 0.8).astype(float)
    reps = cluster_bootstrap({"m": v, "same": v}, clusters, n_boot=500)
    lo, hi = interval(reps["m"])
    assert lo < v.mean() < hi
    assert np.allclose(reps["m"], reps["same"])  # same draws for every model
    S = np.array([[0.9, 0.1, 0.0], [0.2, 0.3, 0.5]])
    assert list(topk_correct(S, np.array([0, 1]), 1)) == [1.0, 0.0]
    assert list(topk_correct(S, np.array([0, 1]), 2)) == [1.0, 1.0]
