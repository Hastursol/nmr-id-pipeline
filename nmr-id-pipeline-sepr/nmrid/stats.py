"""Confidence intervals for the accuracies (cluster bootstrap).

Spectra of the same compound are not independent, so whole compounds are resampled
instead of single spectra.
"""
from __future__ import annotations

import numpy as np


def cluster_bootstrap(correct: dict[str, np.ndarray], clusters: np.ndarray, n_boot: int = 2000,
                      seed: int = 0) -> dict[str, np.ndarray]:
    """Resample the compounds and return ``n_boot`` mean values per method.

    ``correct`` has a 0/1 vector per method and ``clusters`` the compound of each
    spectrum.  All methods use the same draws, so they can be compared directly.
    """
    clusters = np.asarray(clusters)
    _, inv = np.unique(clusters, return_inverse=True)
    G = inv.max() + 1
    counts = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(float)  # draws per compound
    total = W @ counts
    out = {}
    for name, v in correct.items():
        sums = np.bincount(inv, weights=np.asarray(v, float), minlength=G)
        out[name] = (W @ sums) / np.maximum(total, 1.0)
    return out


def interval(replicates: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval."""
    a = (1.0 - level) / 2.0
    return float(np.quantile(replicates, a)), float(np.quantile(replicates, 1.0 - a))


def topk_correct(S: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """1 where the true compound is among the k highest scores."""
    if k == 1:
        return (S.argmax(axis=1) == y).astype(float)
    top = np.argpartition(-S, kth=min(k, S.shape[1]) - 1, axis=1)[:, :k]
    return (top == y[:, None]).any(axis=1).astype(float)
