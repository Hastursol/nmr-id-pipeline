"""When can an identification be trusted? (RQ5)

All functions work on the score matrix (spectra x library compounds), so they can be
used for all four methods.

Conformal prediction: spectra with known answers set a score threshold t.  The answer is
every compound that scores at least t.  It contains the right compound with probability
1 - alpha or more, as long as new spectra resemble the known ones.
See Vovk et al. (2005), Sadinle et al. (2019), Angelopoulos and Bates (2023).

Out of library: if no compound reaches t, the compound is probably not in the library.

Near misses: are the wrong answers similar molecules?  Similarity is the Tanimoto
coefficient of Morgan fingerprints.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


# ------------------------------------------------------------ conformal core
def conformal_threshold(true_scores: np.ndarray, alpha: float) -> float:
    """Score threshold t that keeps the true compound with probability >= 1 - alpha.

    With n known scores, t is the ceil((n + 1)(1 - alpha))-th largest.  If n is too small
    for that, every compound is included.
    """
    s = np.sort(np.asarray(true_scores, float))[::-1]  # descending
    n = len(s)
    if n == 0:
        raise ValueError("empty calibration set")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return -np.inf
    return float(s[k - 1])


def prediction_sets(S: np.ndarray, t: float) -> np.ndarray:
    """True where a compound scores at least t."""
    return S >= t


def set_metrics(S: np.ndarray, y: np.ndarray | None, t: float) -> dict:
    """Coverage and size of the sets.  Without ``y`` only the sizes are returned."""
    sets = prediction_sets(S, t)
    size = sets.sum(axis=1)
    out = {
        "mean_size": float(size.mean()) if len(size) else float("nan"),
        "median_size": float(np.median(size)) if len(size) else float("nan"),
        "empty": float(np.mean(size == 0)) if len(size) else float("nan"),
        "singleton": float(np.mean(size == 1)) if len(size) else float("nan"),
    }
    if y is not None:
        covered = sets[np.arange(len(y)), y]
        out["coverage"] = float(covered.mean()) if len(y) else float("nan")
        single = size == 1
        out["singleton_correct"] = float(covered[single].mean()) if single.any() else float("nan")
    return out


def _true_scores(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    return S[np.arange(len(y)), y]


def calibration_splits(n: int, n_trials: int, cal_frac: float = 0.5, seed: int = 0):
    """Random calibration / test halves of n spectra (repeated)."""
    rng = np.random.default_rng(seed)
    n_cal = int(round(cal_frac * n))
    for _ in range(n_trials):
        perm = rng.permutation(n)
        yield perm[:n_cal], perm[n_cal:]


def conformal_trials(S: np.ndarray, y: np.ndarray, alphas, n_trials: int = 100,
                     cal_frac: float = 0.5, seed: int = 0,
                     shifted: dict | None = None) -> pd.DataFrame:
    """Calibrate on a random half of the spectra, test on the other half, and repeat.

    ``shifted`` adds test conditions as (scores, labels, paired).  With ``paired`` the rows
    are changed copies of the same spectra, so only the test half is used.
    The threshold always comes from the unchanged spectra.
    """
    rows = []
    for trial, (cal, ev) in enumerate(calibration_splits(len(y), n_trials, cal_frac, seed)):
        cal_true = _true_scores(S[cal], y[cal])
        for alpha in alphas:
            t = conformal_threshold(cal_true, alpha)
            rows.append({"trial": trial, "alpha": alpha, "condition": "clean", "threshold": t,
                         **set_metrics(S[ev], y[ev], t)})
            for name, (Sc, yc, paired) in (shifted or {}).items():
                Se, ye = (Sc[ev], yc[ev]) if paired else (Sc, yc)
                rows.append({"trial": trial, "alpha": alpha, "condition": name, "threshold": t,
                             **set_metrics(Se, ye, t)})
    return pd.DataFrame(rows)


def summarise_trials(df: pd.DataFrame, by=("alpha", "condition")) -> pd.DataFrame:
    """Mean and standard deviation over trials."""
    by = [b for b in by if b in df.columns]
    num = df.drop(columns=["trial"]).groupby(by, sort=False)
    mean = num.mean().reset_index()
    std = num.std().reset_index()
    for c in ("coverage", "mean_size", "empty", "singleton", "ood_empty", "ood_singleton"):
        if c in std:
            mean[c + "_std"] = std[c]
    return mean


# --------------------------------------------------------- out of library
def max_score_auroc(S_in: np.ndarray, S_out: np.ndarray) -> float:
    """AUROC of the best score for telling library compounds from unknown ones."""
    if len(S_in) == 0 or len(S_out) == 0:
        return float("nan")
    scores = np.concatenate([S_in.max(axis=1), S_out.max(axis=1)])
    labels = np.concatenate([np.ones(len(S_in)), np.zeros(len(S_out))])
    return float(roc_auc_score(labels, scores))


def out_of_library_trials(S_in: np.ndarray, y_in: np.ndarray, S_out: np.ndarray, alphas,
                          n_trials: int = 100, cal_frac: float = 0.5, seed: int = 0) -> pd.DataFrame:
    """Test the sets with compounds that are not in the library.

    ``S_in`` holds spectra of library compounds and ``S_out`` of removed ones.  Half of
    ``S_in`` sets the threshold.  For ``S_out`` an empty set is the right answer.
    """
    rows = []
    for trial, (cal, ev) in enumerate(calibration_splits(len(y_in), n_trials, cal_frac, seed)):
        cal_true = _true_scores(S_in[cal], y_in[cal])
        for alpha in alphas:
            t = conformal_threshold(cal_true, alpha)
            m_in = set_metrics(S_in[ev], y_in[ev], t)
            m_out = set_metrics(S_out, None, t)
            rows.append({"trial": trial, "alpha": alpha, "threshold": t,
                         "coverage": m_in["coverage"], "empty": m_in["empty"],
                         "mean_size": m_in["mean_size"],
                         "ood_empty": m_out["empty"], "ood_singleton": m_out["singleton"],
                         "ood_mean_size": m_out["mean_size"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------- structural similarity
def tanimoto_matrix(smiles: list[str], radius: int = 2, n_bits: int = 2048) -> np.ndarray | None:
    """Tanimoto similarity of all pairs; None if RDKit or SMILES are missing."""
    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
    except Exception:  # pragma: no cover
        return None
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            return None
        fps.append(gen.GetFingerprint(mol))
    K = len(fps)
    M = np.eye(K, dtype=np.float32)
    for i in range(K):
        M[i, :] = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
    return M


def family_matrix(families) -> np.ndarray:
    """1 if two synthetic compounds come from the same parent, else 0."""
    f = np.asarray(families)
    return (f[:, None] == f[None, :]).astype(np.float32)


def structural_similarity(ds) -> tuple[np.ndarray | None, str]:
    """Similarity between library compounds, and the name of the measure."""
    smiles = [str(s) for s in ds.smiles]
    if all(smiles):
        M = tanimoto_matrix(smiles)
        if M is not None:
            return M, "tanimoto"
    fam = (ds.info or {}).get("family")
    if fam is not None and len(fam) == ds.n_classes:
        return family_matrix(fam), "family"
    return None, "none"


def near_miss(y: np.ndarray, pred: np.ndarray, sim: np.ndarray, analogue_threshold: float = 0.5) -> dict:
    """How similar are the wrong answers to the true compound?

    Also gives the values for a random wrong answer, and the mean percentile of the wrong
    answer when all compounds are sorted by similarity (50 = random, 100 = most similar).
    """
    wrong = np.flatnonzero(pred != y)
    K = sim.shape[0]
    off = ~np.eye(K, dtype=bool)
    base_sim = sim[off].reshape(K, K - 1)  # similarity of each compound to every other one
    out = {"n_errors": int(len(wrong)),
           "baseline_mean_similarity": float(base_sim.mean()),
           "baseline_analogue_share": float((base_sim >= analogue_threshold).mean())}
    if len(wrong) == 0:
        out.update(mean_similarity=float("nan"), analogue_share=float("nan"), mean_percentile=float("nan"))
        return out
    t, p = y[wrong], pred[wrong]
    s = sim[t, p]
    pct = []
    for ti, si in zip(t, s):
        others = base_sim[ti]
        # mid-rank percentile: ties count half, so a random pick averages 50
        pct.append(100.0 * (np.mean(others < si) + 0.5 * np.mean(others == si)))
    out.update(mean_similarity=float(s.mean()), analogue_share=float((s >= analogue_threshold).mean()),
               mean_percentile=float(np.mean(pct)))
    return out


def set_analogue_share(S: np.ndarray, y: np.ndarray, t: float, sim: np.ndarray,
                       analogue_threshold: float = 0.5) -> float:
    """Share of the extra (wrong) members of the prediction sets that are analogues of the truth."""
    sets = prediction_sets(S, t)
    sets[np.arange(len(y)), y] = False
    rows, cols = np.nonzero(sets)
    if len(rows) == 0:
        return float("nan")
    return float((sim[y[rows], cols] >= analogue_threshold).mean())
