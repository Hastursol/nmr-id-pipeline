"""Search the library for one measured spectrum.

With ``alpha`` the result also marks the compounds in the prediction set.  An empty set
means that no library compound fits well enough.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import TEST
from .evaluate import cosine_scores, scores_cnn, scores_rf, scores_siamese
from .features import extract_features
from .reliability import conformal_threshold


def rank_library(spectrum: np.ndarray, runner, model_key: str = "siamese", seed: int = 0,
                 top: int = 10, alpha: float | None = None) -> pd.DataFrame:
    ds = runner.ds
    X = spectrum[None, :].astype(np.float32)
    if model_key == "cosine":
        s = cosine_scores(X, ds.refs)[0]
    elif model_key == "rf":
        rf, _ = runner.rf(seed)
        s = scores_rf(rf, extract_features(X, ds.grid), ds.n_classes)[0]
    elif model_key == "cnn":
        cnn, _ = runner.cnn(seed)
        s = scores_cnn(cnn, X, runner.device)[0]
    elif model_key == "siamese":
        sia, _ = runner.siamese(seed)
        s = scores_siamese(sia, X, ds.refs, runner.device, runner.cfg["siamese"]["loss"])[0]
    else:
        raise ValueError(model_key)
    order = np.argsort(-s)[:top]
    out = pd.DataFrame({
        "rank": np.arange(1, len(order) + 1),
        "compound": [ds.names[i] for i in order],
        "smiles": [ds.smiles[i] for i in order],
        "key": [ds.keys[i] for i in order],
        "score": s[order],
    })
    if alpha is not None:
        X_cal, y_cal = ds.closed_set(TEST)
        S_cal, _ = runner.scores(model_key, X_cal, seed)
        t = conformal_threshold(S_cal[np.arange(len(y_cal)), y_cal], alpha)
        out["in_set"] = out["score"] >= t
        out.attrs.update(threshold=t, set_size=int(np.sum(s >= t)), alpha=alpha)
    return out
