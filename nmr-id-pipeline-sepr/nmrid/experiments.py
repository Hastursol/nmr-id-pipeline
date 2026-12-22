"""Runs RQ1-RQ5 and the open-set test.

Trained models are saved in ``results/<run_name>/models`` and reused.  Tables are saved
as CSV and figures as PNG.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import plots
from .augment import add_noise, shift_ppm
from .config import dataset_path, run_dir, save_config
from .dataset import TEST, TRAIN, VAL, NMRDataset
from .evaluate import (confusion_submatrix, cosine_scores, embed_cnn, identification_metrics,
                       most_confused, pair_metrics, scores_cnn, scores_rf, scores_siamese)
from .features import extract_features, feature_groups
from .models import count_parameters
from .stats import cluster_bootstrap, interval, topk_correct
from .reliability import (conformal_threshold, conformal_trials, max_score_auroc, near_miss,
                          out_of_library_trials, set_analogue_share, structural_similarity,
                          summarise_trials)
from .train import get_device, load_torch, save_torch, train_cnn, train_rf, train_siamese

NAMES = {"cosine": "Cosine search (no learning)", "rf": "Random Forest (145 features)",
         "cnn": "1D CNN", "siamese": "Siamese CNN"}


class Runner:
    def __init__(self, cfg: dict, verbose: bool = True):
        self.cfg = cfg
        self.verbose = verbose
        self.out = run_dir(cfg)
        for sub in ("models", "figures", "tables"):
            (self.out / sub).mkdir(exist_ok=True)
        path = dataset_path(cfg)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run `python -m nmrid prepare` first")
        self.ds = NMRDataset.load(path)
        self.device = get_device(cfg.get("device", "auto"))
        self.K = self.ds.n_classes
        self.top_k = tuple(cfg["experiments"]["top_k"])
        self._features: dict = {}
        self._models: dict = {}  # trained models kept in memory, so timing excludes disk loading
        save_config(cfg, self.out / "config.json")
        self._write_environment()
        if not (self.out / "dataset_info.json").exists():  # normally written by `prepare`
            with open(self.out / "dataset_info.json", "w") as fh:
                json.dump(self.ds.info, fh, indent=2)
        self.log(f"dataset: { {k: v for k, v in self.ds.info.items() if k != 'family'} }  device: {self.device}")

    # ------------------------------------------------------------ helpers
    def _write_environment(self) -> None:
        """Save the software and hardware of the run."""
        import os
        import platform

        import sklearn
        import torch

        env = {"python": platform.python_version(), "torch": torch.__version__,
               "sklearn": sklearn.__version__, "numpy": np.__version__, "device": str(self.device),
               "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "platform": platform.platform()}
        try:
            env["memory_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        except (ValueError, OSError, AttributeError):  # pragma: no cover - not available on every OS
            pass
        with open(self.out / "environment.json", "w") as fh:
            json.dump(env, fh, indent=2)

    def log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def table(self, df: pd.DataFrame, name: str) -> Path:
        path = self.out / "tables" / f"{name}.csv"
        df.to_csv(path, index=False)
        return path

    def fig(self, name: str) -> Path:
        return self.out / "figures" / f"{name}.png"

    def train_set(self, frac: float = 1.0):
        return self.ds.closed_set(TRAIN, frac, bool(self.cfg["data"]["include_reference_in_train"]))

    def feats(self, X: np.ndarray, key: str) -> np.ndarray:
        if key not in self._features:
            self._features[key] = extract_features(X, self.ds.grid)
        return self._features[key]

    def _meta_path(self, model_path: Path) -> Path:
        return model_path.with_suffix(model_path.suffix + ".json")

    def _write_meta(self, model_path: Path, **meta) -> None:
        with open(self._meta_path(model_path), "w") as fh:
            json.dump(meta, fh, indent=2)

    def meta(self, model_path: Path) -> dict:
        p = self._meta_path(model_path)
        return json.load(open(p)) if p.exists() else {}

    # --------------------------------------------------------- model cache
    def rf(self, seed: int = 0, frac: float = 1.0, kind: str = "features", tag: str = "",
           classes: np.ndarray | None = None):
        path = self.out / "models" / f"rf_{kind}{tag}_f{frac:g}_s{seed}.joblib"
        if str(path) in self._models:
            return self._models[str(path)], path
        if path.exists():
            self._models[str(path)] = joblib.load(path)
            return self._models[str(path)], path
        X, y = self.train_set(frac)
        if classes is not None:  # out-of-library test: train only on the library compounds
            X, y = X[np.isin(y, classes)], y[np.isin(y, classes)]
        if kind == "features":
            F = self.feats(X, f"train{tag}_f{frac:g}")
        elif kind == "raw":
            F = X
        elif kind == "cnn_embed":
            cnn, _ = self.cnn(seed)
            F = embed_cnn(cnn, X, self.device)
        else:
            raise ValueError(kind)
        self.log(f"training Random Forest ({kind}, fraction {frac:g}, seed {seed}) on {F.shape}")
        t0 = time.perf_counter()
        model = train_rf(F, y, self.cfg, seed)
        secs = time.perf_counter() - t0
        joblib.dump(model, path, compress=3)
        self._write_meta(path, train_seconds=secs, n_train=int(len(y)),
                         model_mb=round(path.stat().st_size / 2**20, 1))
        self._models[str(path)] = model
        return model, path

    def cnn(self, seed: int = 0, frac: float = 1.0, tag: str = "", cfg: dict | None = None,
            classes: np.ndarray | None = None):
        cfg = cfg or self.cfg
        path = self.out / "models" / f"cnn{tag}_f{frac:g}_s{seed}.pt"
        if str(path) in self._models:
            return self._models[str(path)], path
        if path.exists():
            self._models[str(path)], _ = load_torch(path, self.device)
            return self._models[str(path)], path
        X, y = self.train_set(frac)
        Xv, yv = self.ds.closed_set(VAL)
        if classes is not None:  # open-set: train only on the training compounds
            X, y = X[np.isin(y, classes)], y[np.isin(y, classes)]
            Xv, yv = Xv[np.isin(yv, classes)], yv[np.isin(yv, classes)]
        self.log(f"training 1D CNN{tag} (fraction {frac:g}, seed {seed}) on {X.shape}")
        t0 = time.perf_counter()
        model, hist = train_cnn(X, y, Xv, yv, self.K, cfg, self.device, seed, self.verbose)
        secs = time.perf_counter() - t0
        save_torch(model, path, "cnn", self.K, cfg, hist)
        self._write_meta(path, train_seconds=secs, n_train=int(len(y)), params=count_parameters(model),
                         best_epoch=hist["best_epoch"], epochs_run=len(hist["train_loss"]))
        plots.training_curves(hist, self.fig(f"training_cnn{tag}_f{frac:g}_s{seed}"), f"1D CNN{tag} training")
        self._models[str(path)] = model.eval()
        return model, path

    def siamese(self, seed: int = 0, frac: float = 1.0, tag: str = "",
                allowed: np.ndarray | None = None, X_anchor=None, y_anchor=None, X_val=None, y_val=None):
        path = self.out / "models" / f"siamese{tag}_f{frac:g}_s{seed}.pt"
        if str(path) in self._models:
            return self._models[str(path)], path
        if path.exists():
            self._models[str(path)], _ = load_torch(path, self.device)
            return self._models[str(path)], path
        if X_anchor is None:
            X_anchor, y_anchor = self.ds.closed_set(TRAIN, frac, include_reference=False)
            X_val, y_val = self.ds.closed_set(VAL)
        allowed = np.arange(self.K) if allowed is None else allowed
        n_used = int(np.isin(y_anchor, allowed).sum())  # anchors of compounds outside `allowed` are dropped
        self.log(f"training Siamese CNN{tag} (fraction {frac:g}, seed {seed}) on {n_used} anchors "
                 f"of {len(allowed)} compounds")
        t0 = time.perf_counter()
        model, hist = train_siamese(X_anchor, y_anchor, self.ds.refs, allowed, X_val, y_val,
                                    self.cfg, self.device, seed, self.verbose)
        secs = time.perf_counter() - t0
        save_torch(model, path, "siamese", self.K, self.cfg, hist)
        self._write_meta(path, train_seconds=secs, n_anchor=int(len(y_anchor)),
                         params=count_parameters(model), best_epoch=hist["best_epoch"],
                         epochs_run=len(hist["train_loss"]))
        plots.training_curves(hist, self.fig(f"training_siamese{tag}_f{frac:g}_s{seed}"),
                              f"Siamese CNN{tag} training")
        self._models[str(path)] = model.eval()
        return model, path

    def scores(self, model_key: str, X: np.ndarray, seed: int = 0, frac: float = 1.0,
               feat_key: str | None = None) -> tuple[np.ndarray, dict]:
        """Score matrix of one model, plus its training info."""
        if model_key == "cosine":
            return cosine_scores(X, self.ds.refs), {"train_seconds": 0.0, "params": 0}
        if model_key == "rf":
            model, path = self.rf(seed, frac)
            F = self.feats(X, feat_key) if feat_key else extract_features(X, self.ds.grid)
            return scores_rf(model, F, self.K), self.meta(path)
        if model_key == "cnn":
            model, path = self.cnn(seed, frac)
            return scores_cnn(model, X, self.device), self.meta(path)
        if model_key == "siamese":
            model, path = self.siamese(seed, frac)
            return scores_siamese(model, X, self.ds.refs, self.device, self.cfg["siamese"]["loss"]), self.meta(path)
        raise ValueError(model_key)

    # ----------------------------------------------------------------- RQ1
    def rq1(self) -> pd.DataFrame:
        self.log("\n=== RQ1: architecture comparison ===")
        X_test, y_test = self.ds.closed_set(TEST)
        has_real = len(self.ds.real_y) > 0
        rows, first = [], {}
        for seed in self.cfg["experiments"]["seeds"]:
            for m in self.cfg["experiments"]["models"]:
                if m != "cosine" or seed == self.cfg["experiments"]["seeds"][0]:
                    self.scores(m, X_test[:1], seed)  # make sure the model exists before timing
                t0 = time.perf_counter()  # timing includes RF feature extraction
                S, meta = self.scores(m, X_test, seed)
                ms = 1000 * (time.perf_counter() - t0) / len(X_test)
                row = {"model": m, "seed": seed, **identification_metrics(S, y_test, self.K, self.top_k),
                       "ms_per_spectrum": ms, "train_seconds": meta.get("train_seconds", 0.0),
                       "params": meta.get("params", 0)}
                Sr = None
                if has_real:
                    Sr, _ = self.scores(m, self.ds.real_X, seed, feat_key="real")
                    real = identification_metrics(Sr, self.ds.real_y, self.K, self.top_k)
                    row.update({f"real_{k}": v for k, v in real.items()})
                rows.append(row)
                if seed == self.cfg["experiments"]["seeds"][0]:
                    first[m] = (S, Sr)
                if seed == self.cfg["experiments"]["seeds"][0]:
                    pred = S.argmax(1)
                    self.table(most_confused(y_test, pred, self.ds.names), f"rq1_most_confused_{m}")
                    cm, idx = confusion_submatrix(y_test, pred, self.K)
                    plots.confusion_heatmap(cm, [self.ds.names[i] for i in idx], self.fig(f"rq1_confusion_{m}"),
                                            f"{NAMES[m]} - most-confused compounds")
                self.log(f"  {m:8s} seed {seed}: top1 {row['top1']:.3f}  top5 {row.get('top5', float('nan')):.3f}  "
                         f"F1 {row['macro_f1']:.3f}  {ms:.2f} ms/spectrum")
        by_seed = pd.DataFrame(rows)
        self.table(by_seed, "rq1_results_by_seed")
        num = by_seed.drop(columns=["seed"]).groupby("model", sort=False)
        summary = num.mean().reset_index()
        if by_seed["seed"].nunique() > 1:
            std = num.std().reset_index()
            for c in ("top1", "top5", "macro_f1"):
                if c in std:
                    summary[c + "_std"] = std[c]
        self.table(summary, "rq1_results")
        self._latex_rq1(summary, has_real)
        plots.rq1_bars(summary, self.fig("rq1_comparison"))
        self._siamese_pair_metrics(X_test, y_test)
        self._similarity_to_reference(X_test, y_test)
        self._rq1_uncertainty(first, y_test)
        self._example_figure()
        return summary

    def _rq1_uncertainty(self, first: dict, y_test: np.ndarray, n_boot: int = 2000) -> None:
        """95% intervals, differences between methods, and results by solvent."""
        rows, diffs, solv = [], [], []
        sets = [("simulated", y_test, 0)]
        if len(self.ds.real_y):
            sets.append(("real", self.ds.real_y, 1))
        for set_name, y, j in sets:
            for k in (1, 5):
                correct = {m: topk_correct(first[m][j], y, k) for m in first if first[m][j] is not None}
                reps = cluster_bootstrap(correct, y, n_boot=n_boot, seed=0)
                for m, v in correct.items():
                    lo, hi = interval(reps[m])
                    rows.append({"set": set_name, "metric": f"top{k}", "model": m,
                                 "value": float(v.mean()), "lo": lo, "hi": hi, "n": len(y),
                                 "n_compounds": len(np.unique(y))})
                if k == 1:  # paired differences between every two methods
                    names = list(correct)
                    for a in names:
                        for b in names:
                            if a < b:
                                d = reps[a] - reps[b]
                                lo, hi = interval(d)
                                diffs.append({"set": set_name, "a": a, "b": b,
                                              "diff": float(correct[a].mean() - correct[b].mean()),
                                              "lo": lo, "hi": hi, "share_a_better": float(np.mean(d > 0))})
        self.table(pd.DataFrame(rows), "rq1_bootstrap")
        self.table(pd.DataFrame(diffs), "rq1_bootstrap_diff")
        groups = (self.ds.info or {}).get("real_solvent_pair")
        if len(self.ds.real_y) and groups is not None and len(groups) == len(self.ds.real_y):
            groups = np.asarray(groups)
            for g in ("same", "different", "unknown"):
                mask = groups == g
                if not mask.any():
                    continue
                for m in first:
                    Sr = first[m][1]
                    c1 = topk_correct(Sr[mask], self.ds.real_y[mask], 1)
                    lo, hi = interval(cluster_bootstrap({m: c1}, self.ds.real_y[mask], n_boot, seed=0)[m])
                    solv.append({"group": g, "model": m, "n": int(mask.sum()), "top1": float(c1.mean()),
                                 "lo": lo, "hi": hi,
                                 "top5": float(topk_correct(Sr[mask], self.ds.real_y[mask], 5).mean())})
            self.table(pd.DataFrame(solv), "rq1_real_by_solvent")
            for r in solv:
                if r["model"] == "cnn":
                    self.log(f"  real re-measurements, {r['group']} solvent (n={r['n']}): "
                             f"CNN top1 {r['top1']:.3f}")

    def _similarity_to_reference(self, X_test, y_test) -> None:
        """Compare simulated and real spectra with their reference, to check the simulator."""
        def own(X, y):
            S = cosine_scores(X, self.ds.refs)
            return S[np.arange(len(y)), y], (S.argmax(axis=1) == y)

        rows = []
        sets = [("simulated test measurements", X_test, y_test)]
        if len(self.ds.real_y):
            sets.append(("genuine re-measurements", self.ds.real_X, self.ds.real_y))
        for name, X, y in sets:
            c, _ = own(X, y)
            rows.append({"set": name, "n": len(y), "median": float(np.median(c)),
                         "q25": float(np.quantile(c, 0.25)), "q75": float(np.quantile(c, 0.75)),
                         "share_below_0.8": float(np.mean(c < 0.8))})
            self.log(f"  cosine to own reference, {name}: median {rows[-1]['median']:.3f}")
        self.table(pd.DataFrame(rows), "rq1_similarity_to_reference")

    def _latex_rq1(self, df: pd.DataFrame, has_real: bool) -> None:
        cols = ["Model", "Top-1", "Top-5", "Macro-F1", "ms/spectrum", "Parameters"]
        if has_real:
            cols.insert(4, "Top-1 (real)")
        lines = ["\\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", "\\toprule",
                 " & ".join(cols) + " \\\\", "\\midrule"]
        for _, r in df.iterrows():
            def f(c):
                s = f"{r[c]:.3f}"
                return s + (f" $\\pm$ {r[c + '_std']:.3f}" if c + "_std" in r and not np.isnan(r[c + "_std"]) else "")
            cells = [NAMES.get(r["model"], r["model"]), f("top1"), f("top5"), f("macro_f1")]
            if has_real:
                cells.append(f"{r['real_top1']:.3f}")
            params = int(r["params"]) if r["params"] else 0
            cells += [f"{r['ms_per_spectrum']:.2f}", f"{params:,}" if params else "--"]
            lines.append(" & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (self.out / "tables" / "rq1_table.tex").write_text("\n".join(lines) + "\n")

    def _siamese_pair_metrics(self, X_test, y_test) -> None:
        """ACC, TPR and FPR for pairs, as in Wei et al. (2022)."""
        if "siamese" not in self.cfg["experiments"]["models"] or self.cfg["siamese"]["loss"] != "bce":
            return
        model, _ = self.siamese(self.cfg["experiments"]["seeds"][0])
        rng = np.random.default_rng(7)
        neg = (y_test + rng.integers(1, self.K, len(y_test))) % self.K
        S = scores_siamese(model, X_test, self.ds.refs, self.device)
        probs = np.concatenate([S[np.arange(len(y_test)), y_test], S[np.arange(len(y_test)), neg]])
        same = np.concatenate([np.ones(len(y_test)), np.zeros(len(y_test))])
        res = pair_metrics(probs, same)
        self.table(pd.DataFrame([res]), "rq1_siamese_pair_metrics")
        self.log(f"  Siamese pair metrics (Wei et al. style): {res}")

    def _example_figure(self) -> None:
        c = int(self.ds.real_y[0]) if len(self.ds.real_y) else 0
        series = [("reference", self.ds.refs[c]),
                  ("simulated measurement", self.ds.X[np.flatnonzero(self.ds.y == c)[0]])]
        if len(self.ds.real_y):
            series.append(("real re-measurement", self.ds.real_X[0]))
        plots.example_spectra(self.ds.grid, series, self.fig("example_spectra"),
                              f"Example spectra - {str(self.ds.names[c])[:50]}")

    # ----------------------------------------------------------------- RQ2
    def rq2(self) -> pd.DataFrame:
        self.log("\n=== RQ2: robustness to noise and chemical-shift offsets ===")
        X_test, y_test = self.ds.closed_set(TEST)
        seed = self.cfg["experiments"]["seeds"][0]
        rows = []
        for sd in self.cfg["experiments"]["noise_levels"]:
            Xn = add_noise(X_test, float(sd), seed=1234)
            for m in self.cfg["experiments"]["models"]:
                S, _ = self.scores(m, Xn, seed)
                rows.append({"model": m, "noise_sd": sd, **identification_metrics(S, y_test, self.K, self.top_k)})
                self.log(f"  noise {sd:<5}  {m:8s} top1 {rows[-1]['top1']:.3f}")
        noise = pd.DataFrame(rows)
        self.table(noise, "rq2_noise")
        plots.rq2_curves(noise, "noise_sd", self.fig("rq2_noise"), "Gaussian noise standard deviation",
                         "RQ2 - accuracy under added noise")
        rows = []
        for d in self.cfg["experiments"]["shift_ppm"]:
            Xs = shift_ppm(X_test, float(d), self.ds.grid.width)
            for m in self.cfg["experiments"]["models"]:
                S, _ = self.scores(m, Xs, seed)
                rows.append({"model": m, "shift_ppm": d, **identification_metrics(S, y_test, self.K, self.top_k)})
            self.log(f"  shift {d:+.3f} ppm done")
        shift = pd.DataFrame(rows)
        self.table(shift, "rq2_shift")
        plots.rq2_curves(shift, "shift_ppm", self.fig("rq2_shift"), "Global chemical-shift offset (ppm)",
                         "RQ2 - accuracy under a chemical-shift offset")
        return noise

    # ----------------------------------------------------------------- RQ3
    def rq3(self) -> pd.DataFrame:
        self.log("\n=== RQ3: feature engineering vs deep learning ===")
        X_test, y_test = self.ds.closed_set(TEST)
        seed = self.cfg["experiments"]["seeds"][0]
        rows = []

        def add(key, label, S):
            rows.append({"variant": key, "label": label, **identification_metrics(S, y_test, self.K, self.top_k)})
            self.log(f"  {label:45s} top1 {rows[-1]['top1']:.3f}")

        rf_feat, _ = self.rf(seed, kind="features")
        add("rf_features", "RF on 145 hand-crafted features",
            scores_rf(rf_feat, self.feats(X_test, "test"), self.K))
        rf_raw, _ = self.rf(seed, kind="raw")
        add("rf_raw", "RF on the raw 2,000-bin spectrum", scores_rf(rf_raw, X_test, self.K))
        cnn, _ = self.cnn(seed)
        add("cnn", "1D CNN end-to-end", scores_cnn(cnn, X_test, self.device))
        rf_emb, _ = self.rf(seed, kind="cnn_embed")
        add("rf_cnn_embed", "RF on CNN-learned 256-d features",
            scores_rf(rf_emb, embed_cnn(cnn, X_test, self.device), self.K))
        gap_cfg = json.loads(json.dumps(self.cfg))
        gap_cfg["encoder"]["pool_bins"] = 1
        gap_cfg["encoder"]["bottleneck"] = None
        cnn_gap, _ = self.cnn(seed, tag="_gap", cfg=gap_cfg)
        add("cnn_gap", "1D CNN with global average pooling (ablation)", scores_cnn(cnn_gap, X_test, self.device))
        df = pd.DataFrame(rows)
        self.table(df, "rq3_results")
        plots.rq3_bars(df, self.fig("rq3_feature_engineering"))

        groups = feature_groups()
        imp = pd.Series(rf_feat.feature_importances_).groupby(groups).sum()
        imp = imp / imp.sum()
        self.table(imp.rename("importance").reset_index().rename(columns={"index": "group"}),
                   "rq3_rf_feature_group_importance")
        plots.feature_importance_groups(imp.to_dict(), self.fig("rq3_rf_feature_importance"))
        return df

    # ----------------------------------------------------------------- RQ4
    def rq4(self) -> pd.DataFrame:
        self.log("\n=== RQ4: learning curves ===")
        X_test, y_test = self.ds.closed_set(TEST)
        seed = self.cfg["experiments"]["seeds"][0]
        n_train = int(self.ds.info["replicate_split"][0])
        with_ref = int(bool(self.cfg["data"]["include_reference_in_train"]))
        rows = []
        for frac in self.cfg["experiments"]["train_fractions"]:
            frac = float(frac)
            per_compound = max(1, int(np.ceil(frac * n_train))) + with_ref
            for m in self.cfg["experiments"]["models"]:
                S, meta = self.scores(m, X_test, seed, frac)
                rows.append({"model": m, "train_fraction": frac, "train_spectra_per_compound": per_compound,
                             **identification_metrics(S, y_test, self.K, self.top_k),
                             "train_seconds": meta.get("train_seconds", 0.0)})
                self.log(f"  fraction {frac:.2f} ({per_compound}/compound)  {m:8s} top1 {rows[-1]['top1']:.3f}")
        df = pd.DataFrame(rows)
        self.table(df, "rq4_learning_curves")
        plots.rq4_curves(df, self.fig("rq4_learning_curves"))
        return df

    # ------------------------------------------------------------ open set
    def openset(self) -> pd.DataFrame:
        """Find compounds that were not in the training data."""
        self.log("\n=== Open-set: compounds unseen during training ===")
        ds, seed = self.ds, self.cfg["experiments"]["seeds"][0]
        train_c, val_c = ds.compounds_in(TRAIN), ds.compounds_in(VAL)
        Xq, yq = ds.open_set(TEST)
        Xa, ya = ds.open_set(TRAIN)
        Xv, yv = ds.open_set(VAL)
        rows = []

        def add(key, S):
            rows.append({"model": key, **identification_metrics(S, yq, self.K, self.top_k)})
            self.log(f"  {key:10s} top1 {rows[-1]['top1']:.3f}  top5 {rows[-1].get('top5', float('nan')):.3f}")

        add("cosine", cosine_scores(Xq, ds.refs))
        sia, _ = self.siamese(seed, tag="_openset", allowed=train_c, X_anchor=Xa, y_anchor=ya, X_val=Xv, y_val=yv)
        add("siamese", scores_siamese(sia, Xq, ds.refs, self.device, self.cfg["siamese"]["loss"]))
        cnn, _ = self.cnn(seed, tag="_openset", classes=train_c)
        add("cnn_knn", cosine_scores(embed_cnn(cnn, Xq, self.device), embed_cnn(cnn, ds.refs, self.device)))
        df = pd.DataFrame(rows)
        df["n_train_compounds"], df["n_val_compounds"] = len(train_c), len(val_c)
        df["n_test_compounds"], df["gallery_size"] = int((ds.compound_split == TEST).sum()), self.K
        self.table(df, "openset_results")
        return df

    # ----------------------------------------------------------------- RQ5
    def _library_scores(self, m: str, X: np.ndarray, library: np.ndarray, seed: int) -> np.ndarray:
        """Scores for a smaller library, from models that never saw the removed compounds."""
        ds = self.ds
        if m == "cosine":
            return cosine_scores(X, ds.refs[library])
        if m == "rf":
            model, _ = self.rf(seed, tag="_lib", classes=library)
            return scores_rf(model, extract_features(X, ds.grid), self.K)[:, library]
        if m == "cnn":
            model, _ = self.cnn(seed, tag="_lib", classes=library)
            P = scores_cnn(model, X, self.device)[:, library]
            return P / np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
        if m == "siamese":
            Xa, ya = ds.closed_set(TRAIN)
            Xv, yv = ds.closed_set(VAL)
            keep_v = np.isin(yv, library)
            model, _ = self.siamese(seed, tag="_lib", allowed=library, X_anchor=Xa, y_anchor=ya,
                                    X_val=Xv[keep_v], y_val=yv[keep_v])
            return scores_siamese(model, X, ds.refs[library], self.device, self.cfg["siamese"]["loss"])
        raise ValueError(m)

    def rq5(self) -> pd.DataFrame:
        """Prediction sets, out-of-library detection and near misses."""
        self.log("\n=== RQ5: reliability of identifications ===")
        ds, rc = self.ds, self.cfg["reliability"]
        alphas = [float(a) for a in rc["alphas"]]
        n_trials, cal_frac = int(rc["n_trials"]), float(rc["cal_frac"])
        thr = float(rc["analogue_threshold"])
        seed = self.cfg["experiments"]["seeds"][0]
        models = self.cfg["experiments"]["models"]
        X_test, y_test = ds.closed_set(TEST)
        has_real = len(ds.real_y) > 0
        sim, sim_kind = structural_similarity(ds)
        self.log(f"  structural similarity: {sim_kind}")

        # (a) conformal sets on the closed-set test spectra, and their coverage under shift
        trials, sizes, near, near_real = [], [], [], []
        for m in models:
            S, _ = self.scores(m, X_test, seed)
            shifted = {}
            for sd in self.cfg["experiments"]["noise_levels"]:
                if float(sd) > 0:
                    Sn, _ = self.scores(m, add_noise(X_test, float(sd), seed=1234), seed)
                    shifted[f"noise_{float(sd):g}"] = (Sn, y_test, True)
            for d in rc["shift_ppm"]:
                Ss, _ = self.scores(m, shift_ppm(X_test, float(d), ds.grid.width), seed)
                shifted[f"shift_{float(d):g}"] = (Ss, y_test, True)
            if has_real:
                Sr, _ = self.scores(m, ds.real_X, seed, feat_key="real")
                shifted["real"] = (Sr, ds.real_y, False)
            df = conformal_trials(S, y_test, alphas, n_trials, cal_frac, seed=seed, shifted=shifted)
            if has_real:
                # calibrate on half of the genuine re-measurements and
                # evaluate on the other half
                rc_df = conformal_trials(shifted["real"][0], ds.real_y, alphas, n_trials, cal_frac, seed=seed)
                rc_df["condition"] = "real_cal"
                df = pd.concat([df, rc_df], ignore_index=True)
            df.insert(0, "model", m)
            trials.append(df)
            clean = df[(df.condition == "clean") & (df.alpha == 0.05)]
            self.log(f"  {m:8s} alpha 0.05: coverage {clean.coverage.mean():.3f}  "
                     f"mean set size {clean.mean_size.mean():.2f}  empty {clean['empty'].mean():.3f}")
            # set-size distribution and set composition from one fixed calibration split
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(y_test))
            cal, ev = perm[: int(round(cal_frac * len(y_test)))], perm[int(round(cal_frac * len(y_test))):]
            for a in (0.05, 0.10):
                t = conformal_threshold(S[cal, y_test[cal]], a)
                size = (S[ev] >= t).sum(axis=1)
                counts = np.bincount(np.minimum(size, 11), minlength=12)
                sizes += [{"model": m, "alpha": a, "set_size": i if i < 11 else ">10", "count": int(c)}
                          for i, c in enumerate(counts)]
                if sim is not None and a == 0.05:
                    set_share = set_analogue_share(S[ev], y_test[ev], t, sim, thr)
            if sim is not None and has_real:
                # near misses on the genuine re-measurements
                nm_r = near_miss(ds.real_y, shifted["real"][0].argmax(axis=1), sim, thr)
                near_real.append({"model": m, "similarity": sim_kind, **nm_r})
            if sim is not None:
                nm = near_miss(y_test, S.argmax(axis=1), sim, thr)
                near.append({"model": m, "similarity": sim_kind, **nm,
                             "set_extra_analogue_share_a0.05": set_share})
                self.log(f"  {m:8s} near misses: {nm['n_errors']} errors, analogue share "
                         f"{nm['analogue_share']:.3f} (random {nm['baseline_analogue_share']:.3f}), "
                         f"percentile {nm['mean_percentile']:.1f}")
        all_trials = pd.concat(trials, ignore_index=True)
        self.table(all_trials, "rq5_conformal_trials")
        summary = summarise_trials(all_trials, by=("model", "alpha", "condition"))
        self.table(summary, "rq5_conformal")
        self.table(pd.DataFrame(sizes), "rq5_set_sizes")
        plots.rq5_calibration(summary[summary.condition == "clean"], self.fig("rq5_calibration"))
        plots.rq5_shift(summary, self.fig("rq5_coverage_shift"), alpha=0.10)
        plots.rq5_set_sizes(pd.DataFrame(sizes), self.fig("rq5_set_sizes"), alpha=0.05)
        if near_real:
            self.table(pd.DataFrame(near_real), "rq5_near_miss_real")
        if near:
            near_df = pd.DataFrame(near)
            self.table(near_df, "rq5_near_miss")
            plots.rq5_near_miss(near_df, self.fig("rq5_near_miss"), sim_kind, thr)

        if not rc.get("out_of_library", True):
            return summary
        # (b) out of library: the open-set test compounds are removed
        library, removed = np.flatnonzero(ds.compound_split != TEST), ds.compounds_in(TEST)
        pos = -np.ones(self.K, int)
        pos[library] = np.arange(len(library))
        # in library: test copies of the library compounds; out of library:
        # all copies of the removed compounds
        in_mask = np.isin(y_test, library)
        X_in, y_in = X_test[in_mask], pos[y_test[in_mask]]
        X_out, y_out = ds.open_set(TEST)
        self.log(f"  out-of-library test: library {len(library)} compounds, removed {len(removed)}; "
                 f"{len(y_in)} in-library and {len(X_out)} out-of-library queries")
        ool, dists, analog = [], [], []
        if sim is not None:  # how many removed compounds still have an analogue in the library?
            has_analogue = (sim[np.ix_(removed, library)] >= thr).any(axis=1)
        for m in models:
            S_in = self._library_scores(m, X_in, library, seed)
            S_out = self._library_scores(m, X_out, library, seed)
            auroc = max_score_auroc(S_in, S_out)
            if sim is not None:
                # unknown compounds that still got exactly one answer (alpha = 0.05):
                # is it a similar compound?
                perm = np.random.default_rng(seed).permutation(len(y_in))
                cal = perm[: int(round(cal_frac * len(y_in)))]
                t = conformal_threshold(S_in[cal, y_in[cal]], 0.05)
                single = (S_out >= t).sum(axis=1) == 1
                named = library[S_out.argmax(axis=1)]
                analog.append({"model": m, "n_single": int(single.sum()),
                               "single_analogue_share": float((sim[y_out[single], named[single]] >= thr).mean())
                               if single.any() else float("nan"),
                               "removed_with_analogue_share": float(has_analogue.mean()),
                               "similarity": sim_kind})
            df = out_of_library_trials(S_in, y_in, S_out, alphas, n_trials, cal_frac, seed=seed)
            df.insert(0, "model", m)
            df["auroc_max_score"] = auroc
            df["top1_in_library"] = float(np.mean(S_in.argmax(axis=1) == y_in))
            ool.append(df)
            dists += [{"model": m, "query": "in-library", "max_score": float(v)} for v in S_in.max(axis=1)]
            dists += [{"model": m, "query": "out-of-library", "max_score": float(v)} for v in S_out.max(axis=1)]
            r = df[df.alpha == 0.05]
            self.log(f"  {m:8s} AUROC {auroc:.3f}  alpha 0.05: in-library coverage {r.coverage.mean():.3f}, "
                     f"out-of-library abstention {r.ood_empty.mean():.3f}, "
                     f"confident wrong {r.ood_singleton.mean():.3f}")
        ool_trials = pd.concat(ool, ignore_index=True)
        self.table(ool_trials, "rq5_out_of_library_trials")
        ool_summary = summarise_trials(ool_trials, by=("model", "alpha"))
        ool_summary["n_library"], ool_summary["n_removed"] = len(library), len(removed)
        ool_summary["n_in_queries"], ool_summary["n_out_queries"] = len(y_in), len(X_out)
        self.table(ool_summary, "rq5_out_of_library")
        dist_df = pd.DataFrame(dists)
        self.table(dist_df, "rq5_max_scores")
        if analog:
            self.table(pd.DataFrame(analog), "rq5_ool_analogues")
        thresholds = ool_summary[ool_summary.alpha == 0.05].set_index("model")["threshold"].to_dict()
        plots.rq5_max_scores(dist_df, thresholds, self.fig("rq5_out_of_library"))
        return summary

    def run(self, which) -> None:
        steps = {"1": self.rq1, "2": self.rq2, "3": self.rq3, "4": self.rq4, "5": self.rq5,
                 "openset": self.openset}
        for w in (["1", "2", "3", "4", "5", "openset"] if "all" in which else which):
            steps[str(w)]()
        self.log(f"\nresults written to {self.out.resolve()}")
