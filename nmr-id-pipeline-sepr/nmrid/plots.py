"""Figures for the thesis (PNG, 300 dpi).

Each method keeps the same colour and marker in every figure.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3de", "#ffffff"
MODEL_STYLE = {
    "rf": {"color": "#2a78d6", "marker": "o", "label": "Random Forest"},
    "cnn": {"color": "#eb6834", "marker": "s", "label": "1D CNN"},
    "siamese": {"color": "#1baf7a", "marker": "D", "label": "Siamese CNN"},
    "cosine": {"color": "#eda100", "marker": "^", "label": "Cosine search (no learning)"},
    "cnn_knn": {"color": "#eb6834", "marker": "s", "label": "CNN embedding + nearest neighbour"},
}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
BLUE_RAMP = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8.5, "font.size": 9.5,
        "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })


def _save(fig, path: str | Path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _line(ax, x, y, key):
    st = MODEL_STYLE.get(key, {"color": SERIES[0], "marker": "o", "label": key})
    ax.plot(x, y, color=st["color"], marker=st["marker"], markersize=5.5,
            markeredgecolor=SURFACE, markeredgewidth=1.2, label=st["label"], zorder=3)
    return (x[-1], y[-1]) if len(x) else None


def _end_labels(ax, ends, min_gap=0.055, fmt="{:.2f}"):
    """Value labels at the line ends, nudged apart vertically so they never overlap."""
    from matplotlib.transforms import offset_copy

    text_tf = offset_copy(ax.transData, fig=ax.figure, x=8, y=0, units="points")
    placed = None
    for x, y in sorted((e for e in ends if e is not None), key=lambda e: e[1]):
        ty = y if placed is None else max(y, placed + min_gap)
        placed = ty
        ax.annotate(fmt.format(y), xy=(x, y), xytext=(x, ty), textcoords=text_tf, va="center",
                    fontsize=8, color=TEXT_2, annotation_clip=False)


# ------------------------------------------------------------------ figures
def training_curves(hist: dict, path, title: str):
    _style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2))
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    a1.plot(ep, hist["train_loss"], color=SERIES[0], label="training")
    if "val_loss" in hist:
        a1.plot(ep, hist["val_loss"], color=SERIES[1], label="validation")
    a1.set(title="Loss", xlabel="Epoch", ylabel="Loss")
    acc_key = "train_acc" if "train_acc" in hist else "train_pair_acc"
    a2.plot(ep, hist[acc_key], color=SERIES[0],
            label="training" if acc_key == "train_acc" else "training (pair accuracy)")
    val_key = "val_acc" if "val_acc" in hist else "val_top1"
    a2.plot(ep, hist[val_key], color=SERIES[1], label="validation (top-1)")
    a2.set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.02))
    for ax in (a1, a2):
        if len(ax.get_lines()) > 1:  # one line needs no legend
            ax.legend(loc="best")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    _save(fig, path)


def rq1_bars(df, path, metric_cols=("top1", "top5", "macro_f1"),
             metric_labels=("Top-1 accuracy", "Top-5 accuracy", "Macro F1")):
    _style()
    models = list(df["model"])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    n = len(models)
    width = min(0.8 / n, 0.22)
    x = np.arange(len(metric_cols))
    for i, m in enumerate(models):
        st = MODEL_STYLE.get(m, {"color": SERIES[i % 4], "label": m})
        vals = [df.loc[df["model"] == m, c].values[0] for c in metric_cols]
        err = [df.loc[df["model"] == m, c + "_std"].values[0] if c + "_std" in df else 0 for c in metric_cols]
        ax.bar(x + (i - (n - 1) / 2) * width, vals, width * 0.9, color=st["color"], label=st["label"],
               yerr=err if any(e > 0 for e in err) else None, ecolor=TEXT_2, capsize=2, zorder=2)
    ax.set_xticks(x, metric_labels)
    ax.set(ylim=(0, 1.05), ylabel="Score", title="RQ1 - closed-set identification on the test replicates")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=min(n, 4), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _save(fig, path)


def rq2_curves(df, x_col, path, xlabel, title):
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ends = [_line(ax, *(lambda d: (d[x_col].values, d["top1"].values))(
        df[df["model"] == m].sort_values(x_col)), m) for m in df["model"].unique()]
    _end_labels(ax, ends)
    ax.set(xlabel=xlabel, ylabel="Top-1 accuracy", ylim=(0, 1.05), title=title)
    ax.legend(loc="lower left")
    _save(fig, path)


def rq3_bars(df, path):
    _style()
    df = df.sort_values("top1")
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(df) + 1.2))
    ax.barh(df["label"], df["top1"], height=0.55, color=SERIES[0], zorder=2)
    for yv, v in enumerate(df["top1"]):
        ax.annotate(f"{v:.3f}", (v, yv), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=TEXT_2)
    ax.set(xlim=(0, 1.1), xlabel="Top-1 accuracy", title="RQ3 - hand-crafted features vs learned features")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def rq4_curves(df, path):
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ends = []
    for m in df["model"].unique():
        sub = df[df["model"] == m].sort_values("train_spectra_per_compound")
        ends.append(_line(ax, sub["train_spectra_per_compound"].values, sub["top1"].values, m))
    _end_labels(ax, ends)
    ax.set(xlabel="Training spectra per compound", ylabel="Top-1 accuracy", ylim=(0, 1.05),
           title="RQ4 - learning curves")
    xs = sorted(df["train_spectra_per_compound"].unique())
    ax.set_xticks(xs, [str(int(v)) for v in xs])
    ax.legend(loc="lower right")
    _save(fig, path)


def confusion_heatmap(cm, labels, path, title):
    _style()
    k = len(labels)
    fig, ax = plt.subplots(figsize=(0.28 * k + 2.5, 0.28 * k + 2))
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    im = ax.imshow(cm, cmap=cmap, vmin=0)
    short = [str(s)[:22] for s in labels]
    ax.set_xticks(range(k), short, rotation=90, fontsize=6.5)
    ax.set_yticks(range(k), short, fontsize=6.5)
    ax.set(xlabel="Predicted compound", ylabel="True compound", title=title)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Test spectra", color=TEXT_2)
    cb.locator = matplotlib.ticker.MaxNLocator(integer=True)
    cb.update_ticks()
    cb.outline.set_visible(False)
    _save(fig, path)


def feature_importance_groups(groups: dict, path):
    _style()
    items = sorted(groups.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(items) + 1.2))
    ax.barh([k.replace("_", " ") for k, _ in items], [v for _, v in items], height=0.55,
            color=SERIES[0], zorder=2)
    for yv, (_, v) in enumerate(items):
        ax.annotate(f"{v:.2f}", (v, yv), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=TEXT_2)
    ax.set(xlabel="Share of total impurity decrease", title="Random Forest - importance by feature group",
           xlim=(0, max(v for _, v in items) * 1.2))
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def example_spectra(grid, series: list[tuple[str, np.ndarray]], path, title):
    """Overlay of e.g. reference, a simulated replicate and a real re-measurement."""
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    c = grid.centers
    for i, (label, spec) in enumerate(series):
        ax.plot(c, spec + 1.1 * (len(series) - 1 - i), color=SERIES[i % 4], linewidth=1.0, label=label)
    ax.invert_xaxis()
    ax.set(xlabel="Chemical shift (ppm)", yticks=[], title=title)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=len(series))
    _save(fig, path)


# ---------------------------------------------------------------- RQ5 figures
MODEL_ORDER = ["cosine", "rf", "cnn", "siamese"]


def _ordered(models):
    return [m for m in MODEL_ORDER if m in set(models)] + [m for m in models if m not in MODEL_ORDER]


def rq5_calibration(df, path):
    """Left: empirical minus nominal coverage (percentage points). Right: mean set size.

    The nominal levels are spaced evenly on the x axis so that 98% and 99% stay readable.
    """
    _style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.5))
    models = _ordered(list(df["model"].unique()))
    alphas = sorted(df["alpha"].unique(), reverse=True)  # 0.20 ... 0.01
    xs = np.arange(len(alphas))
    labels = [f"{100 * (1 - a):g}%" for a in alphas]
    offsets = np.linspace(-0.12, 0.12, len(models))
    for off, m in zip(offsets, models):
        sub = df[df["model"] == m].set_index("alpha").loc[alphas]
        dev = 100 * (sub["coverage"].values - (1 - np.asarray(alphas)))
        sd = 100 * sub["coverage_std"].values if "coverage_std" in sub else None
        st = MODEL_STYLE[m]
        a1.errorbar(xs + off, dev, yerr=sd, color=st["color"], marker=st["marker"], markersize=6,
                    linewidth=0, elinewidth=1.2, capsize=0, label=st["label"], zorder=3,
                    markeredgecolor="white", markeredgewidth=1.0)
        _line(a2, xs, sub["mean_size"].values, m)
    a1.axhline(0, color=TEXT_2, linestyle="--", linewidth=1.0, zorder=1)
    lim = max(1.0, float(np.nanmax(np.abs(a1.get_ylim()))))
    a1.set(ylim=(-lim, lim), xlabel="Nominal coverage 1 - alpha",
           ylabel="Empirical - nominal (points)", title="Coverage of conformal sets")
    a2.set(xlabel="Nominal coverage 1 - alpha", ylabel="Mean set size (compounds)", yscale="log",
           title="Size of conformal sets")
    for ax in (a1, a2):
        ax.set_xticks(xs, labels)
        ax.set_xlim(-0.5, len(alphas) - 0.5)
    a2.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    handles, labels_ = a2.get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def rq5_shift(df, path, alpha=0.10):
    """Coverage at one alpha when the test spectra are noisier or shifted than the calibration spectra."""
    _style()
    d = df[np.isclose(df["alpha"], alpha)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
    models = _ordered(list(d["model"].unique()))
    for m in models:
        sub = d[d["model"] == m]
        clean = float(sub.loc[sub.condition == "clean", "coverage"].iloc[0])
        nz = sub[sub.condition.str.startswith("noise_")]
        xs = np.r_[0.0, nz.condition.str.replace("noise_", "").astype(float).values]
        ys = np.r_[clean, nz["coverage"].values]
        o = np.argsort(xs)
        _line(a1, xs[o], ys[o], m)
        sh = sub[sub.condition.str.startswith("shift_")]
        xs = np.r_[0.0, sh.condition.str.replace("shift_", "").astype(float).values]
        ys = np.r_[clean, sh["coverage"].values]
        o = np.argsort(xs)
        _line(a2, xs[o], ys[o], m)
    for ax in (a1, a2):
        ax.axhline(1 - alpha, color=TEXT_2, linestyle="--", linewidth=1.0, zorder=1)
    a1.annotate(f"nominal {1 - alpha:.2f}", xy=(0.0, 1 - alpha), xytext=(2, 4), textcoords="offset points",
                fontsize=8, color=TEXT_2)
    a1.set(xlabel="Added noise standard deviation", ylabel=f"Coverage at alpha = {alpha:g}", ylim=(0, 1.02),
           title="Noisier test spectra")
    a2.set(xlabel="Global chemical-shift offset (ppm)", title="Shifted test spectra")
    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def rq5_set_sizes(df, path, alpha=0.05):
    """Small multiples: distribution of prediction-set sizes, one panel per model."""
    _style()
    d = df[np.isclose(df["alpha"], alpha)]
    models = _ordered(list(d["model"].unique()))
    fig, axes = plt.subplots(1, len(models), figsize=(2.3 * len(models) + 0.6, 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        sub = d[d["model"] == m]
        share = sub["count"].values / max(1, sub["count"].sum())
        labels = [str(v) for v in sub["set_size"].values]
        ax.bar(range(len(share)), share, width=0.8, color=MODEL_STYLE[m]["color"], zorder=2)
        ax.set_xticks(range(len(share)), labels, fontsize=7)
        ax.set(title=MODEL_STYLE[m]["label"].replace(" (no learning)", ""), xlabel="Set size")
        ax.title.set_fontsize(9.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of test spectra")
    fig.suptitle(f"Prediction-set sizes at alpha = {alpha:g}", x=0.01, ha="left", fontsize=11, color=TEXT)
    _save(fig, path)


def rq5_near_miss(df, path, kind, threshold):
    """Share of wrong top-1 picks that are structural analogues of the true compound."""
    _style()
    models = _ordered(list(df["model"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    vals = [float(df.loc[df.model == m, "analogue_share"].iloc[0]) for m in models]
    ax.bar(range(len(models)), vals, width=0.6, color=[MODEL_STYLE[m]["color"] for m in models], zorder=2)
    for i, v in enumerate(vals):
        if np.isfinite(v):
            ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=8.5, color=TEXT_2)
    base = float(df["baseline_analogue_share"].iloc[0])
    ax.axhline(base, color=TEXT_2, linestyle="--", linewidth=1.0, zorder=3)
    ax.annotate(f"random wrong pick {base:.2f}", xy=(len(models) - 0.5, base), xytext=(0, 4),
                textcoords="offset points", ha="right", fontsize=8, color=TEXT_2)
    what = f"Tanimoto >= {threshold:g}" if kind == "tanimoto" else "same structural family"
    ax.set_xticks(range(len(models)), [MODEL_STYLE[m]["label"].replace(" (no learning)", "") for m in models])
    ax.set(ylim=(0, 1.05), ylabel=f"Share of wrong picks ({what})", title="Near misses among wrong top-1 picks")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def rq5_max_scores(df, thresholds: dict, path):
    """Small multiples: best library score of in-library and out-of-library queries."""
    _style()
    models = _ordered(list(df["model"].unique()))
    fig, axes = plt.subplots(1, len(models), figsize=(2.4 * len(models) + 0.6, 3.0))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        sub = df[df.model == m]
        lo, hi = float(sub.max_score.min()), float(sub.max_score.max())
        bins = np.linspace(lo, hi + 1e-9, 31)
        a = sub[sub["query"] == "in-library"].max_score.values
        b = sub[sub["query"] == "out-of-library"].max_score.values
        wa = np.full(len(a), 1 / max(1, len(a)))
        wb = np.full(len(b), 1 / max(1, len(b)))
        ax.hist(a, bins=bins, weights=wa, color=MODEL_STYLE[m]["color"], alpha=0.85, label="in library", zorder=2)
        ax.hist(b, bins=bins, weights=wb, histtype="step", color=TEXT, linewidth=1.4,
                label="not in library", zorder=3)
        if m in thresholds and np.isfinite(thresholds[m]):
            ax.axvline(thresholds[m], color=TEXT_2, linestyle="--", linewidth=1.0, zorder=4)
        ax.set(title=MODEL_STYLE[m]["label"].replace(" (no learning)", ""), xlabel="Best library score")
        ax.title.set_fontsize(9.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of queries")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=GRID, edgecolor=TEXT_2, label="compound in library (filled, colour of the method)"),
               Line2D([0], [0], color=TEXT, linewidth=1.4, label="compound not in library (outline)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Best library score of known and unknown compounds (dashed: conformal threshold, alpha = 0.05)",
                 x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
