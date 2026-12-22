"""Redraw the result figures from the saved tables, without retraining.

    python -m nmrid replot

Training curves, confusion matrices and example spectra are not redrawn.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import plots


def _read(tables: Path, name: str) -> pd.DataFrame | None:
    path = tables / f"{name}.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def replot(run_dir: str | Path) -> list[str]:
    run = Path(run_dir)
    tables, figs = run / "tables", run / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    done = []

    def out(name):
        done.append(name)
        return figs / f"{name}.png"

    if (df := _read(tables, "rq1_results")) is not None:
        plots.rq1_bars(df, out("rq1_comparison"))
    if (df := _read(tables, "rq2_noise")) is not None:
        plots.rq2_curves(df, "noise_sd", out("rq2_noise"), "Gaussian noise standard deviation",
                         "RQ2 - accuracy under added noise")
    if (df := _read(tables, "rq2_shift")) is not None:
        plots.rq2_curves(df, "shift_ppm", out("rq2_shift"), "Global chemical-shift offset (ppm)",
                         "RQ2 - accuracy under a chemical-shift offset")
    if (df := _read(tables, "rq3_results")) is not None:
        plots.rq3_bars(df, out("rq3_feature_engineering"))
    if (df := _read(tables, "rq3_rf_feature_group_importance")) is not None:
        plots.feature_importance_groups(dict(zip(df["group"], df["importance"])), out("rq3_rf_feature_importance"))
    if (df := _read(tables, "rq4_learning_curves")) is not None:
        plots.rq4_curves(df, out("rq4_learning_curves"))
    if (df := _read(tables, "rq5_conformal")) is not None:
        plots.rq5_calibration(df[df.condition == "clean"], out("rq5_calibration"))
        plots.rq5_shift(df, out("rq5_coverage_shift"), alpha=0.10)
    if (df := _read(tables, "rq5_set_sizes")) is not None:
        plots.rq5_set_sizes(df, out("rq5_set_sizes"), alpha=0.05)
    if (df := _read(tables, "rq5_near_miss")) is not None:
        plots.rq5_near_miss(df, out("rq5_near_miss"), str(df["similarity"].iloc[0]), 0.5)
    ool, dist = _read(tables, "rq5_out_of_library"), _read(tables, "rq5_max_scores")
    if ool is not None and dist is not None:
        thr = ool[np.isclose(ool.alpha, 0.05)].set_index("model")["threshold"].to_dict()
        plots.rq5_max_scores(dist, thr, out("rq5_out_of_library"))
    return done
