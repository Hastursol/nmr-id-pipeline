"""Draw the ethyl acetate example figure of the thesis.

    python scripts/make_thesis_figures.py --out figures/

Shifts in CDCl3 from Fulmer et al. (2010), Organometallics 29, 2176:
    CH3-C(=O)  2.05 ppm, singlet, 3 H
    O-CH2      4.12 ppm, quartet, J = 7.1 Hz, 2 H
    CH2-CH3    1.26 ppm, triplet, J = 7.1 Hz, 3 H
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nmrid import plots  # noqa: E402
from nmrid.config import load_config  # noqa: E402
from nmrid.simulate import simulate_measurement  # noqa: E402
from nmrid.spectra import Grid, Resonance, render  # noqa: E402

ETHYL_ACETATE = [
    Resonance(1.26, 3.0, ((7.1, 2),)),
    Resonance(2.05, 3.0),
    Resonance(4.12, 2.0, ((7.1, 3),)),
]


def ethyl_acetate_figure(path: Path, seed: int = 3) -> None:
    import matplotlib.pyplot as plt

    cfg = load_config()
    grid = Grid.from_config(cfg)
    ref = render(ETHYL_ACETATE, grid, hwhm=cfg["grid"]["hwhm_ppm"], larmor_mhz=400.0)
    rng = np.random.default_rng(seed)
    sims = [simulate_measurement(ETHYL_ACETATE, grid, cfg, rng) for _ in range(3)]

    plots._style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [2.3, 1]})
    c = grid.centers
    traces = [("reference (from peak list)", ref)] + [(f"simulated measurement {i + 1}", s)
                                                      for i, s in enumerate(sims)]
    for i, (label, spec) in enumerate(traces):
        offset = 1.15 * (len(traces) - 1 - i)
        a.plot(c, spec + offset, color=plots.SERIES[i], linewidth=1.0, label=label)
    a.set(xlim=(8.0, 0.0), xlabel="Chemical shift (ppm)", yticks=[],
          title="(a) Reference and simulated measurements")
    a.grid(axis="y", visible=False)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    for x, txt in ((4.12, "OCH$_2$"), (2.05, "CH$_3$CO"), (1.26, "CH$_3$")):
        a.annotate(txt, (x, 1.15 * 3 + 1.02), ha="center", va="bottom", fontsize=8, color=plots.TEXT_2)

    lo, hi = 4.03, 4.21
    fine = Grid(lo, hi, 900)
    dense = render(ETHYL_ACETATE, fine, hwhm=cfg["grid"]["hwhm_ppm"], larmor_mhz=400.0, normalize=False)
    window = (c >= lo) & (c <= hi)
    dense = dense / dense.max() * ref[window].max()
    b.plot(fine.centers, dense, color=plots.TEXT_2, linewidth=0.8, label="continuous line shape")
    b.step(c[window], ref[window], where="mid", color=plots.SERIES[0], linewidth=1.4,
           label="binned value (0.006 ppm)")
    b.set(xlim=(hi, lo), xlabel="Chemical shift (ppm)", yticks=[], title="(b) OCH$_2$ quartet, 400 MHz")
    b.grid(axis="y", visible=False)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    plots._save(fig, path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ethyl_acetate_figure(out / "fig_ethyl_acetate.png")
    print(f"written to {out.resolve()}")


if __name__ == "__main__":
    main()
