#!/usr/bin/env python3
"""
topg_make_v13_figures.py
========================
Fig. 2 of manuscript v1.3 (topg_pending_changes.md, C7): toy simulation of Section 2.3 under two noise structures.

  common  (solid)   half of the noise variance of Delta_i comes from the candidate forest, half from the reference
                    forest p_base, which is common to both candidates (as in topg_selector.py)
  indep   (dashed)  independent noise for each candidate (the model of manuscript v1.2)

Candidate A raises 20% of N = 300 instances by 0.10, candidate B another 20% by 0.07; 10,000 replicates per sigma.
The noise draws reuse topg_floor_bias_sim.draw / p_choose_a. The CSV is the source of the numbers quoted in
Section 2.3 of v1.3 (sigma = 0.03, 0.06, 0.10).

Outputs: exp_result/figures/topg_fig2_toy_simulation_v13.png (the v1.2 figure is not overwritten),
         exp_result/topg_floor_bias/topg_floorsim_fig2.csv
Usage (from the exp_code folder):  python topg_make_v13_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_floor_bias_sim as fs  # noqa: E402
import topg_make_revision_figures as rf  # noqa: E402  (plot style, colours, display name)

plt = rf.plt
SIGMAS = [0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]


def fig2(seed=2026):
    rng = np.random.default_rng(seed)
    n_aff = int(0.2 * fs.N)
    da = np.zeros(fs.N); da[:n_aff] = 0.10
    db = np.zeros(fs.N); db[n_aff:2 * n_aff] = 0.07
    rows = []
    for sigma in SIGMAS:
        for model, (sc, su) in {"common": (sigma / np.sqrt(2), sigma / np.sqrt(2)), "indep": (sigma, 0.0)}.items():
            ea, eb, u = fs.draw(rng, sc, sc, su, 0.0)
            rows.append(dict(model=model, sigma=sigma, p_net=fs.p_choose_a(da, db, ea, eb, u, 1.0),
                             p_topg=fs.p_choose_a(da, db, ea, eb, u, 0.0)))
    t = pd.DataFrame(rows)
    t.to_csv(fs.OUT / "topg_floorsim_fig2.csv", index=False)
    print(t.pivot(index="sigma", columns="model", values=["p_net", "p_topg"]).round(4).to_string())
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.grid(axis="y", color=rf.GRID, lw=0.6); ax.set_axisbelow(True)
    for model, ls, mk in (("common", "-", True), ("indep", "--", False)):
        s = t[t["model"] == model]
        kw = dict(ms=5) if mk else dict(ms=0)
        ax.plot(s.sigma, s.p_net, color=rf.ORANGE, lw=2 if mk else 1.3, ls=ls, marker="s", **kw,
                label="Net gain" if mk else None)
        ax.plot(s.sigma, s.p_topg, color=rf.BLUE, lw=2 if mk else 1.3, ls=ls, marker="o", **kw,
                label=rf.NAME if mk else None)
    ax.plot([], [], color=rf.INK2, ls="-", lw=1.3, label="common reference noise")
    ax.plot([], [], color=rf.INK2, ls="--", lw=1.3, label="independent noise")
    ax.set_xlabel("total OOB noise level σ"); ax.set_ylabel("P(choose the better candidate)")
    ax.set_ylim(0.5, 1.01)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    fig.savefig(rf.MAN / "topg_fig2_toy_simulation_v13.png"); plt.close(fig)


if __name__ == "__main__":
    fig2()
