#!/usr/bin/env python3
"""
topg_floor_bias_sim.py
======================
Stage 1a of the revision after the CSDA desk reject (plan: topg_revision_plan_csda_reject.md).

The toy simulation of the manuscript (Section 2.3, Fig. 2; topg_make_revision_figures.toy_simulation) draws the
noise of each candidate independently. In the algorithm (topg_selector.py) the per-instance change is

    Delta_i(f) = p_i(S + f; seed s) - p_i(S; seed s + step)  =  delta_i(f) + e_i(f) - u_i

where u_i, the noise of the reference forest p_base, is COMMON to all candidates of a step (it cancels in the
ranking by net gain, but not under truncation), and the candidate forests share the seed s (same bootstrap draws),
so e_i(f) can be correlated across candidates. At step 1, p_base = 1/C exactly, so u_i = 0.

Part 1 (toy of the manuscript under three noise structures, same marginal noise sd sigma of Delta_i):
    indep    e_A, e_B independent, no common term (manuscript)
    common   e_f ~ N(0, sigma^2/2), u ~ N(0, sigma^2/2) common to both candidates
    common+  as common, with corr(e_A, e_B) = 0.5
Part 2 (floor bias): candidate A carries signal (a fraction pi of the instances improved by d), candidate B is
    pure noise; their candidate-noise sds differ (sigma_B / sigma_A = ratio). P(choose A) under net gain and TOP-Gain,
    with and without the common reference noise.
Part 3 (partial correction G1 - beta * G2): P(choose A) for beta in {0, 0.25, 0.5, 0.75, 1} in both settings.
Part 4 (noise in the ranking): for an unaffected instance, variance of the score DIFFERENCE between two candidates,
    max(0, e_A - u) - max(0, e_B - u) versus e_A - e_B, when a share c of the noise variance is the common u
    (Monte Carlo, 4e6 draws). With c = 0 the ratio is 1/2 - 1/(2 pi) = 0.341 (Section 2.3).

Outputs: exp_result/topg_floor_bias/topg_floorsim_{toy,unequal,beta,diffvar}.csv
Usage (from the exp_code folder):  python topg_floor_bias_sim.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "exp_result" / "topg_floor_bias"
N, REPS, SEED = 300, 10000, 2026


def draw(rng, sigma_a, sigma_b, sigma_u, rho):
    """Candidate noise (reps x N) for A and B with correlation rho, and the common reference noise u."""
    z1 = rng.normal(size=(REPS, N))
    z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.normal(size=(REPS, N))
    u = rng.normal(0, sigma_u, size=(REPS, N)) if sigma_u > 0 else 0.0
    return sigma_a * z1, sigma_b * z2, u


def scores(delta, beta):
    g1 = np.maximum(delta, 0).mean(1)
    g2 = np.maximum(-delta, 0).mean(1)
    return g1 - beta * g2


def p_choose_a(da, db, ea, eb, u, beta):
    return float((scores(da + ea - u, beta) > scores(db + eb - u, beta)).mean())


def part1(rng):
    n_aff = int(0.2 * N)
    da = np.zeros(N); da[:n_aff] = 0.10
    db = np.zeros(N); db[n_aff:2 * n_aff] = 0.07
    rows = []
    for sigma in [0.03, 0.06, 0.10]:
        for model, (sc, su, rho) in {"indep": (sigma, 0.0, 0.0),
                                     "common": (sigma / np.sqrt(2), sigma / np.sqrt(2), 0.0),
                                     "common+": (sigma / np.sqrt(2), sigma / np.sqrt(2), 0.5)}.items():
            ea, eb, u = draw(rng, sc, sc, su, rho)
            rows.append(dict(model=model, sigma=sigma, p_net=p_choose_a(da, db, ea, eb, u, 1.0),
                             p_topg=p_choose_a(da, db, ea, eb, u, 0.0)))
    return pd.DataFrame(rows)


def part2(rng, betas=(0.0, 1.0)):
    rows = []
    sigma_a = 0.06
    for pi, d in [(0.2, 0.10), (0.1, 0.10), (0.2, 0.05)]:
        n_aff = int(pi * N)
        da = np.zeros(N); da[:n_aff] = d
        db = np.zeros(N)
        for ratio in [1.0, 1.1, 1.2, 1.33, 1.5, 2.0]:
            sigma_b = sigma_a * ratio
            for setting, su in {"indep": 0.0, "common": sigma_a}.items():
                ea, eb, u = draw(rng, sigma_a, sigma_b, su, 0.0)
                row = dict(pi=pi, d=d, signal=pi * d, sigma_a=sigma_a, ratio=ratio, setting=setting)
                for b in betas:
                    row[f"p_beta_{b:g}"] = p_choose_a(da, db, ea, eb, u, b)
                rows.append(row)
    return pd.DataFrame(rows)


def part4(rng, n=4_000_000):
    rows = []
    for c in [0.0, 0.25, 0.5, 0.75]:
        ea, eb = rng.normal(0, np.sqrt(1 - c), n), rng.normal(0, np.sqrt(1 - c), n)
        u = rng.normal(0, np.sqrt(c), n)
        v_net = np.var(ea - eb)
        da, db = ea - u, eb - u
        v_topg = np.var(np.maximum(0, da) - np.maximum(0, db))
        # partial correction G1 - 0.5 G2 (same draws; adds no random numbers, so earlier outputs are unchanged)
        g = lambda x: np.maximum(0, x) - 0.5 * np.maximum(0, -x)  # noqa: E731
        v_half = np.var(g(da) - g(db))
        rows.append(dict(common_share=c, var_diff_net=v_net, var_diff_topg=v_topg, ratio=v_topg / v_net,
                         var_diff_beta05=v_half, ratio_beta05=v_half / v_net))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    rng = np.random.default_rng(SEED)
    t1 = part1(rng)
    t1.to_csv(OUT / "topg_floorsim_toy.csv", index=False)
    print("== Part 1: toy of Section 2.3 (P(choose the better candidate A)) ==")
    print(t1.pivot(index="sigma", columns="model", values=["p_net", "p_topg"]).round(3).to_string())
    t2 = part2(rng)
    t2.to_csv(OUT / "topg_floorsim_unequal.csv", index=False)
    print("\n== Part 2: A has signal, B is pure noise with sigma_B = ratio * sigma_A (P(choose A)) ==")
    print(t2.round(3).to_string(index=False))
    t3 = part2(rng, betas=(0.0, 0.25, 0.5, 0.75, 1.0))
    t3.to_csv(OUT / "topg_floorsim_beta.csv", index=False)
    print("\n== Part 3: G1 - beta*G2 ==")
    print(t3.round(3).to_string(index=False))
    t4 = part4(rng)
    t4.to_csv(OUT / "topg_floorsim_diffvar.csv", index=False)
    print("\n== Part 4: variance of the between-candidate score difference (unaffected instance, total var 1) ==")
    print(t4.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
