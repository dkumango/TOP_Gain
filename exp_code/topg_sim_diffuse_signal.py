#!/usr/bin/env python3
"""
topg_sim_diffuse_signal.py
==========================
Exploratory simulation added after the pre-submission review of 2026-12-30: weak gains that are spread over all
instances. Noise model of Fig. 2 (total noise 0.06, half of the variance from the common reference forest), equal noise
for both candidates. Candidate A always has the larger mean gain.

  noise          A raises every instance by 0.005; B is pure noise
  concentrated   A raises every instance by 0.010 (mean 0.010); B raises 5% of the instances by 0.15 (mean 0.0075)
Output: exp_result/topg_floor_bias/topg_sim_diffuse_signal.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "exp_result" / "topg_floor_bias" / "topg_sim_diffuse_signal.csv"
S, REPS = 0.06, 4000


def pick(N, a, b, rng):
    e, k, left = S * np.sqrt(0.5), np.zeros(2), REPS
    while left:
        m = min(left, max(1, 4_000_000 // N))
        u = rng.normal(0, e, (m, N))
        A = a + rng.normal(0, e, (m, N)) - u; B = b + rng.normal(0, e, (m, N)) - u
        k += [(np.maximum(A, 0).mean(1) > np.maximum(B, 0).mean(1)).sum(), (A.mean(1) > B.mean(1)).sum()]
        left -= m
    return k / REPS


def main():
    rng, rows = np.random.default_rng(42), []
    for N in [300, 1500, 6000]:
        for lab, d, f, h in [("noise", 0.005, 0.0, 0.0), ("concentrated", 0.010, 0.05, 0.15)]:
            t, n = pick(N, d, np.where(np.arange(N) < f * N, h, 0.0), rng)
            rows.append(dict(N=N, setting=lab, mean_A=d, mean_B=f * h, p_topg=t, p_net=n))
    d = pd.DataFrame(rows); d.to_csv(OUT, index=False); print(d.to_string(index=False))


if __name__ == "__main__":
    main()
