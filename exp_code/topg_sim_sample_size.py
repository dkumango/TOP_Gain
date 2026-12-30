#!/usr/bin/env python3
"""
topg_sim_sample_size.py
=======================
Simulation added for the revision (exploratory; reviewer 1, comment 2): how the choice between two candidates changes
with the number of instances N under the simple noise model of Section 2.3, with a fixed per-instance noise level.

(a) equal noise: A raises 10% of the instances by 0.04, B raises another 10% by 0.03; total noise 0.06, half of the
    variance from the common reference forest (noise model of Fig. 2).
(b) unequal noise: A raises 10% of the instances by 0.10, B is pure noise. The candidate noise is 0.06 for A and
    r * 0.06 for B, the common reference noise is 0.06: setting (ii) of Table S10a, which has N = 300.
Output: exp_result/topg_floor_bias/topg_sim_sample_size.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "exp_result" / "topg_floor_bias" / "topg_sim_sample_size.csv"
S, REPS = 0.06, 4000


def pick(N, dA, dB, ref, eA, eB, rng):
    """Share of replicates in which A is chosen by TOP-Gain and by the net gain."""
    n1, k = N // 10, np.zeros(2)
    left = REPS
    while left:
        m = min(left, max(1, 4_000_000 // N))
        u = rng.normal(0, ref, (m, N)); A = rng.normal(0, eA, (m, N)) - u; B = rng.normal(0, eB, (m, N)) - u
        A[:, :n1] += dA; B[:, n1:2 * n1] += dB
        k += [(np.maximum(A, 0).mean(1) > np.maximum(B, 0).mean(1)).sum(), (A.mean(1) > B.mean(1)).sum()]
        left -= m
    return k / REPS


def main():
    rng, rows = np.random.default_rng(42), []
    for N in [300, 1500, 6000]:
        for lab, dA, dB, r in [("equal", .04, .03, 1.0)] + [("unequal", .10, 0.0, q) for q in (1.1, 1.2, 1.33, 1.5)]:
            t, n = pick(N, dA, dB, *((S * np.sqrt(0.5),) * 3 if lab == "equal" else (S, S, r * S)), rng)
            rows.append(dict(N=N, setting=lab, ratio=r, p_topg=t, p_net=n))
    d = pd.DataFrame(rows); d.to_csv(OUT, index=False)
    print(d.pivot(index=["setting", "ratio"], columns="N", values=["p_topg", "p_net"]).round(3))


if __name__ == "__main__":
    main()
