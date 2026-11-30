#!/usr/bin/env python3
"""
topg_noise_sigma.py
===================
Stage 1b, experiment 1 of the revision after the CSDA desk reject (plan: topg_revision_plan_csda_reject.md).

Question: do the candidates of a forward step differ in the size of their OOB estimation noise? The floor
E[max(0, e)] ~ 0.40 sigma of TOP-Gain cancels in the ranking only if they do not (topg_floor_bias_sim.py, part 2).

Design (same datasets, fold and subsets as topg_run_noise_analysis.py):
  - six datasets; training part of fold 1; S = the first s features chosen by TOP-Gain, s in {0, 1, 3, 6, 10};
  - candidates = the TOP-Gain candidate pool minus S, plus SHADOWS: permuted copies of 10 randomly chosen
    candidates (marginal distribution and cardinality kept, relation to y destroyed);
  - R = 20 replicates: candidate forests with seed r, reference forest with seed r + 1000 (as in the algorithm,
    the reference uses a different seed; at s = 0 the reference is the uniform 1/C);
  - per candidate: sigma_cand = mean over instances of the sd over replicates of p_i(S + f);
    net = mean over replicates of the net gain; topg / neg = mean of G1 / G2; n_unique of the feature.

Output: exp_result/topg_floor_bias/topg_sigma_raw.csv (one row per dataset, size and candidate; resumable)
Usage (from the exp_code folder):  python topg_noise_sigma.py [--replicates 20]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_common as tc  # noqa: E402
import topg_run_noise_analysis as na  # noqa: E402  (same surrogate forest, datasets and M6 flags)
from topg_selector import SRAFSAblation  # noqa: E402

OUT = HERE.parent / "exp_result" / "topg_floor_bias"
SIZES = [0, 1, 3, 6, 10]
N_SHADOW = 10


def candidate_stats(X, y, S, f, R, p_bases):
    P = np.vstack([na.p_true_of(X, y, S + [f], r) for r in range(R)])        # R x N
    D = P - p_bases                                                            # R x N
    g1, g2 = np.maximum(D, 0).mean(1), np.maximum(-D, 0).mean(1)
    return dict(candidate=f, sigma_cand=float(P.std(axis=0, ddof=1).mean()),
                sigma_delta=float(D.std(axis=0, ddof=1).mean()), net=float(D.mean()),
                topg=float(g1.mean()), neg=float(g2.mean()), topg_sd=float(g1.std(ddof=1)),
                net_sd=float(D.mean(1).std(ddof=1)), n_unique=int(X[f].nunique()))


def run_dataset(name, did, R):
    X, y = tc.make_synthetic() if did is None else tc.load_bio_dataset(name, did)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=tc.RANDOM_STATE)
    tr, _ = next(skf.split(X, y))
    Xtr, ytr = X.iloc[tr].reset_index(drop=True), np.asarray(y.iloc[tr])
    sizes = [s for s in SIZES if s < X.shape[1]]
    sel = SRAFSAblation(max_features=max(sizes), surrogate_estimators=na.TREES, random_state=na.SEED,
                        use_oob=True, n_jobs=-1, **na.M6_FLAGS)
    sel.fit(Xtr, ytr)
    order = list(sel.selected_features_)
    pool = sel._get_active_candidate_pool(Xtr, ytr, max(sizes))
    rng = np.random.default_rng(2026)
    src = list(rng.choice([f for f in pool if f not in order], size=N_SHADOW, replace=False))
    shadows = {}
    for c in src:
        sh = f"shadow__{c}"
        Xtr[sh] = rng.permutation(Xtr[c].to_numpy())
        shadows[sh] = c
    print(f"\n=== {name}: N_train={len(ytr)}, P={X.shape[1]}, pool={len(pool)}", flush=True)
    rows = []
    for s in sizes:
        S = order[:s]
        cands = [f for f in pool if f not in S] + list(shadows)
        t0 = time.time()
        p_bases = np.vstack([na.p_true_of(Xtr, ytr, S, r + 1000) for r in range(R)])
        res = Parallel(n_jobs=-1)(delayed(candidate_stats)(Xtr, ytr, S, f, R, p_bases) for f in cands)
        sig_base = float(p_bases.std(axis=0, ddof=1).mean()) if s > 0 else 0.0
        for d in res:
            rows.append(dict(dataset=name, size=s, sigma_base=sig_base, is_shadow=d["candidate"] in shadows,
                             shadow_of=shadows.get(d["candidate"], ""), **d))
        print(f"  |S|={s:>2}: {len(cands)} candidates x {R} replicates ({time.time() - t0:5.1f}s)", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=20)
    ap.add_argument("--datasets", nargs="+", default=list(na.DATASETS), choices=list(na.DATASETS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "topg_sigma_raw.csv"
    done = set(pd.read_csv(raw, usecols=["dataset"])["dataset"]) if raw.exists() else set()
    for name in args.datasets:
        if name in done:
            print(f"[skip] {name}"); continue
        t0 = time.time()
        df = run_dataset(name, na.DATASETS[name], args.replicates)
        df.to_csv(raw, mode="a", header=not raw.exists(), index=False)
        print(f"[{name}] {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
