#!/usr/bin/env python3
"""
topg_shadow_test.py
===================
Stage 1b, experiment 2 of the revision after the CSDA desk reject (plan: topg_revision_plan_csda_reject.md).

Does the floor of TOP-Gain make it select uninformative features more often than criteria without a floor?
Every original feature of the training fold gets a SHADOW: a random permutation of its column (same marginal
distribution and cardinality, no relation to y). The wrappers then select from originals + shadows, and we count
how many shadows they pick among the first K features.

Methods: TOP-Gain (beta = 0), TOP-Gain with partial correction G1 - 0.5 G2 (beta = 0.5), net probability gain,
OOB Brier score, OOB log-loss -- all with the benchmark configuration (topg_run_cc18.select; 40 trees, depth 5).
Data: the 26 CC18 datasets, repeat 1 (seed 1), the benchmark's 5 folds, fold-wise median imputation;
max K = the largest benchmark panel of the dataset (<= 20, <= P/2 of the original P).
Note: doubling P switches on the candidate pool (Section 2.5) for datasets with 76 <= P <= 150; the pool is the
same for all methods.

Output: exp_result/topg_floor_bias/topg_shadow_selections.csv (one row per dataset, fold, method; resumable)
Usage (from the exp_code folder):  python topg_shadow_test.py [--datasets ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_common as tc  # noqa: E402
import topg_run_cc18 as rc  # noqa: E402
import topg_run_wrapper_baselines as w  # noqa: E402

OUT = HERE.parent / "exp_result" / "topg_floor_bias"
SEED = 1
METHODS = ["TOPG", "TOPG beta=0.5", "Net probability gain", "OOB Brier score", "OOB log-loss"]


def select(method, X_tr, y_tr, max_k):
    if method == "TOPG beta=0.5":
        _, params = w.VARIANTS["M6"]
        params = {**params, "objective_mode": "full"}
        sel = w.SRAFSAblation(max_features=max_k, surrogate_estimators=w.SURROGATE_TREES, random_state=SEED,
                              use_oob=True, n_jobs=-1, alpha=1.0, beta=0.5, **params)
        return list(sel.fit(X_tr, y_tr).selected_features_)[:max_k]
    return rc.select(method, X_tr, y_tr, max_k, SEED)


def run(name, did, out_csv):
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    if not done.empty and name in set(done["dataset"]):
        print(f"[skip] {name}"); return
    X, y = tc.load_bio_dataset(name, did, impute_numeric=False)
    max_k = max(rc.k_targets(X.shape[1]).values())
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for fold, (tr, te) in enumerate(skf.split(X, y), start=1):
        X_tr, _ = rc.impute_fold(X.iloc[tr], X.iloc[te])
        X_tr = X_tr.reset_index(drop=True)
        y_tr = y.iloc[tr].reset_index(drop=True)
        rng = np.random.default_rng(1000 * SEED + fold)
        sh = pd.DataFrame({f"shadow__{c}": rng.permutation(X_tr[c].to_numpy()) for c in X_tr.columns})
        Xs = pd.concat([X_tr, sh], axis=1)
        nuniq = X_tr.nunique()
        for m in METHODS:
            t0 = time.time()
            chosen = select(m, Xs, y_tr, max_k)
            pos = [i + 1 for i, f in enumerate(chosen) if str(f).startswith("shadow__")]
            row = dict(dataset=name, did=did, P=X.shape[1], fold=fold, method=m, max_k=max_k,
                       time_sec=time.time() - t0, n_shadow=len(pos), first_shadow=min(pos) if pos else np.nan,
                       shadow_positions=json.dumps(pos),
                       shadow_n_unique=json.dumps([int(nuniq[f[len("shadow__"):]]) for f in chosen
                                                   if str(f).startswith("shadow__")]),
                       selected=json.dumps([str(f) for f in chosen]))
            for k in (5, 10, 15, 20):
                if k <= max_k:
                    row[f"shadow_in_top{k}"] = sum(p <= k for p in pos)
            rows.append(row)
        print(f"  {name} fold {fold}: " + ", ".join(f"{r['method']} {r['n_shadow']}" for r in rows[-len(METHODS):]),
              flush=True)
    new = pd.DataFrame(rows)
    (pd.concat([done, new], ignore_index=True) if not done.empty else new).to_csv(out_csv, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    scr = pd.read_csv(rc.SCREEN)
    el = scr[scr["eligible"]].sort_values("P_used")
    if args.datasets:
        el = el[el["name"].isin(args.datasets)]
    out_csv = OUT / "topg_shadow_selections.csv"
    for _, r in el.iterrows():
        t0 = time.time()
        run(r["name"], int(r["did"]), out_csv)
        print(f"[{r['name']}] {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
