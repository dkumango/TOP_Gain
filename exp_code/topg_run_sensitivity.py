#!/usr/bin/env python3
"""
topg_run_sensitivity.py
=======================
Hyperparameter sensitivity of TOPG (self-review item B2), as registered in protocol amendment A8.
One setting is changed at a time from the default (T = 40 trees, maximum depth 5, pool factor 1.0):

  Part A (CC18, all 26 eligible datasets, repeats 1-3):  T in {20, 80, 160};  max_depth in {3, 8}
  Part B (AMLB datasets with P > 150, i.e. where the candidate pool is active, repeat 1):
         pool_size_factor in {0.5, 2.0}  (pool m = min(P, factor * max(200, 5K)))
  Part C (amendment A12, CC18, repeats 1-3): the net-gain wrapper (M9) with T in {80, 160};
         outputs in exp_result/topg_e1_netgain_T/ (the A8 files are not touched)
  Part D (amendment A13, CC18, repeats 1-3): TOP-Gain-Agg, subsample aggregation of default TOP-Gain
         (B = 5 stratified 50% subsamples, truncated Borda count); outputs in exp_result/topg_e3_agg/

  Part E (amendment A15, CC18, repeats 1-3): the wrapper with the net sign count as criterion (T = 40);
         outputs in exp_result/topg_a15_sign/

Everything else (folds, K grid, imputation, four classifiers, seeds) is exactly as in topg_run_cc18.py; the
default TOPG results are taken from the main benchmark files.

Usage (from the exp_code folder):  python topg_run_sensitivity.py --part A ; ... --part B ; ... --part C ; ... --part D
Outputs: exp_result/topg_sensitivity/topg_cc18_s<seed>_<dataset>.csv (same format as the benchmark)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_run_cc18 as rc  # noqa: E402
import topg_run_wrapper_baselines as w  # noqa: E402

OUT = HERE.parent / "exp_result" / "topg_sensitivity"
SCREEN = {"A": rc.SCREEN, "B": HERE.parent / "exp_result" / "topg_dataset_screening" / "topg_screening_amlb.csv",
          "C": rc.SCREEN, "D": rc.SCREEN, "E": rc.SCREEN}
OUT_C = HERE.parent / "exp_result" / "topg_e1_netgain_T"
OUT_D = HERE.parent / "exp_result" / "topg_e3_agg"
OUT_E = HERE.parent / "exp_result" / "topg_a15_sign"
AGG_B, AGG_FRACTION = 5, 0.5          # fixed a priori (A13)
SENS = {
    "A": {"TOPG T=20": dict(surrogate_estimators=20), "TOPG T=80": dict(surrogate_estimators=80),
          "TOPG T=160": dict(surrogate_estimators=160), "TOPG depth=3": dict(max_depth=3),
          "TOPG depth=8": dict(max_depth=8)},
    "B": {"TOPG pool x0.5": dict(pool_size_factor=0.5), "TOPG pool x2": dict(pool_size_factor=2.0)},
    "C": {"Net probability gain T=80": dict(surrogate_estimators=80),
          "Net probability gain T=160": dict(surrogate_estimators=160)},
    "D": {"TOPG-Agg": {}},
    "E": {"OOB sign count": dict(objective_mode="sign")},
}
ALL = {**SENS["A"], **SENS["B"], **SENS["C"], **SENS["D"], **SENS["E"]}
_orig_select = rc.select


def topg_list(X, y, max_k, seed, **extra):
    _, params = w.VARIANTS["M6"]
    kw = dict(max_features=max_k, surrogate_estimators=w.SURROGATE_TREES, random_state=seed, use_oob=True, n_jobs=-1)
    kw.update(params)
    kw.update(extra)
    return list(w.SRAFSAblation(**kw).fit(X, y).selected_features_)[:max_k]


def topg_agg(X_tr, y_tr, max_k, seed, n_jobs=-1):
    """TOP-Gain-Agg (A13): default TOP-Gain on B stratified subsamples of 50% (random_state = 1000*seed + b),
    lists aggregated by a truncated Borda count (position r gets max_k - r + 1 points); ties: number of lists
    containing the feature, then column name."""
    from sklearn.model_selection import StratifiedShuffleSplit
    points, count = {}, {}
    for b in range(1, AGG_B + 1):
        idx, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=AGG_FRACTION,
                                             random_state=1000 * seed + b).split(X_tr, y_tr))
        lst = topg_list(X_tr.iloc[idx], y_tr.iloc[idx], max_k, seed, n_jobs=n_jobs)
        for r, f in enumerate(lst, start=1):
            points[f] = points.get(f, 0) + (max_k - r + 1)
            count[f] = count.get(f, 0) + 1
    order = sorted(points, key=lambda f: (-points[f], -count[f], str(f)))
    return order[:max_k]


def select(method, X_tr, y_tr, max_k, seed):
    if method not in ALL:
        return _orig_select(method, X_tr, y_tr, max_k, seed)
    if method in SENS["D"]:
        return topg_agg(X_tr, y_tr, max_k, seed)
    if method in SENS["C"]:                       # net-gain wrapper exactly as in topg_run_cc18.select, T changed
        _, params = w.VARIANTS["M9"]
        kw = dict(max_features=max_k, surrogate_estimators=w.SURROGATE_TREES, random_state=seed, use_oob=True,
                  n_jobs=-1)
        kw.update(SENS["C"][method])
        sel = w.OOBAccuracyWrapper(criterion=params["_criterion"], enable_g4_g3=False, enable_class_weight=False,
                                   enable_smoothing=False, pair_search=False, min_g4=0.0, objective_mode="g1_only",
                                   **kw)
        return list(sel.fit(X_tr, y_tr).selected_features_)[:max_k]
    _, params = w.VARIANTS["M6"]
    kw = dict(max_features=max_k, surrogate_estimators=w.SURROGATE_TREES, random_state=seed, use_oob=True, n_jobs=-1)
    kw.update(params)
    kw.update(ALL[method])
    sel = w.SRAFSAblation(**kw)
    return list(sel.fit(X_tr, y_tr).selected_features_)[:max_k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B", "C", "D", "E"], required=True)
    ap.add_argument("--datasets", nargs="+", default=None)
    args = ap.parse_args()
    rc.select = select
    rc.OUT = {"C": OUT_C, "D": OUT_D, "E": OUT_E}.get(args.part, OUT)
    rc.OUT.mkdir(parents=True, exist_ok=True)
    scr = pd.read_csv(SCREEN[args.part])
    eligible = scr[scr["eligible"]].sort_values("P_used")
    seeds = [1, 2, 3]
    if args.part == "B":
        eligible = eligible[eligible["P_used"] > 150]
        seeds = [1]
    if args.datasets:
        eligible = eligible[eligible["name"].isin(args.datasets)]
    methods = list(SENS[args.part])
    cache = {}
    for seed in seeds:
        t0 = time.time()
        for _, r in eligible.iterrows():
            rc.run(seed, r["name"], int(r["did"]), methods, cache)
        print(f"[part {args.part} seed {seed}] {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
