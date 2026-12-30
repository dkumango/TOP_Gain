#!/usr/bin/env python3
"""
topg_runtime_benchmark.py
=========================
Selection-time study under identical, stated parallel settings (self-review item B4).

The CC18 benchmark ran every selector with its own default parallelism (TOPG and Python baselines: all
10 cores via joblib; VSURF: PSOCK cluster with 9 workers; varSelRF: single-threaded by design), so its
timings are not a like-for-like comparison. Here every selector is timed on the same folds, one call at a
time on an otherwise idle machine, under one setting per run:

  --cores 1   every method on one core (joblib n_jobs=1, VSURF parallel=FALSE, BLAS/OpenMP threads = 1)
  --cores 10  every method may use all 10 cores (joblib n_jobs=10, VSURF ncores=10); varSelRF has no
              parallel option and stays single-threaded

Unit: CC18 datasets (topg_screening_cc18.csv, eligible rows), repeat seed 1, fold 1 of the benchmark's
StratifiedKFold, fold-wise median imputation, max_k = max(K) as in topg_run_cc18.py. Selection only; no
classifiers are trained. One warm-up call per method on a small synthetic problem precedes the timings
(joblib worker start-up, Rscript start-up), and is discarded.

A9 baselines (added 2026-11-07): STG (torch, in-process), Sequential Attention (TensorFlow) and Powershap (CatBoost)
in the Python 3.12 bridges get the same core count through the environment variable TOPG_N_JOBS (torch.set_num_threads,
TensorFlow intra/inter-op threads, CatBoost thread_count). Run with --methods STG "Sequential Attention" Powershap.

Recorded per (dataset, method): wall-clock seconds of the selector call; for varSelRF / VSURF also the
R-internal fitting time (without the CSV bridge); the selected list, to check that the worker count does
not change any selection.

A13 (added 2026-11-26): TOP-Gain-Agg (subsample aggregation, topg_run_sensitivity.topg_agg) is re-timed together with
TOP-Gain and Powershap in one session:  --methods TOPG TOPG-Agg Powershap --outdir exp_result/topg_e3_runtime

Usage (from the exp_code folder):  python topg_runtime_benchmark.py --cores 10 ; python topg_runtime_benchmark.py --cores 1
Outputs: exp_result/topg_runtime/topg_runtime_c<cores>.csv (resumable; --outdir changes the folder)
"""
from __future__ import annotations

import argparse
import os
import sys

_ap = argparse.ArgumentParser()
_ap.add_argument("--cores", type=int, required=True)
_ap.add_argument("--datasets", nargs="+", default=None)
_ap.add_argument("--methods", nargs="+", default=None)
_ap.add_argument("--outdir", default=None)
ARGS = _ap.parse_args()
if ARGS.cores == 1:  # must be set before numpy / sklearn are imported
    for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[_v] = "1"
# thread count for the A9 baselines (STG/torch in-process; Sequential Attention/TensorFlow and Powershap/CatBoost in the
# Python 3.12 bridges, which inherit the environment)
os.environ["TOPG_N_JOBS"] = str(ARGS.cores)

import platform  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_baselines as tb  # noqa: E402
import topg_common as tc  # noqa: E402
import topg_run_cc18 as rc  # noqa: E402
import topg_run_wrapper_baselines as w  # noqa: E402

OUT = HERE.parent / "exp_result" / "topg_runtime"
SEED = 1
METHODS = ["TOPG"] + list(rc.PY_BASELINES)


def select(method, X_tr, y_tr, max_k, cores):
    if method == "TOPG-Agg":
        import topg_run_sensitivity as rs
        return rs.topg_agg(X_tr, y_tr, max_k, SEED, n_jobs=cores)
    if method.startswith(("TOPG T=", "Net gain T=")):      # A15, part 2: number of trees
        trees = int(method.split("=")[1])
        kw = dict(max_features=max_k, surrogate_estimators=trees, random_state=SEED, use_oob=True, n_jobs=cores)
        if method.startswith("TOPG"):
            sel = w.SRAFSAblation(**kw, **w.VARIANTS["M6"][1])
        else:
            sel = w.OOBAccuracyWrapper(criterion=w.VARIANTS["M9"][1]["_criterion"], enable_g4_g3=False,
                                       enable_class_weight=False, enable_smoothing=False, pair_search=False,
                                       min_g4=0.0, objective_mode="g1_only", **kw)
        return list(sel.fit(X_tr, y_tr).selected_features_)[:max_k]
    if method == "TOPG":
        _, params = w.VARIANTS["M6"]
        sel = w.SRAFSAblation(max_features=max_k, surrogate_estimators=w.SURROGATE_TREES, random_state=SEED,
                              use_oob=True, n_jobs=cores, **params)
        return list(sel.fit(X_tr, y_tr).selected_features_)[:max_k]
    tb.RANDOM_STATE = SEED
    tb.N_JOBS = cores
    return list(rc.PY_BASELINES[method](X_tr, y_tr, max_k))[:max_k]


def main():
    cores = ARGS.cores
    methods = ARGS.methods or METHODS
    out = Path(ARGS.outdir) if ARGS.outdir else OUT
    out.mkdir(parents=True, exist_ok=True)
    out_csv = out / f"topg_runtime_c{cores}.csv"
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["dataset", "method"])
    have = set(zip(done["dataset"], done["method"]))
    print(f"cores={cores}; {platform.processor()}; logical CPUs {os.cpu_count()}; Python {platform.python_version()}")

    # warm-up (discarded)
    rng = np.random.default_rng(0)
    Xw = pd.DataFrame(rng.normal(size=(300, 30)), columns=[f"w{i}" for i in range(30)])
    yw = pd.Series((Xw["w0"] + Xw["w1"] + rng.normal(size=300) > 0).astype(int))
    for m in methods:
        select(m, Xw, yw, 10, cores)
    print("warm-up done", flush=True)

    scr = pd.read_csv(rc.SCREEN)
    eligible = scr[scr["eligible"]].sort_values("P_used")
    if ARGS.datasets:
        eligible = eligible[eligible["name"].isin(ARGS.datasets)]
    for _, r in eligible.iterrows():
        name, did = r["name"], int(r["did"])
        todo = [m for m in methods if (name, m) not in have]
        if not todo:
            continue
        X, y = tc.load_bio_dataset(name, did, impute_numeric=False)
        max_k = max(rc.k_targets(X.shape[1]).values())
        tr, te = next(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y))
        X_tr, _ = rc.impute_fold(X.iloc[tr], X.iloc[te])
        y_tr = y.iloc[tr]
        rows = []
        for m in todo:
            tb.LAST_R_FIT_SEC = None
            t0 = time.perf_counter()
            chosen = select(m, X_tr, y_tr, max_k, cores)
            wall = time.perf_counter() - t0
            rows.append(dict(dataset=name, P=X.shape[1], N_train=len(tr), method=m, cores=cores, wall_sec=wall,
                             r_fit_sec=tb.LAST_R_FIT_SEC if m in ("varSelRF", "VSURF") else np.nan,
                             selected=";".join(map(str, chosen))))
            print(f"  {name} (P={X.shape[1]}) {m}: {wall:.1f}s", flush=True)
        new = pd.DataFrame(rows)
        done = pd.concat([done, new], ignore_index=True) if len(done) else new
        done.to_csv(out_csv, index=False)


if __name__ == "__main__":
    main()
