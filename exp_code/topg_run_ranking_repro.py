#!/usr/bin/env python3
"""
topg_run_ranking_repro.py
=========================
Amendment A15, parts 1 and 1b: ranking reproducibility of the selection criteria with the dataset as the unit, on
three search paths, with floor estimates from independent forest seeds. See topg_dataset_selection_protocol.md, A15.

Outputs in exp_result/topg_a15_ranking/:
  topg_a15_scores_<dataset>.csv.gz  one row per path, size, perturbation, replicate and candidate (all criteria)
  topg_a15_floor_<dataset>.csv      one row per path, size and candidate (noise components, floors F1 and F2)
  topg_a15_paths_<dataset>.csv      the three orders
Usage (from the exp_code folder):  python topg_run_ranking_repro.py [--datasets ...] [--check]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_common as tc  # noqa: E402
import topg_run_cc18 as rc  # noqa: E402
import topg_run_wrapper_baselines as w  # noqa: E402

OUT = HERE.parent / "exp_result" / "topg_a15_ranking"
SIZES, R, SEED, TREES, DEPTH, EPS = [1, 3, 6, 10], 20, 1, 40, 5, 1e-3
FIRST_ANALYSIS = ["qsar-biodeg", "Bioresponse"]          # used in the first analysis: not in the primary test


def proba(X, y, cols, seed):
    """OOB class probabilities of the surrogate forest; cols are column positions, already in name order."""
    est = RandomForestClassifier(n_estimators=TREES, max_depth=DEPTH, min_samples_leaf=2, oob_score=True,
                                 random_state=seed, n_jobs=1).fit(X[:, cols], y)
    return np.nan_to_num(est.oob_decision_function_, nan=1.0 / len(est.classes_)), est.classes_


def p_true(X, y, cols, seed):
    P, cl = proba(X, y, cols, seed)
    return P[np.arange(len(y)), np.searchsorted(cl, y)]


def scores(X, y, cols, seed, base):
    P, cl = proba(X, y, cols, seed)
    onehot = (y[:, None] == cl[None, :]).astype(float)
    pt = (P * onehot).sum(1)
    d = pt - base
    pred = cl[np.argmax(P, axis=1)]
    return dict(TOPG=np.maximum(0, d).mean(), NEG=np.maximum(0, -d).mean(), net=pt.mean(),
                brier=-((P - onehot) ** 2).sum(1).mean(), logloss=np.log(np.clip(pt, EPS, 1)).mean(),
                acc=(pred == y).mean(), bacc=balanced_accuracy_score(y, pred), sign=np.sign(d).mean())


def one_candidate(X, y, S, f, rank, subs, b_seed, b_data, b_floor):
    cols = sorted(S + [f], key=lambda j: rank[j])
    rows = [dict(perturbation="seed", replicate=r, **scores(X, y, cols, r, b_seed[r])) for r in range(R)]
    rows += [dict(perturbation="data", replicate=r, **scores(X[subs[r]], y[subs[r]], cols, 42, b_data[r]))
             for r in range(R)]
    Pc = np.vstack([p_true(X, y, cols, 100 + r) for r in range(R)])
    D = Pc - b_floor
    m, s = D.mean(0), D.std(0, ddof=1)
    z = np.divide(m, s, out=np.zeros_like(m), where=s > 0)
    epos = np.where(s > 0, m * norm.cdf(z) + s * norm.pdf(z), np.maximum(m, 0))
    fl = dict(sigma_cand=Pc.std(0, ddof=1).mean(), sigma_delta=s.mean(), floor_F1=s.mean() / np.sqrt(2 * np.pi),
              floor_F2=float((epos - np.maximum(m, 0)).mean()))
    return rows, fl


def orders(Xdf, y, k):
    kw = dict(max_features=k, surrogate_estimators=TREES, random_state=SEED, use_oob=True, n_jobs=-1)
    t = w.SRAFSAblation(**kw, **w.VARIANTS["M6"][1])
    pool = t._get_active_candidate_pool(Xdf, np.asarray(y), k)
    top = list(t.fit(Xdf, y).selected_features_)
    net = w.OOBAccuracyWrapper(criterion=w.VARIANTS["M9"][1]["_criterion"], enable_g4_g3=False,
                               enable_class_weight=False, enable_smoothing=False, pair_search=False, min_g4=0.0,
                               objective_mode="g1_only", **kw)
    net = list(net.fit(Xdf, y).selected_features_)
    # name order first: the pool of the algorithm comes from a set and has no fixed order
    rnd = list(np.random.default_rng(2026).permutation(sorted(pool))[:k])
    return pool, {"TOPG": top, "net": net, "random": rnd}


def run_dataset(name, X, y):
    tr, te = next(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    Xdf = rc.impute_fold(X.iloc[tr], X.iloc[te])[0].reset_index(drop=True)
    yv = np.asarray(y.iloc[tr])
    pool, paths = orders(Xdf, pd.Series(yv), max(SIZES))
    pool = sorted(pool)
    names = pool                                          # numeric matrix restricted to the pool, in name order
    A = np.asfortranarray(np.column_stack([np.asarray(Xdf[c], dtype=np.float32) for c in names]))
    A = np.ascontiguousarray(A)
    pos = {c: i for i, c in enumerate(names)}
    rank = list(range(len(names)))
    subs = [train_test_split(np.arange(len(yv)), train_size=0.8, stratify=yv, random_state=r)[0] for r in range(R)]
    raw, floors = [], []
    for path, order in paths.items():
        for s in SIZES:
            S = [pos[c] for c in order[:s]]
            Sc = sorted(S)
            t0 = time.time()
            jobs = [delayed(p_true)(A, yv, Sc, r + 1000) for r in range(R)]
            jobs += [delayed(p_true)(A[subs[r]], yv[subs[r]], Sc, 1042) for r in range(R)]
            jobs += [delayed(p_true)(A, yv, Sc, r + 1100) for r in range(R)]
            b = Parallel(n_jobs=-1)(jobs)
            b_seed, b_data, b_floor = b[:R], b[R:2 * R], np.vstack(b[2 * R:])
            cand = [i for i in range(len(names)) if i not in set(S)]
            res = Parallel(n_jobs=-1)(delayed(one_candidate)(A, yv, S, f, rank, subs, b_seed, b_data, b_floor)
                                      for f in cand)
            sb = b_floor.std(0, ddof=1).mean()
            for f, (rows, fl) in zip(cand, res):
                key = dict(dataset=name, path=path, size=s, candidate=names[f])
                raw += [{**key, **q} for q in rows]
                floors.append({**key, "sigma_base": sb, **fl})
            print(f"  {name} {path:<6} |S|={s:>2} {len(cand)} candidates ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(floors).to_csv(OUT / f"topg_a15_floor_{name}.csv", index=False)
    pd.DataFrame({k: pd.Series(v) for k, v in paths.items()}).to_csv(OUT / f"topg_a15_paths_{name}.csv", index=False)
    # written last: its presence marks a finished dataset
    pd.DataFrame(raw).to_csv(OUT / f"topg_a15_scores_{name}.csv.gz", index=False)


def check():
    """Numeric-matrix forests must equal the DataFrame forests of the first analysis (synthetic data only)."""
    import topg_run_noise_analysis as na
    X, y = tc.make_synthetic()
    c = sorted(X.columns)
    A, yv = X[c].to_numpy(np.float32), np.asarray(y)
    S, f = ["F_1", "F_3"], "F_2"
    base = na.p_true_of(X, yv, S, 1003)
    cols = sorted(c.index(q) for q in S)
    assert np.array_equal(base, p_true(A, yv, cols, 1003))
    old = na.score_candidate(X, yv, S, f, 3, base)
    new = scores(A, yv, sorted(cols + [c.index(f)]), 3, base)
    assert all(np.isclose(old[k], new[k], atol=1e-12) for k in na.CRITERIA), (old, new)
    print("check passed: identical scores for all criteria of the first analysis")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    OUT.mkdir(parents=True, exist_ok=True)
    scr = pd.read_csv(rc.SCREEN)
    e = scr[scr["eligible"] & ~scr["name"].isin(FIRST_ANALYSIS)].sort_values("P_used")
    assert len(e) == 24
    if a.datasets:
        e = e[e["name"].isin(a.datasets)]
    for _, r in e.iterrows():
        if (OUT / f"topg_a15_scores_{r['name']}.csv.gz").exists():
            continue
        t0 = time.time()
        X, y = tc.load_bio_dataset(r["name"], int(r["did"]), impute_numeric=False)
        assert X.shape == (r["N_used"], r["P_used"]), (r["name"], X.shape)
        run_dataset(r["name"], X, y)
        print(f"[{r['name']}] {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
