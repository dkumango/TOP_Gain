#!/usr/bin/env python3
"""
topg_analyze_ranking_repro.py
=============================
Analysis of amendment A15, parts 1 and 1b (written before any result was read). The dataset is the statistical unit.
Outputs in exp_result/topg_a15_ranking/: topg_a15_reliability.csv (per cell), topg_a15_ranking_tests.csv,
topg_a15_floor_tests.csv, topg_a15_noise_components.csv, topg_a15_first_six.csv
Usage (from the exp_code folder):  python topg_analyze_ranking_repro.py [--check]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata, wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_stats as ts  # noqa: E402

RES = HERE.parent / "exp_result"
OUT = RES / "topg_a15_ranking"
OTHERS = ["net", "brier", "logloss", "acc", "bacc", "sign"]
MEASURES = ["spearman", "top1", "top5", "icc"]


def cell(M: np.ndarray, names: np.ndarray) -> dict:
    """M = candidates x replicates. Same measures and tie-breaks as topg_run_noise_analysis.reliability."""
    iu = np.triu_indices(M.shape[1], 1)
    Rk = np.apply_along_axis(rankdata, 0, M)
    with np.errstate(all="ignore"):
        rho = np.corrcoef(Rk.T)[iu]
    nr = np.argsort(np.argsort(names))
    best = [np.lexsort((nr, M[:, j]))[-1] for j in range(M.shape[1])]
    tops = [set(np.lexsort((nr, -M[:, j]))[:5]) for j in range(M.shape[1])]
    t1 = np.mean([best[a] == best[b] for a, b in zip(*iu)])
    t5 = np.mean([len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for a, b in zip(*iu)])
    btw, wth = M.mean(1).var(ddof=1), M.var(axis=1, ddof=1).mean()
    return dict(spearman=np.nanmean(rho), top1=t1, top5=t5, icc=btw / (btw + wth) if btw + wth > 0 else np.nan)


def reliability(raw, keys, criteria):
    out = []
    for k, g in raw.groupby(keys):
        for c in criteria:
            P = g.pivot(index="candidate", columns="replicate", values=c)
            out.append({**dict(zip(keys, k)), "criterion": c, **cell(P.to_numpy(), P.index.to_numpy().astype(str))})
    return pd.DataFrame(out)


def one(name):
    raw = pd.read_csv(OUT / f"topg_a15_scores_{name}.csv.gz", dtype={"candidate": str})
    fl = pd.read_csv(OUT / f"topg_a15_floor_{name}.csv", dtype={"candidate": str})
    raw = raw.merge(fl[["path", "size", "candidate", "floor_F1", "floor_F2"]], on=["path", "size", "candidate"],
                    validate="many_to_one")
    raw["F1"], raw["F2"] = raw["TOPG"] - raw["floor_F1"], raw["TOPG"] - raw["floor_F2"]
    return reliability(raw, ["dataset", "path", "size", "perturbation"], ["TOPG"] + OTHERS + ["NEG", "F1", "F2"]), fl


def paired(d):
    d = np.asarray(d, float)
    b = np.random.default_rng(42).choice(d, (10000, len(d))).mean(1)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return dict(diff=d.mean(), ci_lo=np.quantile(b, .025), ci_hi=np.quantile(b, .975), wins=int((d > 0).sum()),
                losses=int((d < 0).sum()), n=len(d), p=p)


def compare(T, pairs):
    rows = [dict(a=a, b=b, mean_a=T[a].mean(), mean_b=T[b].mean(), **paired(T[a] - T[b])) for a, b in pairs]
    for r, p in zip(rows, ts.holm([r["p"] for r in rows])):
        r["p_holm"] = p
    return rows


def main():
    files = sorted(OUT.glob("topg_a15_scores_*.csv.gz"))
    names = [f.name[len("topg_a15_scores_"):-len(".csv.gz")] for f in files]
    if len(names) != 24:
        raise SystemExit(f"{len(names)} datasets finished, 24 expected")
    res = Parallel(n_jobs=6)(delayed(one)(n) for n in names)
    rel = pd.concat([r[0] for r in res]); fl = pd.concat([r[1] for r in res])
    rel.to_csv(OUT / "topg_a15_reliability.csv", index=False)
    tests, floor = [], []
    for pert in ["data", "seed"]:
        for m in MEASURES:
            for path in ["all", "TOPG", "net", "random"]:
                q = rel[(rel.perturbation == pert) & ((rel.path == path) | (path == "all"))]
                T = q.groupby(["dataset", "criterion"])[m].mean().unstack()
                tag = dict(perturbation=pert, measure=m, path=path,
                           primary=(pert == "data" and m == "spearman" and path == "all"))
                tests += [{**tag, **r} for r in compare(T, [("TOPG", o) for o in OTHERS])]
                tests.append({**tag, "a": "NEG", "b": "", "mean_a": T["NEG"].mean()})
                floor += [{**tag, **r} for r in compare(T, [("F1", "net"), ("F2", "net")])]
                floor += [{**tag, "a": f, "b": "TOPG", "mean_a": T[f].mean(), "mean_b": T["TOPG"].mean(),
                           **paired(T[f] - T["TOPG"])} for f in ["F1", "F2"]]
    tests, floor = pd.DataFrame(tests), pd.DataFrame(floor)
    tests.to_csv(OUT / "topg_a15_ranking_tests.csv", index=False)
    floor.to_csv(OUT / "topg_a15_floor_tests.csv", index=False)
    g = fl.groupby(["dataset", "path", "size"])
    comp = g.agg(base=("sigma_base", "first"), cand=("sigma_cand", "median"), delta=("sigma_delta", "median"))
    comp["p90_p10"] = g.sigma_delta.quantile(.9) / g.sigma_delta.quantile(.1)
    comp.reset_index().to_csv(OUT / "topg_a15_noise_components.csv", index=False)
    # first six datasets at the dataset level (descriptive)
    old = pd.read_csv(RES / "topg_noise_analysis" / "topg_noise_reliability.csv")
    six = []
    for pert in ["data", "seed"]:
        for m in MEASURES:
            T = old[old.perturbation == pert].groupby(["dataset", "criterion"])[m].mean().unstack()
            six += [dict(perturbation=pert, measure=m, **r) for r in compare(T, [("TOPG", o) for o in OTHERS[:-1]])]
    pd.DataFrame(six).to_csv(OUT / "topg_a15_first_six.csv", index=False)
    pd.set_option("display.width", 220)
    c = ["path", "b", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "wins", "losses", "p_holm"]
    for pert in ["data", "seed"]:
        print(f"\n== Spearman, {pert} perturbation"); print(tests[(tests.perturbation == pert) & (tests.measure == "spearman")][c].round(4).to_string(index=False))
        print(floor[(floor.perturbation == pert) & (floor.measure == "spearman")][["a"] + c].round(4).to_string(index=False))
    print(tests[(tests.path == "all") & (tests.measure != "spearman")][["perturbation", "measure"] + c[1:]].round(4).to_string(index=False))
    print(comp.groupby(["path", "size"]).median().round(4))


def check():
    """The vectorised measures must reproduce the stored reliability of the first analysis."""
    raw = pd.read_csv(RES / "topg_noise_analysis" / "topg_noise_scores_raw.csv")
    k = ["dataset", "size", "perturbation"]
    new = reliability(raw, k, ["TOPG", "net", "brier", "logloss", "acc", "bacc", "NEG"])
    old = pd.read_csv(RES / "topg_noise_analysis" / "topg_noise_reliability.csv")
    m = old.merge(new, on=k + ["criterion"], suffixes=("", "_n"))
    assert len(m) == len(old) == 336
    print("max absolute difference:", {q: float((m[q] - m[q + "_n"]).abs().max()) for q in MEASURES})


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
