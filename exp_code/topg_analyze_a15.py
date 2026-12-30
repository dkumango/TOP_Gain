#!/usr/bin/env python3
"""
topg_analyze_a15.py
===================
Analysis of amendment A15, parts 2 and 3 (written before any result was read): controlled timing of the number of
trees, sign-count criterion, sign-based stopping. Outputs: exp_result/topg_a15_analysis/*.csv
Usage (from the exp_code folder):  python topg_analyze_a15.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_analyze_sensitivity as sa  # noqa: E402
from topg_analyze_ranking_repro import paired  # noqa: E402

RES = HERE.parent / "exp_result"
OUT = RES / "topg_a15_analysis"
NET, SIGN = "Net probability gain", "OOB sign count"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    base = sa.load("topg_cc18", [1, 2, 3])
    d = pd.concat([base[base["method"].isin(["TOPG", NET])], sa.load("topg_a15_sign", [1, 2, 3])], ignore_index=True)
    rows = []
    for met in ["nogueira_stability", "roc_auc"]:
        t = sa.table(d, met)[["TOPG", NET, SIGN]].dropna()
        if len(t) != 26:
            raise SystemExit(f"{met}: {len(t)} datasets, 26 expected")
        for a, b in [("TOPG", SIGN), (NET, SIGN)]:
            rows.append(dict(outcome=met, a=a, b=b, mean_a=t[a].mean(), mean_b=t[b].mean(), **paired(t[a] - t[b])))
    r = pd.DataFrame(rows)
    import topg_stats as ts
    i = r.index[r.a == "TOPG"]
    r.loc[i, "p_holm"] = ts.holm(list(r.loc[i, "p"]))
    r.to_csv(OUT / "topg_a15_sign_tests.csv", index=False); print(r.round(4).to_string(index=False))

    s = pd.read_csv(RES / "topg_a15_stopping" / "topg_a15_stopping.csv")
    t = s.groupby(["dataset", "panel"])[["K", "roc_auc", "accuracy"]].mean().unstack()
    if len(t) != 26:
        raise SystemExit("stopping incomplete")
    q = pd.DataFrame([dict(outcome=m, mean_stopped=t[m]["stopped"].mean(), mean_max=t[m]["max_k"].mean(),
                           **paired(t[m]["stopped"] - t[m]["max_k"])) for m in ["roc_auc", "accuracy"]])
    q.to_csv(OUT / "topg_a15_stopping_tests.csv", index=False); print(q.round(4).to_string(index=False))
    k = s[s.panel == "stopped"]; full = s[s.panel == "max_k"]
    print("stopped K:", k.K.describe().round(2).to_dict(), "folds stopping at the largest K:",
          int((k.K.values == full.K.values).sum()), "/", len(k))

    out = []
    for c in [10, 1]:
        x = pd.read_csv(RES / "topg_a15_runtime" / f"topg_runtime_c{c}.csv").pivot(index="dataset", columns="method", values="wall_sec")
        if len(x) != 26 or x.isna().any().any():
            raise SystemExit("timing incomplete")
        for m in x:
            out.append(dict(cores=c, method=m, total=x[m].sum(), median=x[m].median(),
                            ratio_total=x[m].sum() / x["TOPG T=40"].sum(), ratio_median=(x[m] / x["TOPG T=40"]).median()))
    o = pd.DataFrame(out); o.to_csv(OUT / "topg_a15_runtime_summary.csv", index=False); print(o.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
