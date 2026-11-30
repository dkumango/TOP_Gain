#!/usr/bin/env python3
"""
topg_analyze_e1.py
==================
Analysis of amendment A12 (registered 2026-11-23 before any result was computed): is the net-gain criterion as
stable as TOP-Gain when it is given more surrogate trees?

Data (CC18, 26 datasets, repeats 1-3; dataset-level means over K, the four classifiers and the repeats, as in
topg_analyze_sensitivity.py):
  TOP-Gain T=40 and net gain T=40   main benchmark        exp_result/topg_cc18/
  TOP-Gain T=80, T=160              amendment A8          exp_result/topg_sensitivity/
  net gain T=80, T=160              amendment A12         exp_result/topg_e1_netgain_T/

Registered comparisons (two-sided Wilcoxon over datasets, Holm over the three comparisons within each outcome;
primary outcome Phi, secondary ROC-AUC; mean difference with bootstrap 95% CI):
  (i)   TOP-Gain T=80  - net gain T=80
  (ii)  TOP-Gain T=160 - net gain T=160
  (iii) net gain T=160 - TOP-Gain T=40
Selection times (median over datasets of the per-fold time, benchmark parallelism) are descriptive.

Usage (from the exp_code folder):  python topg_analyze_e1.py
Output: exp_result/topg_e1_analysis/topg_e1_comparisons.csv, topg_e1_means.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_analyze_sensitivity as sa  # noqa: E402
import topg_stats as ts  # noqa: E402

OUT = HERE.parent / "exp_result" / "topg_e1_analysis"
SEEDS = [1, 2, 3]
NET = "Net probability gain"
LAB = {"TOPG": "TOP-Gain T=40", "TOPG T=80": "TOP-Gain T=80", "TOPG T=160": "TOP-Gain T=160",
       NET: "Net gain T=40", f"{NET} T=80": "Net gain T=80", f"{NET} T=160": "Net gain T=160"}
COMP = [("(i)", "TOPG T=80", f"{NET} T=80"), ("(ii)", "TOPG T=160", f"{NET} T=160"),
        ("(iii)", f"{NET} T=160", "TOPG")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = sa.load("topg_cc18", SEEDS)
    base = base[base["method"].isin(["TOPG", NET])]
    a8 = sa.load("topg_sensitivity", SEEDS)
    a8 = a8[a8["method"].isin(["TOPG T=80", "TOPG T=160"])]
    e1 = sa.load("topg_e1_netgain_T", SEEDS)
    d = pd.concat([base, a8, e1], ignore_index=True)
    n_ds = {m: d[d.method == m].dataset.nunique() for m in LAB}
    print("datasets per method:", n_ds)
    if min(n_ds.values()) < 26:
        raise SystemExit("E1 incomplete: not all 26 datasets for every method")
    rows, means = [], []
    for met, name in [("nogueira_stability", "Stability"), ("roc_auc", "ROC-AUC")]:
        t = sa.table(d, met)
        claim_n = t[list(LAB)].dropna()
        if len(claim_n) != 26:
            raise SystemExit(f"{name}: complete data for {len(claim_n)} datasets, expected 26")
        for m in LAB:
            means.append(dict(outcome=name, method=LAB[m], mean=t[m].mean()))
        g = []
        for tag, a, b in COMP:
            g.append(dict(comparison=tag, outcome=name, a=LAB[a], b=LAB[b], **sa.paired(t[a] - t[b])))
        ph = ts.holm([x["p"] for x in g])
        for x, p in zip(g, ph):
            x["p_holm"] = p
        rows += g
    tt = d.groupby(["dataset", "method"])["mean_selection_time_sec"].mean().unstack().median()
    for m in LAB:
        means.append(dict(outcome="Time/fold (s, median over datasets)", method=LAB[m], mean=tt[m]))
    res, mean = pd.DataFrame(rows), pd.DataFrame(means)
    res.to_csv(OUT / "topg_e1_comparisons.csv", index=False)
    mean.to_csv(OUT / "topg_e1_means.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    print(mean.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
