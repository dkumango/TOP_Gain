#!/usr/bin/env python3
"""
topg_analyze_e3.py
==================
Analysis of amendment A13 (registered 2026-11-26 before any result was computed): does subsample aggregation make
TOP-Gain as stable as Powershap?

Data (CC18, 26 datasets, repeats 1-3; dataset-level means over K, the four classifiers and the repeats):
  TOP-Gain (T = 40), Powershap      main benchmark (A3, A9)   exp_result/topg_cc18/
  TOP-Gain T = 160                  sensitivity study (A8)    exp_result/topg_sensitivity/
  TOP-Gain-Agg                      amendment A13             exp_result/topg_e3_agg/

Registered comparisons (two-sided Wilcoxon over datasets, Holm over the four comparisons; mean differences with
bootstrap 95% CIs):
  (i)   Phi:     TOP-Gain-Agg - Powershap
  (ii)  Phi:     TOP-Gain-Agg - TOP-Gain
  (iii) ROC-AUC: TOP-Gain-Agg - Powershap
  (iv)  ROC-AUC: TOP-Gain-Agg - TOP-Gain
Descriptive only: TOP-Gain T = 160 - Powershap (Phi and ROC-AUC), and TOP-Gain - Powershap in Phi on CC18 and on the
AMLB suite (requested by the pre-submission review; not part of A13's confirmatory family).

Usage (from the exp_code folder):  python topg_analyze_e3.py
Output: exp_result/topg_e3_analysis/topg_e3_comparisons.csv, topg_e3_descriptive.csv, topg_e3_means.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_analyze_sensitivity as sa  # noqa: E402
import topg_stats as ts  # noqa: E402

OUT = HERE.parent / "exp_result" / "topg_e3_analysis"
SEEDS = [1, 2, 3]
PS = "Powershap"
LAB = {"TOPG": "TOP-Gain", "TOPG T=160": "TOP-Gain T=160", "TOPG-Agg": "TOP-Gain-Agg", PS: "Powershap"}
COMP = [("(i)", "nogueira_stability", "Stability", "TOPG-Agg", PS),
        ("(ii)", "nogueira_stability", "Stability", "TOPG-Agg", "TOPG"),
        ("(iii)", "roc_auc", "ROC-AUC", "TOPG-Agg", PS),
        ("(iv)", "roc_auc", "ROC-AUC", "TOPG-Agg", "TOPG")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = sa.load("topg_cc18", SEEDS)
    base = base[base["method"].isin(["TOPG", PS])]
    a8 = sa.load("topg_sensitivity", SEEDS)
    a8 = a8[a8["method"] == "TOPG T=160"]
    e3 = sa.load("topg_e3_agg", SEEDS)
    d = pd.concat([base, a8, e3], ignore_index=True)
    n_ds = {m: d[d.method == m].dataset.nunique() for m in LAB}
    print("datasets per method:", n_ds)
    if min(n_ds.values()) < 26:
        raise SystemExit("E3 incomplete: not all 26 datasets for every method")
    tabs = {met: sa.table(d, met) for met in ["nogueira_stability", "roc_auc"]}
    for met, t in tabs.items():
        if len(t[list(LAB)].dropna()) != 26:
            raise SystemExit(f"{met}: incomplete data")
    rows = [dict(comparison=tag, outcome=name, a=LAB[a], b=LAB[b], **sa.paired(tabs[met][a] - tabs[met][b]))
            for tag, met, name, a, b in COMP]
    for x, p in zip(rows, ts.holm([x["p"] for x in rows])):
        x["p_holm"] = p
    desc = []
    for met, name in [("nogueira_stability", "Stability"), ("roc_auc", "ROC-AUC")]:
        desc.append(dict(suite="CC18", outcome=name, a="TOP-Gain T=160", b="Powershap",
                         **sa.paired(tabs[met]["TOPG T=160"] - tabs[met][PS])))
    # TOP-Gain - Powershap in Phi on both suites (main-text CI requested by the review)
    for suite, folder in [("CC18", "topg_cc18"), ("AMLB", "topg_amlb")]:
        x = sa.load(folder, SEEDS)
        x = x[x["method"].isin(["TOPG", PS])]
        t = sa.table(x, "nogueira_stability")[["TOPG", PS]].dropna()
        desc.append(dict(suite=suite, outcome="Stability", a="TOP-Gain", b="Powershap", **sa.paired(t["TOPG"] - t[PS])))
    means = [dict(outcome=name, method=LAB[m], mean=tabs[met][m].mean())
             for met, name in [("nogueira_stability", "Stability"), ("roc_auc", "ROC-AUC")] for m in LAB]
    tt = d.groupby(["dataset", "method"])["mean_selection_time_sec"].mean().unstack().median()
    means += [dict(outcome="Time/fold (s, median over datasets)", method=LAB[m], mean=tt[m]) for m in LAB]
    pd.DataFrame(rows).to_csv(OUT / "topg_e3_comparisons.csv", index=False)
    pd.DataFrame(desc).to_csv(OUT / "topg_e3_descriptive.csv", index=False)
    pd.DataFrame(means).to_csv(OUT / "topg_e3_means.csv", index=False)
    pd.set_option("display.width", 220)
    for f in ["comparisons", "descriptive", "means"]:
        print(pd.read_csv(OUT / f"topg_e3_{f}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
