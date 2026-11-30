#!/usr/bin/env python3
"""
topg_analyze_floor_reproducibility.py
=====================================
Exploratory analysis registered in amendment A13 (not confirmatory; the data already existed).

Question (pre-submission review, IEEE Access): the floor E[max(0, e)] ~ 0.40 sigma_f of TOP-Gain differs between
candidates and depends on a stable property of each feature (its number of distinct values). A floor that differs
reproducibly between candidates could by itself make TOP-Gain's candidate ranking reproducible, without any better
identification of signal. Is the higher ranking reliability of TOP-Gain (Section 4.7) explained by the floor?

Data (no new model fits):
  - exp_result/topg_floor_bias/topg_sigma_raw.csv (A11): per dataset, subset size |S| and candidate, the noise level
    sigma_delta (mean over instances of the sd over 20 forest seeds of p_i(S+f) - p_i^S) and the mean TOP-Gain score;
  - exp_result/topg_noise_analysis/topg_noise_scores_raw.csv: candidate scores of every criterion under 20 seed and
    20 data perturbations on the same six datasets, fold and subsets.

Analyses:
  (a) per dataset and |S|: Spearman correlation between the mean TOP-Gain score and the floor estimate
      0.399 * sigma_delta over the real candidates (shadows excluded);
  (b) ranking reliability (mean pairwise Spearman, top-1, top-5 and ICC, computed with the function of the
      ranking-reliability analysis) of the floor-corrected score TOPG - 0.399 * sigma_delta, compared with TOP-Gain and
      the net gain. The correction subtracts a fixed per-candidate constant, so it removes exactly the reproducible
      part of the floor that the review suspects.

Outputs: exp_result/topg_floor_bias/topg_floor_repro_corr.csv, topg_floor_repro_reliability.csv,
         topg_floor_repro_summary.csv
Usage (from the exp_code folder):  python topg_analyze_floor_reproducibility.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_run_noise_analysis as na  # noqa: E402

RES = HERE.parent / "exp_result"
OUT = RES / "topg_floor_bias"
C_FLOOR = 1 / np.sqrt(2 * np.pi)          # E[max(0, e)] = sigma / sqrt(2 pi) for e ~ N(0, sigma^2)


def main():
    sig = pd.read_csv(OUT / "topg_sigma_raw.csv")
    sig = sig[~sig["is_shadow"]]
    raw = pd.read_csv(RES / "topg_noise_analysis" / "topg_noise_scores_raw.csv")
    sizes = sorted(set(raw["size"]) & set(sig["size"]))
    print("sizes in both analyses:", sizes)

    # (a) score vs floor
    rows = []
    for (ds, s), g in sig[sig["size"].isin(sizes)].groupby(["dataset", "size"]):
        rho = spearmanr(g["topg"], C_FLOOR * g["sigma_delta"]).correlation
        rows.append(dict(dataset=ds, size=s, n_candidates=len(g), spearman_score_floor=rho,
                         floor_sd=float((C_FLOOR * g["sigma_delta"]).std(ddof=1)), score_sd=float(g["topg"].std(ddof=1))))
    corr = pd.DataFrame(rows)
    corr.to_csv(OUT / "topg_floor_repro_corr.csv", index=False)

    # (b) reliability of the floor-corrected score
    floor = sig.set_index(["dataset", "size", "candidate"])["sigma_delta"] * C_FLOOR
    sub = raw[raw["size"].isin(sizes)].copy()
    key = pd.MultiIndex.from_frame(sub[["dataset", "size", "candidate"]])
    sub["floor"] = floor.reindex(key).to_numpy()
    missing = sub["floor"].isna().mean()
    if missing > 0:
        raise SystemExit(f"{missing:.1%} of candidate rows have no sigma estimate")
    sub["TOPG_floorcorr"] = sub["TOPG"] - sub["floor"]
    keep = ["dataset", "size", "perturbation", "replicate", "candidate"]
    long = sub[keep + ["TOPG", "net", "TOPG_floorcorr"]]
    rel = reliability(long, ["TOPG", "net", "TOPG_floorcorr"])
    rel.to_csv(OUT / "topg_floor_repro_reliability.csv", index=False)

    # summary: mean over datasets x sizes, and paired tests corrected vs TOPG and corrected vs net (Spearman)
    out = []
    for pert in ["seed", "data"]:
        r = rel[rel["perturbation"] == pert].pivot_table(index=["dataset", "size"], columns="criterion",
                                                        values=["spearman", "top1", "top5", "icc"])
        for m in ["spearman", "top1", "top5", "icc"]:
            t = r[m]
            row = dict(perturbation=pert, measure=m, n_cells=len(t),
                       TOPG=t["TOPG"].mean(), TOPG_floorcorr=t["TOPG_floorcorr"].mean(), net=t["net"].mean())
            for a, b in [("TOPG_floorcorr", "TOPG"), ("TOPG_floorcorr", "net")]:
                d = (t[a] - t[b]).dropna()
                row[f"{a}_minus_{b}"] = d.mean()
                row[f"p_{a}_vs_{b}"] = wilcoxon(d).pvalue if (d != 0).any() else np.nan
                row[f"wins_{a}_vs_{b}"] = f"{int((d > 0).sum())}/{int((d < 0).sum())}"
            out.append(row)
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / "topg_floor_repro_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(corr.groupby("size")[["spearman_score_floor"]].describe().round(3))
    print(summ.round(4).to_string(index=False))


def reliability(long: pd.DataFrame, criteria: list[str]) -> pd.DataFrame:
    """Same measures as topg_run_noise_analysis.reliability, for the given score columns."""
    old = na.CRITERIA
    try:
        na.CRITERIA = criteria                 # na.reliability reads the module-level list at call time
        return na.reliability(long)
    finally:
        na.CRITERIA = old


if __name__ == "__main__":
    main()
