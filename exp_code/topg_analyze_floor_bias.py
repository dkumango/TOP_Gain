#!/usr/bin/env python3
"""
topg_analyze_floor_bias.py
==========================
Analysis of stage 1b (plan: topg_revision_plan_csda_reject.md).

Experiment 2 (topg_shadow_test.py): shadows selected per method; dataset-level comparison of TOP-Gain with each
other criterion (mean over folds of the number of shadows among the first K; Wilcoxon over datasets); cardinality
of the shadows that were picked.
Experiment 1 (topg_noise_sigma.py): spread of the candidate noise sd sigma_cand within a step; its relation to the
feature cardinality; whether TOP-Gain scores grow with sigma_cand at a given net gain (floor bias), for real
candidates and for shadows; where the best shadow ranks under TOP-Gain and under the net gain.

Outputs: exp_result/topg_floor_bias/topg_floor_{shadow_summary,shadow_paired,sigma_spread,sigma_regression,
         shadow_rank}.csv
Usage (from the exp_code folder):  python topg_analyze_floor_bias.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "exp_result" / "topg_floor_bias"


def shadow_test():
    f = RES / "topg_shadow_selections.csv"
    if not f.exists():
        print("no shadow results yet"); return
    d = pd.read_csv(f)
    print(f"\n#### Experiment 2: shadow features ({d['dataset'].nunique()} datasets, {len(d)} runs)")
    cols = [c for c in ["shadow_in_top5", "shadow_in_top10", "n_shadow"] if c in d]
    summ = d.groupby("method").agg(runs=("fold", "size"), runs_with_shadow=("n_shadow", lambda x: int((x > 0).sum())),
                                   **{c: (c, "mean") for c in cols},
                                   first_shadow_median=("first_shadow", "median"))
    summ.to_csv(RES / "topg_floor_shadow_summary.csv")
    print(summ.round(3).to_string())
    per = d.groupby(["dataset", "method"])[cols].mean()
    rows = []
    for m in d["method"].unique():
        if m == "TOPG":
            continue
        for c in cols:
            a = per.xs("TOPG", level="method")[c]
            b = per.xs(m, level="method")[c].reindex(a.index)
            diff = (a - b).dropna()
            p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            rows.append(dict(other=m, measure=c, mean_TOPG=a.mean(), mean_other=b.mean(), mean_diff=diff.mean(),
                             datasets_TOPG_more=int((diff > 0).sum()), datasets_TOPG_fewer=int((diff < 0).sum()),
                             ties=int((diff == 0).sum()), p_wilcoxon=p))
    pr = pd.DataFrame(rows)
    pr.to_csv(RES / "topg_floor_shadow_paired.csv", index=False)
    print("\nTOP-Gain minus other (shadows per fold; dataset level)")
    print(pr.round(4).to_string(index=False))
    card = []
    for m, g in d.groupby("method"):
        nu = [x for s in g["shadow_n_unique"] for x in json.loads(s)]
        card.append(dict(method=m, shadows=len(nu), median_n_unique=np.median(nu) if nu else np.nan,
                         share_n_unique_gt_20=np.mean([x > 20 for x in nu]) if nu else np.nan))
    print("\ncardinality of the selected shadows")
    print(pd.DataFrame(card).round(3).to_string(index=False))
    worst = (per.xs("TOPG", level="method")[cols[-1]] - per.xs("Net probability gain", level="method")[cols[-1]])
    print("\ndatasets with the largest TOPG - net difference in shadows per fold:")
    print(worst.sort_values(ascending=False).head(8).round(2).to_string())


def sigma_study():
    f = RES / "topg_sigma_raw.csv"
    if not f.exists():
        print("no sigma results yet"); return
    d = pd.read_csv(f)
    print(f"\n#### Experiment 1: candidate noise ({d['dataset'].nunique()} datasets)")
    spread, reg, rk = [], [], []
    for (ds, s), g in d.groupby(["dataset", "size"]):
        real = g[~g["is_shadow"]]
        sc = real["sigma_cand"]
        spread.append(dict(dataset=ds, size=s, n_cand=len(real), sigma_base=g["sigma_base"].iloc[0],
                           sigma_median=sc.median(), ratio_p90_p10=sc.quantile(0.9) / sc.quantile(0.1),
                           ratio_max_median=sc.max() / sc.median(), cv=sc.std() / sc.mean(),
                           rho_sigma_nunique=spearmanr(sc, real["n_unique"]).correlation,
                           shadow_sigma_over_median=g.loc[g["is_shadow"], "sigma_cand"].median() / sc.median()))
        # TOP-Gain score explained by net gain and sigma (standardised OLS over all candidates of the step)
        Z = g[["net", "sigma_cand"]].apply(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else x * 0)
        yv = (g["topg"] - g["topg"].mean()) / g["topg"].std()
        A = np.column_stack([np.ones(len(g)), Z.values])
        coef, *_ = np.linalg.lstsq(A, yv.values, rcond=None)
        sh = g[g["is_shadow"]]
        reg.append(dict(dataset=ds, size=s, beta_net=coef[1], beta_sigma=coef[2],
                        rho_topg_sigma_shadows=spearmanr(sh["topg"], sh["sigma_cand"]).correlation if len(sh) > 2 else np.nan))
        # rank (1 = best) of the best shadow among all candidates, under each criterion's mean score
        for crit in ["topg", "net"]:
            r = g[crit].rank(ascending=False)
            rk.append(dict(dataset=ds, size=s, criterion=crit, best_shadow_rank=r[g["is_shadow"]].min(),
                           n_cand=len(g), best_shadow_pct=r[g["is_shadow"]].min() / len(g)))
        # does the TOP-Gain winner have a larger sigma than the net-gain winner?
        reg[-1].update(sigma_winner_topg=g.loc[g["topg"].idxmax(), "sigma_cand"],
                       sigma_winner_net=g.loc[g["net"].idxmax(), "sigma_cand"],
                       same_winner=g["topg"].idxmax() == g["net"].idxmax())
    sp, rg, rkd = pd.DataFrame(spread), pd.DataFrame(reg), pd.DataFrame(rk)
    sp.to_csv(RES / "topg_floor_sigma_spread.csv", index=False)
    rg.to_csv(RES / "topg_floor_sigma_regression.csv", index=False)
    rkd.to_csv(RES / "topg_floor_shadow_rank.csv", index=False)
    print("\nspread of sigma_cand within a step (real candidates)")
    print(sp.round(3).to_string(index=False))
    print("\nTOP-Gain score ~ net + sigma (standardised); winners' sigma")
    print(rg.round(3).to_string(index=False))
    print("\nbest shadow rank (fraction of candidates), mean over steps:")
    print(rkd.groupby("criterion")[["best_shadow_rank", "best_shadow_pct"]].mean().round(3).to_string())


def main():
    pd.set_option("display.width", 250)
    shadow_test()
    sigma_study()


if __name__ == "__main__":
    main()
