#!/usr/bin/env python3
"""
topg_run_stopping_rule.py
=========================
Amendment A15, part 3 (exploratory): sign-based stopping for TOP-Gain. Repeat 1, five folds, 26 CC18 datasets.
After each TOP-Gain step a new forest pair gives the signs of the per-instance changes of the chosen feature; ties are
dropped; one-sided binomial test, alpha = 0.05. The search stops before the first non-significant feature.
Output: exp_result/topg_a15_stopping/topg_a15_stopping.csv (one row per dataset, fold and panel; resumable)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topg_common as tc  # noqa: E402
import topg_run_cc18 as rc  # noqa: E402
from topg_run_noise_analysis import p_true_of  # noqa: E402

OUT = HERE.parent / "exp_result" / "topg_a15_stopping"


def stop_size(X, y, order, alpha=0.05):
    ps = []
    for k in range(1, len(order) + 1):
        d = (p_true_of(X, y, order[:k], 3000 + k) - p_true_of(X, y, order[:k - 1], 4000 + k))
        up, dn = int((d > 0).sum()), int((d < 0).sum())
        ps.append(binomtest(up, up + dn, 0.5, alternative="greater").pvalue if up + dn else 1.0)
    bad = [i for i, p in enumerate(ps) if p >= alpha]
    return max(1, bad[0] if bad else len(order)), ps


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f_out = OUT / "topg_a15_stopping.csv"
    done = set(pd.read_csv(f_out)["dataset"]) if f_out.exists() else set()
    scr = pd.read_csv(rc.SCREEN)
    for _, r in scr[scr["eligible"]].sort_values("P_used").iterrows():
        if r["name"] in done:
            continue
        X, y = tc.load_bio_dataset(r["name"], int(r["did"]), impute_numeric=False)
        kmax = max(rc.k_targets(X.shape[1]).values())
        rows = []
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=1).split(X, y), 1):
            X_tr, X_te = rc.impute_fold(X.iloc[tr], X.iloc[te])
            X_tr = X_tr.reset_index(drop=True)
            y_tr, y_te = np.asarray(y.iloc[tr]), np.asarray(y.iloc[te])
            order = rc.select("TOPG", X_tr, pd.Series(y_tr), kmax, 1)
            k, ps = stop_size(X_tr, y_tr, order)
            for lab, kk in [("stopped", k), ("max_k", kmax)]:
                res = tc.evaluate_predictors(X_tr[order[:kk]].values, y_tr, X_te[order[:kk]].values, y_te, y.nunique())
                rows.append(dict(dataset=r["name"], P=X.shape[1], fold=fold, panel=lab, K=kk,
                                 roc_auc=np.mean([m["roc_auc"] for m in res.values()]),
                                 accuracy=np.mean([m["accuracy"] for m in res.values()]),
                                 p_values=";".join(f"{p:.3g}" for p in ps), selected=";".join(order)))
        pd.DataFrame(rows).to_csv(f_out, mode="a", header=not f_out.exists(), index=False)
        print(f"[{r['name']}] stopping done", flush=True)


if __name__ == "__main__":
    main()
