#!/usr/bin/env python3
"""
topg_check_a15.py
=================
Post hoc checks of amendment A15 (written AFTER the results; exploratory, not part of the registered analysis).
1. Independent recomputation of the primary outcome with pandas rank correlations.
2. Is the gain of the floor-corrected scores an artefact? F1 and F2 subtract one constant per candidate that is shared
   by all replicates. A shared constant can raise the agreement between replicates by itself. Control: the same
   constant is subtracted from the net gain, and the constants are shuffled over the candidates.
Output: exp_result/topg_a15_ranking/topg_a15_posthoc_checks.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from topg_analyze_ranking_repro import OUT, paired


def rho(P):
    C = P.corr(method="spearman").to_numpy()
    return np.nanmean(C[np.triu_indices(len(C), 1)])


def one(name):
    raw = pd.read_csv(OUT / f"topg_a15_scores_{name}.csv.gz", dtype={"candidate": str})
    raw = raw[raw.perturbation == "data"]
    fl = pd.read_csv(OUT / f"topg_a15_floor_{name}.csv", dtype={"candidate": str}).set_index(["path", "size", "candidate"])
    rng, out = np.random.default_rng(0), []
    for (p, s), g in raw.groupby(["path", "size"]):
        T, N = (g.pivot(index="candidate", columns="replicate", values=c) for c in ["TOPG", "net"])
        f = fl.loc[(p, s)].loc[T.index]
        r = dict(dataset=name, path=p, size=s, TOPG=rho(T), net=rho(N))
        for k in ["floor_F1", "floor_F2"]:
            q = k[-2:]
            r[q] = rho(T.sub(f[k], axis=0)); r[f"net-{q}"] = rho(N.sub(f[k], axis=0))
            r[f"{q} shuffled"] = rho(T.sub(rng.permutation(f[k].to_numpy()), axis=0))
            r[f"sd ratio {q}"] = f[k].std() / T.mean(axis=1).std()
            r[f"corr(-{q}, net)"] = (-f[k]).corr(N.mean(axis=1), method="spearman")
        out.append(r)
    return out


if __name__ == "__main__":
    names = [f.name[len("topg_a15_scores_"):-len(".csv.gz")] for f in sorted(OUT.glob("topg_a15_scores_*.csv.gz"))]
    d = pd.DataFrame(sum(Parallel(n_jobs=8)(delayed(one)(n) for n in names), []))
    d.to_csv(OUT / "topg_a15_posthoc_checks.csv", index=False)
    m = d.drop(columns=["path", "size"]).groupby("dataset").mean()
    print(len(m), "datasets"); print(m.mean().round(4).to_string())
    for a, b in [("TOPG", "net"), ("F2", "net"), ("F2", "net-F2"), ("F1", "net-F1"), ("net-F2", "net")]:
        print(a, "minus", b, {k: round(v, 4) for k, v in paired(m[a] - m[b]).items()})
