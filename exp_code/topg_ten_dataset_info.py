#!/usr/bin/env python3
"""Table S1c: size of the ten datasets of the biomedical benchmark, as loaded by its runner.
Output: exp_result/topg_tables/topg_ten_dataset_info.csv"""
from pathlib import Path
import openml, pandas as pd
HERE = Path(__file__).resolve().parent
from topg_run_wrapper_baselines import DATASETS, load_dataset
rows = []
for name, did in DATASETS:
    X, y = load_dataset(name, did)
    n0 = len(X) if did is None else len(openml.datasets.get_dataset(did, download_data=True).get_data()[0])
    c = y.value_counts()
    rows.append(dict(dataset=name, openml_id=did, N=n0, N_used=len(X), P=X.shape[1], C=len(c), imbalance=c.max() / c.min()))
d = pd.DataFrame(rows).sort_values("P"); d["openml_id"] = d["openml_id"].astype("Int64")
d.to_csv(HERE.parent / "exp_result" / "topg_tables" / "topg_ten_dataset_info.csv", index=False); print(d.to_string(index=False))
