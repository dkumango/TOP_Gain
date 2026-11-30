#!/usr/bin/env python3
"""
topg_prepare_pandas_fix_rerun.py
================================
Prepares the re-runs after the pandas-version fix of topg_common.load_bio_dataset (2026-11-26).

From 2026-11-05 11:48 the Python 3.14 environment had pandas 2.3.3 instead of 3.0.1. Under pandas 2.x a missing
category became the string "nan" and thus an extra dummy column on five datasets (sick, cylinder-bands, porto-seguro,
kick, KDDCup09_appetency). Runs made from then on used these extra columns. This script copies every affected
result file unchanged to exp_result/topg_superseded_pandas2/ and removes from the live files only the rows
that must be re-run with the fixed loader:
  - A9 baselines (STG, Sequential Attention, Powershap) in topg_cc18/ and topg_amlb/ on the five datasets;
  - E1 (topg_e1_netgain_T/) and E3 (topg_e3_agg/) files of sick and cylinder-bands (removed whole);
  - the A9 timings of sick and cylinder-bands in topg_runtime/, and the E3 timings in topg_e3_runtime/.
MARLFS (A10), the shadow, noise and correlation-aware analyses ran both compared methods on the same data within one
run and are not re-run (their P is reported as in that run).
Usage (from the exp_code folder):  python topg_prepare_pandas_fix_rerun.py
"""
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "exp_result"
BAK = RES / "topg_superseded_pandas2"
CC, AM = ["sick", "cylinder-bands"], ["porto-seguro", "kick", "KDDCup09_appetency"]
A9 = ["STG", "Sequential Attention", "Powershap"]


def backup(f: Path):
    dst = BAK / f.relative_to(RES)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():                      # never overwrite an earlier backup
        shutil.copy2(f, dst)


def drop_rows(f: Path, mask_fn):
    d = pd.read_csv(f)
    m = mask_fn(d)
    if m.any():
        backup(f)
        d[~m].to_csv(f, index=False)
    print(f"{f.relative_to(RES)}: removed {int(m.sum())} rows")


def main():
    for folder, names in [("topg_cc18", CC), ("topg_amlb", AM)]:
        for n in names:
            for s in (1, 2, 3):
                drop_rows(RES / folder / f"topg_cc18_s{s}_{n}.csv", lambda d: d["method"].isin(A9))
    for folder in ["topg_e1_netgain_T", "topg_e3_agg"]:
        for n in CC:
            for s in (1, 2, 3):
                f = RES / folder / f"topg_cc18_s{s}_{n}.csv"
                if f.exists():
                    backup(f); f.unlink(); print(f"{f.relative_to(RES)}: moved to backup")
    for c in (1, 10):
        drop_rows(RES / "topg_runtime" / f"topg_runtime_c{c}.csv",
                  lambda d: d["dataset"].isin(CC) & d["method"].isin(A9))
        f = RES / "topg_e3_runtime" / f"topg_runtime_c{c}.csv"
        if f.exists():
            backup(f); f.unlink(); print(f"{f.relative_to(RES)}: moved to backup (E3 timing is redone in full)")


if __name__ == "__main__":
    main()
