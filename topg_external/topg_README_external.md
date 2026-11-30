# External code (not redistributed)

`caps_code/` is the `code/` folder of the CAPS repository (Liu et al., KDD 2025),
https://github.com/RayLiu1103/CAPS, downloaded 2026-11-05 (commit given below). It contains the MARLFS
implementation (`baseline/model/MARLFS.py`) used as baseline B1 (protocol amendment A10).

The repository has no license file, so this folder is NOT part of the public release; `topg_marlfs.py` only
imports it. To reproduce, clone the CAPS repository and apply the two mechanical patches below.

Patches (applied with sed, nothing else changed):
1. every `.cuda(...)` call removed (CPU execution; the code otherwise requires a GPU);
2. `n_jobs=128` replaced by `n_jobs=-1`.
CAPS commit: 2435e3c932072bdb44ff420fd38fd45dcc14a5fc Tue Jan 13 11:51:32 2026 -0600
