# TOP-Gain: Truncated Out-of-Bag Probability Gain

**A truncated out-of-bag criterion for Random-Forest wrapper feature selection.**

This repository contains the reference implementation of TOP-Gain and the complete code, raw results and study protocol of the paper:

> Sejong Oh. *Truncated Out-of-Bag Probability Gain for Random-Forest Wrapper Feature Selection.* Manuscript under review, 2026.

---

## The idea

Forward wrapper selection with a Random Forest can use the **out-of-bag (OOB)** predictions of the forest as a free validation signal. Every instance $i$ is left out of about 37% of the bootstrap samples. Averaging the leaf class frequencies of those trees gives an honest estimate $p_i^S$ of the probability of the instance's **true class** under the feature subset $S$.

At every forward step, each candidate feature $f$ changes these probabilities by $\Delta p_i = p_i^{S\cup\{f\}} - p_i^S$. The usual criteria aggregate the per-instance changes, increases and decreases alike:

- the net gain $\frac{1}{N}\sum_i \Delta p_i$;
- the Brier score and log-loss;
- OOB accuracy.

With a modest forest, most of these per-instance changes are **estimation noise of either sign**, so the noise can decide which of several candidates with similar gains is added.

**TOP-Gain counts only improvements:**

$$
\mathrm{TOP\text{-}Gain}(f \mid S) \;=\; \frac{1}{N}\sum_{i=1}^{N} \max\!\left(0,\; p_i^{S\cup\{f\}} - p_i^{S}\right)
$$

![OOB true-class probability and the truncated gain](exp_result/figures/topg_fig1_oob_schematic.png)

**Why this helps.** Model the change of an instance that a candidate does not affect as pure noise, $\varepsilon \sim N(0,\sigma^2)$.

- When two candidates are compared on an instance that neither affects, truncation removes 61–66% of the noise variance of the comparison (simple normal noise model; the range covers a reference noise that is common to all candidates, as in the algorithm).
- Instances that a candidate truly improves ($\delta_i \gg \sigma$) are hardly affected, so the signal is kept.
- The price is a positive noise floor of about $\sigma/\sqrt{2\pi}$. It cancels in the ranking only when the candidates have similar noise levels. Shadow features and repeated forests show that this holds approximately in most later steps of the search; at the first steps, in some later steps, and for uninformative features with many distinct values, it can fail (Supplementary Material of the paper, Section S10).

**Main results of the paper.**

- **Benchmark with a pre-specified protocol (26 OpenML-CC18 datasets, 18 methods).**
  - TOP-Gain has the best mean rank in ROC-AUC, accuracy and Macro-F1, among 17 baselines that include the recent selectors STG, Sequential Attention and Powershap.
  - It is significantly better than 11 of the 17 baselines (Holm-adjusted Wilcoxon).
  - Its ROC-AUC does not differ significantly from that of Powershap and VSURF (differences +0.002 and +0.003), which need 2.8 and 21 times more single-core computation; ten methods lie within the Nemenyi critical difference.
- **Controlled comparison inside an identical wrapper.** TOP-Gain selects more stable feature sets than the net gain, Brier, log-loss, OOB accuracy, OOB balanced accuracy and a net sign count. Its mean ROC-AUC is higher than that of the net gain (+0.004), but lower on 5 of the 26 datasets.
- **Ranking reproducibility (24 CC18 datasets, three search paths; amendment A15).** TOP-Gain ranks the candidate features more reproducibly than the six other criteria (mean Spearman correlation under data perturbation 0.597, against 0.506 for the net gain).
- **Weakest result.** The absolute stability of TOP-Gain has the lowest mean rank among the 18 methods on CC18; the importance-ranking methods and Powershap are more stable.
- **Confirmatory study (24 further AutoML-Benchmark datasets, 16 methods).**
  - TOP-Gain again has the best rank and is significantly better than 14 of the 15 baselines; it does not differ significantly from Powershap.
  - As specified in advance, the stability gain grows as relevant features become sparser.
- **Size-capped comparison with MARLFS** (multi-agent reinforcement learning). No significant difference in predictive performance was found, but the confidence intervals are wide and do not show equal performance. TOP-Gain used at most 20 features, whereas MARLFS uses medians of 28 (CC18) and 197 (AMLB) features. TOP-Gain needs 1–2% of the selection time of MARLFS.

---

## Installation

The code was developed and run with Python 3.14 on Windows 11. Any recent Python 3.10+ should work.

```bash
pip install -r requirements.txt
```

**Second Python environment (optional; Powershap and Sequential Attention).** Powershap needs Python ≤ 3.13, and the official Sequential Attention code needs Keras 2. Both therefore run in a separate Python 3.12 environment, which the benchmark calls through `exp_code/topg_powershap_bridge.py` and `exp_code/topg_seqatt_bridge.py`, in the same way as the R bridge below. The default location is `topg_venv_py312/` in the repository root. Set `TOPG_PY312` to the Python executable of the environment if it is elsewhere; on Linux and macOS this is always needed, because the default path uses the Windows layout `Scripts/python.exe`.

```bash
python3.12 -m venv topg_venv_py312
topg_venv_py312/bin/pip install -r topg_requirements_py312.txt
export TOPG_PY312="$PWD/topg_venv_py312/bin/python"
```

The Sequential Attention code of Google Research is included in `exp_code/topg_vendor_seqatt/` under its Apache 2.0 license (see the README and LICENSE there).

**MARLFS (optional; amendment A10).** MARLFS is run with the implementation in the CAPS repository (https://github.com/RayLiu1103/CAPS). That repository has no license, so its code is **not** included here. To reproduce the MARLFS comparison, copy the `code/` folder of CAPS (commit `2435e3c`) to `topg_external/caps_code/` and apply the two mechanical patches described in `topg_external/topg_README_external.md`.

**R baselines (optional).** varSelRF and VSURF are called through `Rscript`. They need R 4.x with the packages `randomForest`, `varSelRF` and `VSURF`. Set the path of `Rscript` and the R library folder with environment variables when they differ from the defaults in `exp_code/topg_baselines.py`:

```bash
export TOPG_RSCRIPT="/usr/bin/Rscript"           # default: C:\Program Files\R\R-4.6.1\bin\Rscript.exe
export TOPG_R_LIBS_USER="$HOME/R/topg-lib"       # default: ~/R/topg-lib
```

The correlation-aware stability analysis (`topg_stability_redundancy.py`) also needs the R packages `stabm` (1.2.2) and `jsonlite`.

---

## Quick start

`exp_code/topg_top_gain.py` wraps the exact configuration used in the paper in a scikit-learn-style selector. It returns the same selections as the benchmark code; this was verified with and without the candidate pool.

```python
import sys; sys.path.insert(0, "exp_code")
from sklearn.datasets import make_classification
from topg_top_gain import TOPGainSelector

X, y = make_classification(n_samples=600, n_features=40, n_informative=6, n_redundant=4, random_state=0)

sel = TOPGainSelector(n_features=10, random_state=1).fit(X, y)
print(sel.selected_features_)    # ordered: the first k entries are the best panel of size k
X_small = sel.transform(X)       # the 10 selected columns
```

| Parameter | Default | Meaning |
|---|---|---|
| `n_features` | 10 | Number of features to select. The output is an ordered list, so one run gives nested panels for every smaller size. |
| `n_trees` | 40 | Trees of each surrogate forest. No significant change of ROC-AUC was found between 20 and 160; stability and cost increase with it (paper, Section IV-H). |
| `max_depth` | 5 | Depth of the surrogate trees. |
| `pool_factor` | 1.0 | Scales the candidate pool used when the data have more than 150 features. |
| `random_state` | 0 | Seed of the surrogate forests. |
| `n_jobs` | -1 | Parallel workers. The selection does not depend on this setting. |

A pandas `DataFrame` keeps its column names in `selected_features_`. `get_support()` returns a boolean mask over the columns.

---

## Repository layout

```
.
├── README.md
├── LICENSE                              # MIT (code); exp_result/LICENSE: CC BY 4.0 (data, docs)
├── requirements.txt
├── topg_requirements_py312.txt          # second environment for the Powershap / Sequential Attention bridges
├── topg_dataset_selection_protocol.md   # study protocol: dataset rules, moderators, hypotheses, amendments A1-A15
├── topg_protocol_hashes.txt             # SHA-256 of every version of the protocol
├── topg_external/                       # place for the CAPS code (MARLFS); not redistributed
├── exp_code/                            # every script that produced a result of the paper
│   └── topg_vendor_seqatt/              # Sequential Attention, Google Research (Apache 2.0)
└── exp_result/                          # raw results and analysis outputs used in the paper, and the figures
```

All scripts are run from the `exp_code/` folder. They read from and write to `../exp_result/`. Datasets are downloaded from OpenML on first use; an internet connection is needed for that.

---

## Source code (`exp_code/`)

### Core modules (imported by the scripts)

| File | Content |
|---|---|
| `topg_top_gain.py` | `TOPGainSelector`, the scikit-learn-style interface shown above. |
| `topg_selector.py` | RF-OOB forward selector `SRAFSAblation`. TOP-Gain is its configuration `M6`; other flags implement the ablations. |
| `topg_run_wrapper_baselines.py` | The six wrapper criteria (TOP-Gain `M6`, net gain `M9`, log-loss `M10`, Brier `M11`, accuracy `M7`, balanced accuracy `M8`), the extension variants (`M4`, `M12`) and the original ten-dataset benchmark runner. |
| `topg_new_baselines.py` | The three recent baselines of amendment A9: STG (in-process, PyTorch), Sequential Attention and Powershap (through the Python 3.12 bridges `topg_seqatt_bridge.py` and `topg_powershap_bridge.py`). |
| `topg_marlfs.py` | Adapter that runs MARLFS from the CAPS code on a training fold (amendment A10). |
| `topg_baselines.py` | The 14 baseline selectors (ANOVA, mRMR, JMI, ReliefF, Elastic Net, HSIC-Lasso, Stability Selection, Boruta, SVM-RFE, RF impurity, RF permutation, RF-RFE, varSelRF, VSURF) and the R bridge. |
| `topg_r_selectors.R` | Runs varSelRF and VSURF with package defaults and converts their output into a ranking. |
| `topg_common.py` | OpenML loading and preprocessing, the four downstream classifiers, Nogueira stability. |
| `topg_stats.py` | Dataset-level statistics: Friedman, Nemenyi CD, Holm-adjusted Wilcoxon, bootstrap CIs, CD diagrams. |
| `topg_synthetic.py`, `topg_ova_lung_data.py` | Synthetic data generators (XOR epistasis, class imbalance) and the OVA_Lung imbalance tiers. |

### Experiments and analyses

| Script | What it does | Output (in `exp_result/`) | Paper |
|---|---|---|---|
| `topg_dataset_screening.py` | Applies the eligibility rules R1–R3 and computes the moderators. Use `--suite 99` for CC18; use `--suite 271 --exclude-suite 99 --max-n 1000000 --out topg_screening_amlb.csv` for AMLB. | `topg_dataset_screening/topg_screening_cc18.csv`, `topg_screening_amlb.csv` | Table 1, Table S1 |
| `topg_run_cc18.py` | Main benchmark: 3 × stratified 5-fold CV, $K \in \{5,10,15,20\}$, 4 classifiers. The AMLB study uses the same script with `--screen …amlb.csv --outdir …/topg_amlb`. The A9 baselines were added to the same files with `--methods STG "Sequential Attention" Powershap`. | `topg_cc18/topg_cc18_s<seed>_<dataset>.csv`, `topg_amlb/topg_cc18_s<seed>_<dataset>.csv`, `*/topg_cc18_errors.csv` | Sections 4.1–4.3 |
| `topg_analyze_cc18.py` | Pre-specified CC18 analysis: comparison with the baselines and criteria, hypotheses H1–H3, exploratory moderators. | `topg_cc18_analysis/topg_cc18_final_*.csv` | Tables 3, 4, 6; Fig. 3 |
| `topg_analyze_amlb.py` | Confirmatory analysis: H4a/H4b and the replication of the overall comparison. | `topg_amlb_analysis/topg_amlb_*.csv` | Table 6; Fig. 4 |
| `topg_analyze_a9.py` | Comparison with all 17 (CC18) and 15 (AMLB) baselines after amendment A9 (`--suite cc18` / `--suite amlb`). | `topg_a9_analysis/topg_a9_<suite>_{baselines,friedman,descriptive}.csv` | Tables 3, 5; Fig. 3; Tables S7a, S7b |
| `topg_analyze_a9_ranks.py` | Per-classifier ranks and the ranks of the sensitivity variants among all methods after A9, and the sensitivity selection times. | `topg_a9_analysis/topg_a9_{cc18,amlb}_per_classifier.csv`, `topg_a9_cc18_sensitivity_ranks.csv`, `topg_a9_sensitivity_times.csv` | Tables S5, S12 |
| `topg_run_marlfs.py` | Size-matched comparison with MARLFS (repeat 1, five folds). CC18 by default; AMLB with `--screen ../exp_result/topg_dataset_screening/topg_screening_amlb.csv --suite amlb`. | `topg_marlfs/topg_marlfs_<suite>_<dataset>.csv` | Section 4.4; Tables S8a, S8b |
| `topg_analyze_marlfs.py` | Analysis of the MARLFS comparison (`--suite cc18` / `--suite amlb`). | `topg_marlfs_analysis/topg_marlfs_<suite>_{per_dataset,summary}.csv` | Section 4.4; Tables S8a–S8c |
| `topg_stability_redundancy.py` | Correlation-aware stability (Sechidis and Yu measures, R package stabm) of TOP-Gain, the net gain, Powershap and RF impurity. | `topg_stability_redundancy/topg_stabred_lists.csv`, `topg_stabred_measures.csv` | Section 4.6; Table S9 |
| `topg_runtime_benchmark.py` | Selection time of all 18 methods under one core and under ten cores (`--cores 1` / `--cores 10`). The A9 baselines were timed separately with `--methods STG "Sequential Attention" Powershap`; the core count reaches them through the environment variable `TOPG_N_JOBS`. | `topg_runtime/topg_runtime_c1.csv`, `topg_runtime_c10.csv` | Table 7; Section S11 |
| `topg_run_noise_analysis.py` | Ranking reliability of the six criteria under seed and data perturbations. | `topg_noise_analysis/topg_noise_scores_raw.csv`, `topg_noise_reliability.csv`, `topg_noise_summary.csv` | Section 4.7; Table S10g |
| `topg_run_sensitivity.py` | Sensitivity to the surrogate configuration (`--part A`: T and depth on CC18; `--part B`: pool size on AMLB; `--part C`: net gain with T = 80 and 160 on CC18, amendment A12; `--part D`: TOP-Gain-Agg on CC18, amendment A13; `--part E`: net sign count on CC18, amendment A15). | `topg_sensitivity/topg_cc18_s<seed>_<dataset>.csv`, `topg_e1_netgain_T/topg_cc18_s<seed>_<dataset>.csv` | Tables 9, 10, S12, S13a |
| `topg_analyze_sensitivity.py` | Analysis of the sensitivity study. | `topg_sensitivity_analysis/topg_sens_*.csv` | Section 4.8; Table S12 |
| `topg_make_revision_tables.py` | Descriptive means, per-classifier ranks and dataset lists. | `topg_tables/topg_rev_{cc18,amlb}_{descriptive,per_classifier,datasets}.csv` | Tables 3, 5; Tables S1, S5 |
| `topg_make_revision_figures.py` | Toy simulation, runtime table, accuracy–stability–cost and H4b figures. | `topg_tables/topg_rev_toy_simulation.csv`, `topg_rev_runtime.csv`, figures | Figs. 4, 5; Table 7 |
| `topg_make_v1_figures.py` | Final figures: OOB schematic, CD diagram, renumbering, TIFF copies. Run it after the previous script. | `figures/topg_fig1_…png` – `topg_fig5_…png` | Figs. 1, 2, 4 |
| `topg_make_r2_figures.py` | Figs. 3 and 5 with all 18 methods (CD diagram and accuracy–stability–cost plot). Run it after `topg_make_v1_figures.py` and `topg_analyze_a9.py`. | `figures/topg_fig3_cd_cc18_rocauc_r2.png`, `topg_fig5_pareto_r2.png` | Figs. 3, 5 |
| `topg_floor_bias_sim.py` | Simulations of the noise floor: unequal noise levels, common reference noise, partial truncation, and the data of Fig. 2. | `topg_floor_bias/topg_floorsim_{toy,unequal,beta,diffvar,fig2}.csv` | Section 2.3; Fig. 2; Table S10 |
| `topg_noise_sigma.py` | Noise level of every candidate with 20 forest seeds on the six datasets of the ranking-reliability analysis. | `topg_floor_bias/topg_sigma_raw.csv` | Section 4.7; Table S10 |
| `topg_shadow_test.py` | Shadow features (permuted copies) on the 26 CC18 datasets: which shadows each wrapper criterion selects. | `topg_floor_bias/topg_shadow_selections.csv` | Section 4.7; Table S10 |
| `topg_analyze_floor_bias.py` | Analysis of the floor-bias checks (amendment A11, exploratory). | `topg_floor_bias/topg_floor_*.csv` | Section 4.7; Table S10 |
| `topg_analyze_e1.py` | Analysis of amendment A12: TOP-Gain versus the net gain at equal T, and the net gain with T = 160 versus TOP-Gain with T = 40 (Wilcoxon, Holm). | `topg_e1_analysis/topg_e1_{comparisons,means}.csv` | Section 4.8; Table 9 |
| `topg_analyze_e3.py` | Analysis of amendment A13: TOP-Gain-Agg (subsample aggregation) versus Powershap and TOP-Gain (Wilcoxon, Holm), with descriptive comparisons. | `topg_e3_analysis/topg_e3_{comparisons,descriptive,means}.csv` | Section 4.9; Table 10 |
| `topg_analyze_floor_reproducibility.py` | Floor-corrected ranking reliability (exploratory, A13). | `topg_floor_bias/topg_floor_repro_*.csv` | Section 4.7; Table S10e |
| `topg_prepare_pandas_fix_rerun.py` | Amendment A14: archives the results computed with pandas 2.3.3 and removes the rows to re-run. | `topg_superseded_pandas2/` | Table S6 |
| `topg_run_ranking_repro.py` | Amendment A15: candidate scores of all criteria on 24 CC18 datasets and three search paths, and floor estimates from independent forest seeds (about 75 min). | `topg_a15_ranking/topg_a15_{scores,floor,paths}_<dataset>.*` | Section 4.7; Table 8 |
| `topg_analyze_ranking_repro.py` | Ranking reproducibility with the dataset as the unit (Wilcoxon, Holm). | `topg_a15_ranking/topg_a15_{reliability,ranking_tests,floor_tests,noise_components,first_six}.csv` | Table 8; Tables S10f–S10h |
| `topg_check_a15.py` | Check of the floor correction, made after the results were seen (exploratory). | `topg_a15_ranking/topg_a15_posthoc_checks.csv` | Table S10h |
| `topg_run_stopping_rule.py` | Sign-based stopping rule for TOP-Gain (exploratory). | `topg_a15_stopping/topg_a15_stopping.csv` | Table S13b |
| `topg_analyze_a15.py` | Analysis of the sign count, the stopping rule and the controlled timing of T = 40, 80 and 160. | `topg_a15_analysis/*.csv` | Table 9; Tables S13a, S13b |
| `topg_sim_sample_size.py` | Simulation of the sample size (exploratory). | `topg_floor_bias/topg_sim_sample_size.csv` | Table S10i |
| `topg_sim_diffuse_signal.py` | Simulation of weak gains spread over all instances (exploratory). | `topg_floor_bias/topg_sim_diffuse_signal.csv` | Table S10j |
| `topg_ten_dataset_info.py` | Sizes and OpenML IDs of the ten datasets of Section S2. | `topg_tables/topg_ten_dataset_info.csv` | Table S1c |
| `topg_make_v13_figures.py` | Fig. 2 with a reference noise common to the candidates. Run it after `topg_make_revision_figures.py`. | `figures/topg_fig2_toy_simulation_v13.png` | Fig. 2 |
| `topg_make_r2_tables.py` | All tables that changed with amendments A9 and A10, as Markdown. | `topg_tables/topg_r2_tables.md` | Tables 3, 5, 7; Tables S7–S9 |
| `topg_run_repeated_cv.py` | Original ten-dataset benchmark with five repeats (seed 42 plus `--seeds 1 2 3 4`). | `topg_repeated_cv/topg_rep_s<seed>_<dataset>.csv` | Section S2 |
| `topg_stats.py --source repeated` | Statistics of the repeated original benchmark. | `topg_stats/topg_stats_repeated_*.csv` | Tables S2a, S2b |
| `topg_run_wrapper_baselines.py --variants M6 M4 M12 …` | Original benchmark, single seed 42: TOP-Gain, extensions, common-seed check. | `topg_benchmark/topg_<dataset>_summary.csv` | Section S4 |
| `topg_make_paper_tables.py` | Tables of the robustness and extension checks. | `topg_tables/topg_table_robustness_seed.csv`, `topg_table_extensions.csv` | Tables S4a, S4b |
| `topg_run_core_validation.py` | Synthetic imbalance and epistasis studies, and the OVA_Lung imbalance sweep. | `topg_core_validation/topg_imbalance_summary.csv`, `topg_epistasis_summary.csv`, `topg_ova_lung_raw.csv`, `topg_ova_lung_summary.csv` | Tables S3a–S3d, S4c |

### Reproducing the paper

The approximate run times below were measured on a 10-core desktop.

```bash
cd exp_code
python topg_dataset_screening.py                                    # CC18 screening (minutes)
python topg_dataset_screening.py --suite 271 --exclude-suite 99 --max-n 1000000 --out topg_screening_amlb.csv
python topg_run_cc18.py --seeds 1 2 3                               # main benchmark (1-2 days; VSURF and varSelRF dominate)
python topg_run_cc18.py --seeds 1 2 3 --screen ../exp_result/topg_dataset_screening/topg_screening_amlb.csv \
       --outdir ../exp_result/topg_amlb --methods TOPG "Net probability gain" ANOVA mRMR JMI ReliefF ElasticNet \
       Boruta SVM-RFE "Stability Selection" HSIC-Lasso "RF impurity" "RF permutation" RF-RFE   # about 3 days
python topg_analyze_cc18.py && python topg_analyze_amlb.py
python topg_runtime_benchmark.py --cores 10 && python topg_runtime_benchmark.py --cores 1    # about 10 h
python topg_run_sensitivity.py --part A && python topg_run_sensitivity.py --part B          # about 8 h
python topg_analyze_sensitivity.py
python topg_run_noise_analysis.py --replicates 20                   # 1-2 h
python topg_make_revision_tables.py && python topg_make_revision_figures.py && python topg_make_v1_figures.py
# amendment A9 (recent baselines), A10 (MARLFS) and the correlation-aware stability analysis
python topg_run_cc18.py --seeds 1 2 3 --methods STG "Sequential Attention" Powershap
python topg_run_cc18.py --seeds 1 2 3 --methods STG "Sequential Attention" Powershap \
       --screen ../exp_result/topg_dataset_screening/topg_screening_amlb.csv --outdir ../exp_result/topg_amlb
python topg_analyze_a9.py --suite cc18 && python topg_analyze_a9.py --suite amlb && python topg_analyze_a9_ranks.py
python topg_runtime_benchmark.py --cores 1 --methods STG "Sequential Attention" Powershap
python topg_runtime_benchmark.py --cores 10 --methods STG "Sequential Attention" Powershap
python topg_run_marlfs.py                                           # needs the CAPS code; several days
python topg_run_marlfs.py --screen ../exp_result/topg_dataset_screening/topg_screening_amlb.csv --suite amlb
python topg_analyze_marlfs.py --suite cc18 && python topg_analyze_marlfs.py --suite amlb
python topg_stability_redundancy.py                                 # needs R with stabm
python topg_make_r2_tables.py && python topg_make_r2_figures.py
# amendment A11 (exploratory floor-bias checks)
python topg_floor_bias_sim.py
python topg_noise_sigma.py
python topg_shadow_test.py
python topg_analyze_floor_bias.py && python topg_make_v13_figures.py
# amendment A12 (net gain with T = 80 and 160)
python topg_run_sensitivity.py --part C                             # about 7 h
python topg_analyze_e1.py
# amendment A13 (subsample aggregation) and its controlled timing
python topg_run_sensitivity.py --part D
python topg_runtime_benchmark.py --cores 10 --methods TOPG TOPG-Agg Powershap --outdir ../exp_result/topg_e3_runtime
python topg_runtime_benchmark.py --cores 1 --methods TOPG TOPG-Agg Powershap --outdir ../exp_result/topg_e3_runtime
python topg_analyze_e3.py && python topg_analyze_floor_reproducibility.py
# amendment A15 (ranking reproducibility, sign count, stopping rule, timing of the number of trees)
python topg_run_ranking_repro.py
python topg_analyze_ranking_repro.py && python topg_check_a15.py
python topg_run_sensitivity.py --part E && python topg_run_stopping_rule.py
python topg_runtime_benchmark.py --cores 10 --outdir ../exp_result/topg_a15_runtime --methods "TOPG T=40" "TOPG T=80" "TOPG T=160" \
       "Net gain T=40" "Net gain T=80" "Net gain T=160" Powershap
python topg_runtime_benchmark.py --cores 1 --outdir ../exp_result/topg_a15_runtime --methods "TOPG T=40" "TOPG T=80" "TOPG T=160" Powershap
python topg_analyze_a15.py && python topg_sim_sample_size.py && python topg_sim_diffuse_signal.py && python topg_ten_dataset_info.py
```

Amendment A14: from 2026-11-05 the environment had pandas 2.3.3 instead of 3.0.1, and a missing category became an extra dummy column on five datasets. `topg_common.load_bio_dataset` now imputes missing categories with the most frequent category under both versions, and the affected runs were repeated. The superseded files are kept in `exp_result/topg_superseded_pandas2/`.

The AMLB branch of the MARLFS comparison was run on a Linux server (Ubuntu 22.04) with the same Python and package versions; all other results were computed on the Windows desktop. The A10 notes of the protocol document this, and `topg_marlfs/topg_marlfs_server_validation_cc18_kc2.csv` shows that the server reproduces a desktop result exactly.

Every runner is resumable: results already written are skipped. A selector that fails is logged in `topg_cc18_errors.csv` and is never replaced by another method.

---

## Raw results (`exp_result/`)

Each benchmark file holds one row per (seed, dataset, method, $K$), with these columns:

- `nogueira_stability` and `mean_selection_time_sec`;
- `<clf>_mean_{roc_auc,accuracy,macro_f1}` for the four downstream classifiers `RF`, `XGB`, `SVM` and `LR`.

The method labels are `TOPG` (TOP-Gain), the baseline names, and the criteria `Net probability gain`, `OOB Brier score`, `OOB log-loss`, `OOB accuracy` and `OOB balanced accuracy`.

| Folder | Content | Paper |
|---|---|---|
| `topg_dataset_screening/` | Eligibility rules and moderators per candidate dataset. | Table 1, Table S1 |
| `topg_cc18/` | Main benchmark, 26 CC18 datasets × 3 repeats × 23 methods (18 selectors and the five alternative criteria). | Sections 4.1, 4.2 |
| `topg_cc18_analysis/` | Final CC18 statistics: Friedman ranks, Holm-adjusted comparisons, hypotheses, per-dataset outcomes. | Tables 3, 4, 6; Fig. 3 |
| `topg_amlb/` | Confirmatory benchmark, 24 AMLB datasets × 3 repeats × 17 methods. | Section 4.3 |
| `topg_amlb_analysis/` | H4a/H4b tests, replication statistics, per-dataset outcomes, selection times (computed before A9). | Table 6; Fig. 4 |
| `topg_a9_analysis/` | Comparison with all baselines after amendment A9: Holm-adjusted tests, Friedman ranks, descriptive means. | Tables 3, 5; Fig. 3; Tables S7a, S7b |
| `topg_marlfs/`, `topg_marlfs_analysis/` | MARLFS comparison per fold, and its analysis per dataset and suite. | Section 4.4; Tables S8a–S8c |
| `topg_stability_redundancy/` | Ranked lists per fold and the correlation-aware stability measures. | Section 4.6; Table S9 |
| `topg_runtime/` | Selection time per (dataset, method) on one and ten cores, with the selected lists. | Table 7; Section S11 |
| `topg_noise_analysis/` | Candidate scores under perturbations (`…_raw.csv`, 20 MB) and the derived reliability measures. | Section 4.7; Table S10g |
| `topg_sensitivity/`, `topg_sensitivity_analysis/` | Hyperparameter-sensitivity runs and their analysis. | Section 4.8; Table S12 |
| `topg_repeated_cv/`, `topg_stats/` | Original ten-dataset benchmark, five repeats, and its statistics. | Section S2 |
| `topg_benchmark/`, `topg_reference/` | Original benchmark with seed 42 (TOP-Gain and variants), and the stored baseline results it is compared with. | Section S4 |
| `topg_core_validation/` | Synthetic and OVA_Lung studies. | Section S3 |
| `topg_floor_bias/` | Floor-bias checks (amendment A11, exploratory): simulations, candidate noise levels, shadow-feature selections and their analysis. | Section 4.7; Table S10 |
| `topg_e1_netgain_T/`, `topg_e1_analysis/` | Net gain with T = 80 and 160 (amendment A12) and its comparison with TOP-Gain. | Section 4.8; Table 9 |
| `topg_e3_agg/`, `topg_e3_analysis/`, `topg_e3_runtime/` | TOP-Gain-Agg (amendment A13), its analysis and the controlled timing of TOP-Gain, TOP-Gain-Agg and Powershap. | Section 4.9; Table 10 |
| `topg_a15_ranking/`, `topg_a15_sign/`, `topg_a15_stopping/`, `topg_a15_runtime/`, `topg_a15_analysis/` | Amendment A15: ranking reproducibility (scores compressed with gzip), sign-count criterion, stopping rule, controlled timing, and their analysis. | Sections 4.2, 4.7, 4.8, 5; Tables 8, 9; Section S13 |
| `topg_superseded_pandas2/` | Results replaced under amendment A14 (computed with pandas 2.3.3); kept for transparency, not used in the paper. | Table S6 |
| `topg_tables/` | Derived tables (descriptive means, per-classifier ranks, runtime, toy simulation, robustness) and `topg_r2_tables.md`. | Several tables |
| `figures/` | Figures 1–5 of the paper. For Figs. 3 and 5 the current versions are the `_r2` files, and for Fig. 2 the `_v13` file; the files without the suffix are earlier versions. | Figs. 1–5 |

---

## Study protocol

`topg_dataset_selection_protocol.md` contains:

- the dataset rules, moderators and hypotheses, written before any selector was run on the benchmark data;
- every later change (amendments A1–A15) with its date and reason, and dated notes on every re-run. Table 2 of the paper and Table S6 summarise these amendments; they are not produced by a script.

The tables of the paper are numbered with Roman numerals and its sections as II-C, IV-G and so on; this README uses Arabic numbers (Table 8 = Table VIII, Section 4.7 = Section IV-G).

The confirmatory hypothesis H4 and its independent dataset pool were specified before any result on that pool was computed. The recent baselines (A9) and the MARLFS comparison (A10) were also specified before any of their results was computed. `topg_protocol_hashes.txt` lists the SHA-256 of each version of the protocol; its last line is the hash of the file in this repository.

## Citation

```bibtex
@article{topgain2026,
  title   = {Truncated Out-of-Bag Probability Gain for Random-Forest Wrapper Feature Selection},
  author  = {Oh, Sejong},
  note    = {Manuscript under review},
  year    = {2026}
}
```

## License

- **Code:** the source code (`exp_code/`) is released under the [MIT License](LICENSE), except `exp_code/topg_vendor_seqatt/`, which keeps the Apache 2.0 license of Google Research.
- **Data and documentation:** the experimental result data (`exp_result/`, including the figures) and the documentation (including `topg_dataset_selection_protocol.md`) are released under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](exp_result/LICENSE). Please cite the paper when you use them.

The benchmark datasets are not redistributed; they are downloaded from OpenML under their own licenses. The CAPS code (MARLFS) is not redistributed either.

## Contact

Sejong Oh, Department of Software Science, Dankook University, Republic of Korea (sejongoh@dankook.ac.kr)
