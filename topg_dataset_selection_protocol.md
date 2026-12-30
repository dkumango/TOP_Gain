# TOPG — Dataset Selection Protocol and Pre-specified Hypotheses

*Written 2026-10-11, before any TOPG or baseline result on the new datasets was computed.
This file is not to be edited after the screening results exist. Any later change must be appended as a dated amendment with its reason.*

## 1. Purpose

The goal is to support a **conditional claim** of the form: "TOPG can be expected to perform well on datasets with characteristics X, and not on datasets with characteristics Y."
To make that claim testable and free of cherry-picking:

- datasets are taken from a public benchmark suite chosen by others, using fixed structural rules;
- the dataset characteristics (moderators) and the hypotheses are fixed in advance;
- every dataset that passes the rules is analysed and reported, whether TOPG wins or loses on it.

## 2. Source pool

**OpenML-CC18** (72 curated classification tasks; Bischl et al., 2021). This suite is the standard benchmark for tabular classification, and its composition was decided independently of this study.

The ten datasets of the original TOPG benchmark are reported separately as the *original benchmark*. Their high-dimensional, small-sample microarray and proteomics datasets (P ≫ N) are kept as a separate *P ≫ N regime* analysis, because CC18 contains no such data.

## 3. Eligibility rules (applied mechanically, in this order)

| Rule | Criterion | Rationale |
|---|---|---|
| R1 | Number of features P ≥ 20 (excluding the target) | With fewer features, selection is nearly trivial. |
| R2 | Number of instances N ≤ 50,000 | Computational feasibility. This also removes the raw-pixel image sets (MNIST, Fashion-MNIST, CIFAR-10, Devnagari), which are not feature-selection problems. |
| R3 | Headroom: 0.60 ≤ ROC-AUC of a full-feature Random Forest < 0.99 | At the ceiling (≥ 0.99) or near chance (< 0.60), all selectors perform alike and the dataset cannot discriminate between them. |

The R3 reference model is fixed: a Random Forest with 100 trees and seed 42, evaluated by stratified 5-fold CV (seed 42) on the preprocessed data. This model is independent of every compared selector.

Preprocessing is identical to the benchmark: one-hot encoding of categorical features, median imputation, and stratified subsampling to 1,500 instances when N > 1,500 (seed 42).

## 4. Dataset characteristics (moderators), computed before any selector is run

All moderators are computed on the preprocessed data (≤ 1,500 instances).

| ID | Moderator | Definition |
|---|---|---|
| M-red | Redundancy | Mean over features of the maximum absolute Spearman correlation with any other feature. |
| M-pca | Effective dimensionality | Number of principal components explaining 95% of the variance (standardised data), divided by P. |
| M-nl | Non-linearity / interaction | ROC-AUC(full-feature RF) − ROC-AUC(full-feature L2 logistic regression), both by 5-fold CV. |
| M-head | Headroom | 1 − ROC-AUC(full-feature RF). |
| M-rel | Relevance density | Fraction of features with ANOVA F significant at FDR q < 0.05. |
| M-dim | Dimensionality | log10(P) and N/P. |
| M-imb | Imbalance | Majority / minority class ratio; number of classes. |
| M-cat | Categorical share | Fraction of original features that are categorical. |

## 5. Pre-specified hypotheses

Hypotheses H1–H3 follow from the mechanism analysis (manuscript Section 5.7). Truncation helps most when many candidates offer similar gains, that is, when the features are redundant, and the RF-OOB wrapper is useful when the relevant structure is non-linear.

- **H1 (accuracy).** TOPG's accuracy advantage over the baselines increases with non-linearity (M-nl).
- **H2 (stability).** TOPG's stability advantage over the net-gain criterion increases with redundancy (M-red, and inversely with M-pca).
- **H3 (scope).** TOPG's accuracy advantage decreases as headroom shrinks (M-head → 0) and is absent in the P ≫ N regime.

Other moderators (M-rel, M-dim, M-imb, M-cat) are analysed as **exploratory** and reported as such.

## 6. Outcomes and analysis plan

Per dataset (averaged over K targets, four classifiers and CV repeats):

- **ΔAUC**: ROC-AUC of TOPG minus the median ROC-AUC of all baselines. As a secondary outcome, we also report TOPG's Friedman rank among all methods.
- **ΔΦ**: Nogueira stability of TOPG minus that of the net-gain criterion (and, secondarily, the OOB Brier criterion).

For each hypothesis we will report:

1. the Spearman rank correlation between the moderator and the outcome across datasets, with a two-sided permutation p-value;
2. the outcome in the lower and upper halves of the moderator (median split), with a Mann–Whitney test.

The primary tests are H1 (M-nl vs ΔAUC), H2 (M-red vs ΔΦ) and H3 (M-head vs ΔAUC), with Holm correction across these three. The overall benchmark comparison (Friedman, Nemenyi, Holm-corrected Wilcoxon, bootstrap CIs; manuscript Section 4.3) is applied to the eligible CC18 datasets.

## 7. Amendments

**A1 (2026-10-11, during screening; implementation fix, no rule change).**
The first screening run failed to load OpenML `sick` because its column `TBG` is entirely missing, which broke the imputation step of the shared loader. The loader now drops all-missing columns before imputation (`topg_common.py`, step 1b). None of the other datasets contains such a column. The screening was re-run from scratch, and the results are in `topg_results/topg_dataset_screening/topg_screening_cc18.csv`.
Rule R1 uses the OpenML metadata feature count. For `climate-model-simulation-crashes` (metadata P = 20), two identifier-like columns are removed by the loader, leaving P = 18 in use. The dataset stays eligible under R1 as written.

**A2 (2026-10-11, before any selector was run on the CC18 datasets; design decision).**
The panel sizes are fixed for all datasets at **K ∈ {5, 10, 15, 20}**, keeping only the values with K ≤ P/2. The proportional rule of the original benchmark (10–40% of P) is not used, for two reasons. It would set K = 200 for madelon, which makes the wrapper selectors computationally infeasible, and it makes panel sizes incomparable across datasets. Each selector produces one ranked list of length max(K) per fold, and the first K features are evaluated.

**A3 (2026-10-12; registered BEFORE any moderator or selector result was computed on the confirmatory datasets).**

*Status of H1–H3.* In the interim CC18 analysis (3 repeats, 26 datasets, without varSelRF/VSURF), none of H1–H3 was supported after Holm correction (H1 ρ = +0.38, p = 0.059; H2 ρ = −0.29, opposite to the predicted direction; H3 ρ = −0.18). These hypotheses will be reported as not confirmed.

*New hypothesis, derived from the exploratory CC18 analysis* (relevance density M-rel vs ΔAUC ρ = −0.44, p = 0.025; vs ΔΦ ρ = −0.42, p = 0.032; both unadjusted and post hoc):

- **H4a (primary).** ΔAUC (TOPG minus the median of the baselines) decreases with relevance density M-rel. TOPG's accuracy advantage is larger when only a small fraction of the features is univariately relevant.
- **H4b (secondary).** ΔΦ (TOPG minus net gain) decreases with M-rel.

*Confirmatory dataset pool.* OpenML suite 271 ("AutoML Benchmark All Classification", 71 datasets), excluding every dataset that is in OpenML-CC18 by dataset id or by name. This leaves 40 candidates. The same rules are applied, with one change fixed now: **R2 is relaxed to N ≤ 1,000,000.** All data are subsampled to 1,500 instances anyway, so N only affects loading cost. With N ≤ 50,000, only 18 candidates would pass R1 + R2, which is too few for a confirmatory correlation test. R1 (P ≥ 20) and R3 (0.60 ≤ AUC of a full-feature RF < 0.99, same reference model) are unchanged. Moderators are computed exactly as in Section 4 by the same script.

*Design.*

- Same protocol as the CC18 benchmark: repeats with seeds 1, 2 and 3, K ∈ {5, 10, 15, 20} with K ≤ P/2, fold-wise imputation, and four classifiers.
- Methods: TOPG, the net-gain criterion and the twelve Python baselines of the interim analysis (ANOVA, mRMR, JMI, ReliefF, Elastic Net, HSIC-Lasso, Stability Selection, Boruta, SVM-RFE, RF impurity, RF permutation, RF-RFE).
- ΔAUC uses the median over these twelve baselines, exactly as in the analysis that generated H4. varSelRF and VSURF are not run on the confirmatory set, for computational reasons.

*Tests.*

- H4a: one-sided Spearman permutation test (10,000 permutations; alternative ρ < 0) of M-rel against ΔAUC, at α = 0.05.
- H4b: the same test against ΔΦ, at α = 0.05, reported as secondary.
- We also report whether TOPG's overall advantage over the baselines (Friedman rank, Holm-adjusted Wilcoxon tests, bootstrap CIs) replicates on the confirmatory set.

*Interpretation rule.* H4a is called confirmed only if the confirmatory test rejects. Otherwise the relevance-density pattern is reported as exploratory and not confirmed.

**A4 (2026-10-13, during the AMLB run; implementation fixes, no change to rules, methods or outcomes).**

1. The AMLB run aborted while loading `KDDCup09_appetency` with an out-of-memory error. The shared loader built a dense float64 one-hot matrix on all 50,000 rows (more than 70,000 dummy columns) before subsampling.
   - The loader now creates sparse float32 dummies, subsamples first, and densifies afterwards.
   - The selected rows depend only on y and the seed, so the output is unchanged.
   - Verified bit-identical (same columns, values, dtypes and labels) against the previous loader on credit-g, sick, cylinder-bands, PhishingWebsites, churn, jannis and kick, with and without numeric imputation.
   - KDDCup09_appetency now loads with 71,640 features, the same as in the screening.
2. *Transient infrastructure errors.* One selector call (RF permutation, fabert, seed 1, fold 3) failed with a joblib `PicklingError` ("could not pickle the task to send it to the workers"). This is a parallel-transport failure under memory pressure, not a property of the method.
   - Policy: a (seed, dataset, method) cell that failed with an infrastructure error (MemoryError, PicklingError or a worker crash) is re-run once in full.
   - Every error stays logged in `topg_cc18_errors.csv`.
   - An error raised by the selector's own computation is not retried; that cell stays empty, as specified in the runner.

**A5 (2026-10-14, during the AMLB run; efficiency fix, results unchanged).**
The RF-permutation baseline passed pandas DataFrames to `sklearn.inspection.permutation_importance`. joblib memory-maps NumPy arrays once but re-pickles a DataFrame for every per-feature job, so for P ≈ 70,000 (KDDCup09_appetency) a single fold had not finished after 18 h.

- The selector now passes NumPy arrays (same rows, values and seeds).
- Verified identical top-20 selections against the previous implementation on qsar-biodeg, madelon and cylinder-bands, for seeds 1 and 2.
- Results already computed (all of CC18; AMLB seed 1 for the smaller datasets) are therefore kept.
- The AMLB run was stopped during KDDCup09_appetency seed 1, fold 1 (nothing of that cell had been saved) and restarted; it resumes cell by cell.

**A6 (2026-10-15, during the AMLB run; crash fix in the JMI baseline, no change in non-crashing cases).**
JMI raised `list.remove(x): x not in list` on porto-seguro (seed 2, fold 3). When a feature already selected is constant within the training fold, its correlations are NaN, every remaining score is NaN, and no candidate was chosen.

- The fix: in exactly that situation, choose the remaining feature with the highest MI with y.
- Runs that did not crash follow the unchanged code path and are therefore unaffected.
- Treatment: this is a bug in our implementation of the baseline, not a property of the JMI method, so the affected (seed, dataset) JMI cells are re-run with the fix after the main AMLB run. The error stays logged in `topg_cc18_errors.csv`.
- The CC18 benchmark had no JMI failures.

**A7 (2026-10-20, after the AMLB main run finished; re-runs under the A4 policy, no change to rules, methods or outcomes).**
The main run left four cells empty, all with infrastructure errors (logged in `topg_results/topg_amlb/topg_cc18_errors.csv`):

- KDDCup09_appetency, seed 2: RF permutation (MemoryError) and ReliefF (MemoryError);
- jannis, seed 3: RF permutation (BrokenProcessPool);
- jasmine, seed 3: RF permutation (PicklingError).

Each was re-run once in full with unchanged code and settings (log `topg_results/topg_logs/topg_log_amlb_rerun.log`, 2026-10-19 19:12 to 2026-10-20 08:07). All four succeeded. The confirmatory set is complete: 24 datasets × 3 repeats × 14 methods.

The confirmatory analysis (`topg_analyze_amlb.py`, outputs in `topg_results/topg_amlb_analysis/`) was run once on the complete data.

**A8 (2026-10-20; registered before any result of this study was computed; additional robustness study, no change to the benchmark).**
*Hyperparameter sensitivity of the TOPG surrogate (self-review item B2).* The surrogate configuration was fixed a priori (T = 40 trees, maximum depth 5, candidate pool m = min(P, max(200, 5K)) for P > 150) and was not tuned. This study changes one setting at a time:

- **Part A, CC18:** all 26 eligible datasets, repeats 1–3. T ∈ {20, 80, 160}; maximum depth ∈ {3, 8}.
- **Part B, pool size:** the AMLB datasets with P > 150, where the pool is active (17 datasets), repeat 1 only. Pool factor ∈ {0.5, 2}, giving m = min(P, factor · max(200, 5K)).

Everything else is identical to the main benchmark: folds, K grid, imputation, four classifiers, seeds and Python parallelism. The default TOPG results are taken from the main benchmark files.

The code change is a `pool_size_factor` argument with default 1.0, which reproduces the original pool exactly.

*Outcomes.* For each variant, the per-dataset difference to default TOPG is reported for ROC-AUC, accuracy, Macro-F1 and Φ: mean, bootstrap 95% CI, wins and losses, and Wilcoxon p, Holm-adjusted over the variants of each part. For Part A, we also report:

- the variant's Friedman rank among the 15 CC18 methods when it replaces default TOPG;
- the variant's stability compared with the net-gain criterion.

*Reporting rule.* The study is descriptive. All variants are reported, whatever their results. No variant replaces the default in the main results.

*A8 completion note (2026-10-21).*

- **Correction to the text above.** Part B covers **16** AMLB datasets with P > 150, not 17. The rule "P > 150" was applied as written; the count of 17 was a counting error.
- **Execution.** Part A ran 2026-10-20 18:33 to 2026-10-21 00:28 and Part B to 02:12, with no failed cells and no re-runs.
- **Analysis.** `topg_analyze_sensitivity.py` was run once on the complete data; the outputs are in `topg_results/topg_sensitivity_analysis/`.
- **Interpretation caveat, recorded before the manuscript text was written.** The comparison "variant versus net gain" uses the net-gain criterion at the default T = 40. It is therefore not a same-T comparison.

**A9 (2026-11-05; registered before any result of these methods was computed; additional baselines after the KAIS review).**
*Reason.* The KAIS decision asked for comparisons with recent methods from top venues. Three recent baselines are added to both benchmarks. CAPS (KDD 2025) will be registered separately (A10), after a timing pilot.

*Methods.* Each uses the official implementation and returns a ranking of length max(K):

- **STG** (Yamada et al., ICML 2020).
  - Implementation: pip package `stg`. A shim restores the `collections` aliases that were removed in Python 3.10.
  - Configuration: the classification example of the official README, i.e. hidden layers [60, 20], tanh, SGD with learning rate 0.1, full-batch training, σ = 0.5, λ = 0.5, 2,000 epochs.
  - Ranking: gate probability, with ties broken by the raw gate parameter.
- **Sequential Attention** (Yasuda et al., ICLR 2023).
  - Implementation: the official Google Research code, vendored unchanged in `topg_vendor_seqatt/`. It runs with TensorFlow 2.16 and Keras 2 (`tf_keras`) in the separate environment `topg_venv_py312`, through `topg_seqatt_bridge.py`. Under Keras 3 the attention weights are not trained.
  - Configuration: one hidden layer of 67 units (official default), batch size 128, Adam with learning rate 1e-3 and no decay, no batch normalisation, 2,000 training steps, one feature selected per step.
  - Ranking: the order of selection.
  - Seeds: Python, NumPy and TensorFlow are seeded directly, because `set_random_seed` fails in this environment.
- **Powershap** (Verhaeghe et al., ECML PKDD 2022).
  - Implementation: pip package `powershap` 0.1.0.1, which requires Python ≤ 3.13. It runs in `topg_venv_py312` through `topg_powershap_bridge.py`.
  - Configuration: package defaults, i.e. a CatBoostClassifier with 250 estimators, automatic mode and a stratified validation split. The CatBoost seed equals the repeat seed.
  - Ranking: p-value (ascending), then mean absolute SHAP impact (descending).

*Common rules.*

- Each method sees only the training fold.
- For P > 500, a method is applied to the 500 features with the largest ANOVA F on the training fold, the same pre-filter as HSIC-Lasso and Stability Selection.
- Neural methods receive inputs standardised on the training fold.
- Only the selection step runs in the separate environment. Evaluation uses the unchanged benchmark code (four classifiers, same folds and seeds), as for the R baselines.
- Failures are logged and never replaced (A4 policy).

*Datasets and analysis.*

- Both benchmarks are run, all 26 CC18 datasets and all 24 AMLB datasets, each with repeats 1–3.
- The new methods are reported as additional baselines in the same dataset-level comparisons: Friedman, Nemenyi, Holm-adjusted Wilcoxon tests and bootstrap CIs. The Holm families grow accordingly.
- The pre-registered hypotheses H1–H4 are not re-tested with the new baselines. Their outcomes ΔAUC and ΔΦ were defined on the registered baseline sets.

*Verification before registration.* Each method was run twice on one fold of qsar-biodeg, spambase, madelon and Bioresponse. The rankings were deterministic. The top-10 features gave a clearly higher RF ROC-AUC than random features, for example on madelon: STG 0.60, Sequential Attention 0.84, Powershap 0.91, random 0.49. An earlier Keras 3 run of Sequential Attention was at random level and is not used.

**A10 (2026-11-05; registered before any MARLFS result was computed; baseline B1).**
*Change from the plan.* CAPS (KDD 2025) was planned as B1 and is replaced by MARLFS.

- The official CAPS code requires a GPU and records produced by GAINS.
- A pilot on CPU projected 11–16 days for the 26 CC18 datasets with the published settings.
- The author therefore chose MARLFS: K. Liu, Y. Fu, et al., "Automated feature selection: a reinforcement learning perspective", TKDE 2021. It is the reinforcement-learning method from which the CAPS line starts. CAPS is cited only.

*Implementation.*

- `gen_marlfs` from the CAPS repository (commit 2435e3c, `baseline/model/MARLFS.py`), with two mechanical patches: `.cuda()` calls removed and `n_jobs=128` replaced by `n_jobs=-1`.
- The code is kept outside the public release in `topg_external/caps_code`, because the repository has no license. `topg_marlfs.py` builds the FeatureEvaluator from the training fold in memory. This keeps the implementation's internal 80/20 split (random_state 0), its RF 5-fold-CV objective (weighted F1 for binary tasks, micro-F1 for multi-class tasks) and its MEMORY_CAPACITY of 200.
- EXPLORE_STEPS = 500, N_STATES = 64.
  - The CAPS records collector uses 100 steps. With MEMORY_CAPACITY = 200, the DQN agents then never learn, and the implementation itself states that the number of steps should exceed the memory capacity.
  - 500 steps give 300 learning steps.
  - The module default of 3,000 steps costs hours per fold.
- PyTorch seed = repeat seed; NumPy is seeded by the implementation.
- For P > 500, the top-500 ANOVA-F pre-filter on the training fold applies, as in A9.

*Design.*

- Both suites (26 CC18 and 24 AMLB datasets), repeat 1 only (seed 1), the benchmark's five folds.
- MARLFS chooses its own subset size k. TOP-Gain is run on the same training fold with K = min(k, 20); 20 is the largest panel of the main benchmark. Both panels are evaluated on the test fold with the four classifiers.
- When k > 20, TOP-Gain uses fewer features than MARLFS, which favours MARLFS. This is stated in the paper.

*Analysis.*

- Unit: the dataset, with metrics averaged over folds and classifiers.
- TOP-Gain versus MARLFS: mean paired difference with a bootstrap 95% CI, wins and losses, and a two-sided Wilcoxon test, per suite.
- Nogueira's Φ over the five folds for both methods.
- The panel sizes k are reported.

*Pilot (before registration).* On one fold each of kc2 and qsar-biodeg, MARLFS took 220 s and 357 s, selected 11 of 21 and 31 of 41 features, and was deterministic over two runs.

*A9 re-run note (2026-11-05 13:40).* Powershap failed on steel-plates-fault (seed 1, fold 5). The bridge process ended without output while A9 and A10 were running at the same time. A direct reproduction of the same fold succeeded, so the failure is classified as infrastructure. The cell was re-run once in full under the A4 policy and succeeded (five folds). The original error stays logged in `topg_cc18_errors.csv`.

*A9 re-run note (2026-11-05 15:55).* Powershap failed on mfeat-fourier (seed 2, fold 3) in the same way as before: the bridge process ended without output. The cell was re-run once in full under the A4 policy and succeeded (five folds). The original error stays logged. From this point on, the bridge also logs the process exit code, a diagnostic change only.

*A9 note (2026-11-06 00:20): amazon-commerce-reviews, seed 1, Powershap.*

- **Failure in the main run.** Fold 5 failed. The bridge process crashed with Windows exit code 0xC0000005 (access violation). This is the first failure for which the new exit-code logging recorded the cause; the two earlier silent Powershap failures were probably the same kind of crash.
- **First re-run.** Run while the A9 main run and the A10 MARLFS run were both active. It crashed in the same way at fold 1, although the main run had completed folds 1–4 of this cell.
- **Diagnosis.** CatBoost fit and SHAP were run in isolation on the same fold-1 data, with thread_count −1 and with thread_count 4. Both completed normally.
- **Classification.** The crash is an intermittent native crash under concurrent load, that is, an infrastructure failure.
- **Decision.** Because the single re-run allowed by A4 failed for the same infrastructure reason under the same load, one further attempt will be made after the A9 main run has finished, with no other benchmark selector process running. If it fails again, the cell stays empty and is reported. No setting of the method is changed.

*A9 note (2026-11-06 03:40).* Powershap crashed again with exit code 0xC0000005 on amazon-commerce-reviews (seed 2, fold 4), during concurrent load. All other datasets have completed without this error so far. This cell joins the post-main-run, low-load attempt for seed 1 described above, with the same rules: one attempt, no change of settings, and an empty cell if it fails.

*A9 note (2026-11-06 08:20).*

- **Main run finished.** The A9 main run ended at 08:12. AMLB is complete for STG and Sequential Attention (72/72 cells each). Powershap has 70/72; the two amazon-commerce-reviews cells (seeds 1 and 2) are missing.
- **Change from the earlier plan.** The planned second attempt for these two cells is started now, not after all selector processes have finished. A10 (MARLFS) will run for several more days. With the A9 main run finished, the concurrent load drops from three heavy processes to two.
- **Rules.** The two cells are run one after the other, once each, with unchanged settings. A cell that fails again stays empty and is reported.

*A9 note (2026-11-06 09:35).* The second attempt for amazon-commerce-reviews (seeds 1 and 2, Powershap) succeeded on all five folds of each cell. A9 is now complete on both suites: 78/78 CC18 cells and 72/72 AMLB cells for each new method.

*A10 note (2026-11-06 21:25; no AMLB MARLFS result had been computed).* The AMLB branch of A10 is moved from the Windows PC to a Linux server. The CC18 branch stays on the PC and is unchanged.

- **Reason.** On the PC, the AMLB branch would start only after CC18 and would take several more days. The server allows six datasets to run in parallel.
- **Environment.**
  - Server: Ubuntu 22.04, AMD Ryzen 9 5900X (24 threads), CPU only.
  - Python 3.14.3 with the same package versions as the PC: numpy 2.4.3, scipy 1.17.1, scikit-learn 1.8.0, pandas 2.3.3, torch 2.11.0 (CPU), xgboost 3.2.0, openml 0.15.1.
  - Code: the same files as on the PC, uploaded unchanged.
  - Settings: six datasets in parallel, four threads each (OMP_NUM_THREADS = 4, LOKY_MAX_CPU_COUNT = 4).
- **Equivalence check before the move.** The completed CC18 dataset kc2 (five folds) was re-run on the server. The result is kept in `topg_results/topg_marlfs/topg_marlfs_server_validation_cc18_kc2.csv`.
  - TOP-Gain's selection path was identical on all five folds, so data loading and the TOP-Gain wrapper reproduce across machines.
  - In the one fold where MARLFS chose the same subset on both machines, all evaluation metrics were identical.
  - MARLFS chose different subsets in four of five folds (k = 3, 21, 6, 11, 9 on the server and 11, 19, 12, 6, 9 on the PC).
- **Consequence.** MARLFS's output depends on the platform. The PyTorch DQN training is sensitive to floating-point order, so the platform acts like a different random seed. The AMLB comparison is still paired within each fold on one machine: MARLFS and size-matched TOP-Gain are computed together on the server. AMLB MARLFS results are therefore not mixed with PC results, and the paper states the platform of each suite.
- **Guard.** `topg_results/topg_marlfs/topg_marlfs_amlb_runs_on_server.txt` makes the PC's AMLB step exit without running. This guard is added to `topg_run_marlfs.py`.

*A10 re-run note (2026-11-06 23:00; AMLB, server).* Six datasets failed at the OpenML download before any fold was computed: christine, dilbert, kick, riccardo, robert and guillermo. The errors were HTTP 503, server errors and an ARFF checksum mismatch, so they are classified as infrastructure. Each dataset gets one re-run under the A4 policy with unchanged settings. The first-attempt logs are kept on the server as `logs/amlb_<dataset>_attempt1.log`.

- christine, dilbert and kick downloaded successfully on a retry; OpenML verifies the checksum of the file.
- riccardo, robert and guillermo failed again. They were loaded from the PC's OpenML cache instead: the parquet data file and the description, feature and quality XML files were copied to the server. Their MD5 checksums matched on both machines, so the data are the same as those used in the main AMLB benchmark.

*A10 note (2026-11-07 01:35; AMLB, server).* The re-run of riccardo ended at data loading, again before any fold was computed. Between the cache installation (2026-11-06 23:00) and the start of this re-run, the dataset's cache directory had been removed on the server, so OpenML fell back to the ARFF download and failed the checksum again. MARLFS itself never ran for riccardo. The cache was reinstalled from the same verified files, a test load succeeded, and riccardo was started with unchanged settings. This start is counted as completing the single A4 re-run, because no selector computation took place in either earlier attempt. Logs: `logs/amlb_riccardo_attempt1.log` and `logs/amlb_riccardo_attempt2.log`.

*A10 re-run note (2026-11-07 02:35; AMLB, server).* Higgs failed at the OpenML download (ARFF checksum mismatch) before any fold was computed, which is an infrastructure failure. It was loaded from the PC's OpenML cache: the parquet file plus the XML files, with the MD5 of the parquet file matching on both machines. It was then re-run once under A4 with unchanged settings. The first-attempt log is kept as `logs/amlb_Higgs_attempt1.log`.

*A10 completion note (2026-11-07 17:35).* A10 is complete on both suites.

- CC18: 26 datasets, 130/130 folds, on the PC; finished 2026-11-07 05:24.
- AMLB: 24 datasets, 120/120 folds, on the Linux server; finished 2026-11-07 17:05.
- No MARLFS or TOP-Gain computation failed. The only failures were the OpenML download failures recorded above.
- The server logs are archived in `topg_results/topg_logs/topg_logs_a10_marlfs_amlb_server.tgz`.
- The analysis follows the registered plan (`topg_analyze_marlfs.py`); outputs are in `topg_results/topg_marlfs_analysis/`.

**A11 (2026-11-22; exploratory analyses, not registered before they were run).**

- **Content.** Floor-bias checks of the condition under which the positive floor of TOP-Gain cancels in the ranking (the candidates of a step must have similar noise levels):
  - noise levels of the candidates, measured with 20 forest seeds on the six datasets of the ranking-reliability analysis (`topg_noise_sigma.py`);
  - shadow features (permuted copies) added to the 26 CC18 datasets, counting the shadows each wrapper criterion selects (`topg_shadow_test.py`);
  - simulations of unequal noise levels, of a reference noise common to all candidates, and of a partial truncation (`topg_floor_bias_sim.py`);
  - the analysis of these results (`topg_analyze_floor_bias.py`). Outputs are in `topg_results/topg_floor_bias/`.
- **Status.** These analyses are reported as exploratory. No registered analysis, hypothesis or result was changed. The shadow comparison is tested with Holm correction over its three pairs.

**A12 (2026-11-23; registered before any result of this study was computed).**

- **Reason.** A pre-submission review asked whether the net-gain criterion reaches the stability of TOP-Gain when it is given more trees. Truncation and a larger surrogate forest both reduce OOB noise, and so far only TOP-Gain was run at T ≠ 40 (amendment A8).
- **Design.** The net-gain wrapper (criterion: mean OOB true-class probability, otherwise identical to the benchmark) is run with T = 80 and T = 160 surrogate trees on all 26 CC18 datasets, repeats 1–3, with the folds, K grid, imputation and four classifiers of the main benchmark. Script: `topg_run_sensitivity.py --part C`; outputs in `topg_results/topg_e1_netgain_T/`. TOP-Gain at T = 40, 80, 160 and the net gain at T = 40 are taken from the existing benchmark (A3) and sensitivity (A8) files.
- **Comparisons.** (i) TOP-Gain vs net gain at T = 80; (ii) TOP-Gain vs net gain at T = 160 (equal cost); (iii) net gain at T = 160 vs TOP-Gain at T = 40 (net gain with four times the trees).
- **Outcomes and tests.** Primary: Nogueira's Φ; secondary: ROC-AUC (as in the main analysis: dataset-level means over repeats, K and classifiers). Paired two-sided Wilcoxon signed-rank tests over the 26 datasets, Holm-corrected over the three comparisons within each outcome, α = 0.05; mean differences with bootstrap 95% CIs (10,000 resamples). Selection times (ten cores, benchmark parallelism) are reported descriptively.
- **Expectation.** TOP-Gain is more stable than the net gain at equal T (comparisons i and ii). No direction is predicted for comparison (iii).

**A13 (2026-11-26; registered before any result of this study was computed).**

- **Reason.** A pre-submission review (IEEE Access) repeated an earlier editorial objection: TOP-Gain is less stable than Powershap and its stability advantage holds only against other criteria inside the same wrapper. The manuscript already proposes subsample aggregation as the remedy (Section 5) but has not tested it.
- **Method (TOP-Gain-Agg).** On each training fold, B = 5 stratified random subsamples of 50% of the training instances are drawn without replacement (subsample b uses random_state = 1000·seed + b). Default TOP-Gain (T = 40, depth 5, seed = repeat seed) selects an ordered list of max K features on each subsample. The lists are aggregated by a truncated Borda count: a feature at position r (1-based) in list b receives max K − r + 1 points; features are ranked by total points, ties by the number of lists that contain them, then by column name. The top max K features form the output list, from which the nested panels K ∈ {5, 10, 15, 20} are taken as in the benchmark. B, the subsample fraction and the aggregation rule are fixed a priori and not tuned.
- **Design.** All 26 CC18 datasets, repeats 1–3, the folds, K grid, imputation and four classifiers of the main benchmark. Script: `topg_run_sensitivity.py --part D`; outputs in `topg_results/topg_e3_agg/`. TOP-Gain (T = 40 and T = 160) and Powershap results are taken from the existing benchmark (A3, A9) and sensitivity (A8) files.
- **Comparisons (confirmatory).** (i) TOP-Gain-Agg vs Powershap, Φ; (ii) TOP-Gain-Agg vs TOP-Gain, Φ; (iii) TOP-Gain-Agg vs Powershap, ROC-AUC; (iv) TOP-Gain-Agg vs TOP-Gain, ROC-AUC. Paired two-sided Wilcoxon signed-rank tests over the 26 datasets (dataset-level means over repeats, K and classifiers, as in the main analysis), Holm-corrected over the four comparisons, α = 0.05; mean differences with bootstrap 95% CIs (10,000 resamples). TOP-Gain with T = 160 versus Powershap is reported descriptively only, because the Φ ranks of both were already known (A8).
- **Cost.** Selection time of TOP-Gain-Agg, TOP-Gain and Powershap re-timed in one session on the runtime-study unit (repeat 1, fold 1, all 26 CC18 datasets, one call at a time), on one core and on ten cores (`topg_runtime_benchmark.py`, outputs `topg_results/topg_e3_runtime/`). Reported as total time over datasets and the median per-dataset ratio.
- **Expectation.** TOP-Gain-Agg is more stable than TOP-Gain (ii). No direction is predicted for (i), (iii) or (iv); a loss of ROC-AUC against TOP-Gain would be reported as the price of aggregation.
- **Exploratory, not confirmatory (data already exist).** Whether the reproducibility of TOP-Gain's candidate ranking (ranking-reliability analysis) and its set stability can be explained by a floor that differs reproducibly between candidates: on the six ranking-reliability datasets, the TOP-Gain score of each candidate is related to its noise level σ_f measured with 20 forest seeds (A11 data), and the ranking reliability is recomputed after removing the estimated floor 0.40·σ_f (σ_f from the A11 seeds). These analyses are labelled exploratory in the manuscript.

**A14 (2026-11-26; correction of a software deviation, recorded before any re-run result was computed).**

- **Finding.** The Python 3.14 environment changed from pandas 3.0.1 to pandas 2.3.3 on 2026-11-05. In the data loader (`topg_common.load_bio_dataset`), categorical columns are converted with `.astype(str)` before the most-frequent imputer. Under pandas 3 a missing category stays missing and is imputed; under pandas 2.x it becomes the string "nan" and then an extra dummy column. This changed the encoded data of five eligible datasets: sick (+1 column), cylinder-bands (+12), porto-seguro (+9), kick (+11) and KDDCup09_appetency (+22). The screening, the main benchmark (TOP-Gain, the 14 established baselines and the five criteria), the sensitivity study (A8) and the runtime study of these methods used the original columns. The A9 baselines, MARLFS (A10), the net gain with T = 80 and 160 (A12), TOP-Gain-Agg (A13), the A9 timings and the shadow test used the extra columns.
- **Correction.** The loader masks missing categories before the imputer, which gives the pandas 3 behaviour under both versions. Checks before any re-run: N and P equal the screening values on all 50 eligible datasets, and the TOP-Gain, ANOVA and RF-RFE selections on sick and cylinder-bands equal those of the runtime study made under pandas 3.
- **Re-runs (same design, seeds and settings as registered).** On the affected datasets: the three A9 baselines (both suites, repeats 1–3), the net gain with T = 80 and 160 and TOP-Gain-Agg (sick and cylinder-bands, repeats 1–3), the A9 timings of sick and cylinder-bands, and the complete A13 timing. The superseded files are kept in `topg_results/topg_superseded_pandas2/` (`topg_prepare_pandas_fix_rerun.py`). All analyses that use these results are recomputed, and the A12 and A13 analyses are reported only from the re-run data.
- **Kept.** MARLFS (A10) and the exploratory analyses of the shadow test, the noise levels and the correlation-aware stability gave all compared methods the same columns within each run; they are kept, and the column counts of the MARLFS runs are reported.

**A15 (2026-12-27; written before any result of these studies was computed).**

- **Reason.** Reviews of IEEE Access manuscript Access-2026-62569 (decision: reject, resubmission encouraged). Reviewers 2 and 3: the ranking-reproducibility analysis treats 24 combinations of six datasets and four nested subset sizes as statistical units although they are dependent, all subsets lie on the TOP-Gain search path, and the floor correction may not support the conclusion about the source of the higher reproducibility. Reviewer 3: the 2.9-fold selection time of T = 160 combines timings of different runs. Reviewer 1: comparison with a sign-count criterion, and use of a sign-based stopping rule.
- **What was already known.** On 2026-12-27 the existing six-dataset data were re-analysed with the dataset as the unit: TOP-Gain has the higher mean Spearman correlation than each of the five alternative criteria on 6 of 6 datasets under both perturbations (exact two-sided Wilcoxon p = 0.031, the smallest value possible with six datasets; 0.16 after Holm correction over five comparisons). This motivates part 1. These six datasets are not used in the confirmatory test of part 1.

*Part 1: ranking reproducibility with the dataset as the unit (confirmatory).*

- **Datasets.** The 24 eligible CC18 datasets that were not used in the first analysis (all 26 except qsar-biodeg and Bioresponse). Training part of repeat 1, fold 1 of the benchmark, with the benchmark's preprocessing.
- **Search paths.** Fixed subsets S = the first s features, s in {1, 3, 6, 10}, of three orders: (P1) the TOP-Gain order, (P2) the net-gain order (both T = 40, depth 5, seed 1, on the same training fold), (P3) one random order of the candidate pool (NumPy generator, seed 2026). Candidates = the candidate pool of the algorithm minus S.
- **Perturbations.** As in the first analysis, 20 replicates each: (seed) candidate forests with seed r and reference forest with seed r + 1000, r = 0..19; (data) stratified 80% subsample r, forest seeds 42 and 1042.
- **Criteria.** TOP-Gain, net gain, Brier score, log-loss, OOB accuracy, OOB balanced accuracy, and the net sign count, that is, the share of instances with an increase minus the share with a decrease.
- **Primary outcome.** Mean pairwise Spearman correlation of the candidate scores under data perturbation, averaged over the four sizes and the three paths, which gives one value per dataset. TOP-Gain is compared with the six other criteria by two-sided Wilcoxon signed-rank tests over the 24 datasets, Holm-corrected over the six comparisons, alpha = 0.05, with bootstrap 95% CIs of the mean difference (10,000 resamples of datasets).
- **Secondary outcomes.** (a) The same test for each path separately (Holm over six within a path); (b) seed perturbation; (c) top-1 and top-5 agreement and ICC. Reported with the same statistics and labelled secondary. The first six datasets are reported descriptively at the dataset level.
- **Generalisation rule.** The manuscript claims higher reproducibility beyond the TOP-Gain path only against those criteria for which the difference is positive and significant on both P2 and P3.

*Part 1b: positive floor.*

- For every candidate, 20 further forest pairs (candidate seed 100 + r, reference seed 1100 + r, full training fold) estimate the per-instance mean and standard deviation of p_i(S+f) − p_i(S). The standard deviation therefore contains the noise of the candidate forest and of the reference forest; the two components are also recorded separately. These seeds are not used for the scores that are corrected.
- Two corrected scores: (F1) TOP-Gain minus 0.40 times the mean standard deviation (the correction used in A13); (F2) TOP-Gain minus the instance-wise floor, mean over i of E[max(0, d_i + s_i Z)] − max(0, d_i) with Z standard normal and d_i, s_i the estimated mean and standard deviation, which does not assume that candidates leave all instances unaffected.
- Test: F1 and F2 versus the net gain on the primary outcome (Holm over the two), and F1 and F2 versus TOP-Gain (mean difference with CI). Even if both corrected scores remain more reproducible than the net gain, the conclusion is limited to: the estimated floor does not account for the difference; the correction assumes normal noise and measures forest noise, not sampling noise.

*Part 2: controlled timing of the number of trees.*

- One session, one call at a time on an otherwise idle machine, repeat 1, fold 1, all 26 CC18 datasets. Ten cores: TOP-Gain and net gain with T = 40, 80 and 160, and Powershap. One core: TOP-Gain with T = 40, 80 and 160, and Powershap. Reported: total time and median per-dataset ratio to TOP-Gain with T = 40. These values replace the 2.9-fold ratio and the time column of the tree-number table, whatever the result.

*Part 3: sign-count criterion and sign-based stopping.*

- **Confirmatory.** The net sign count replaces the criterion in the wrapper of the criterion comparison (T = 40, same pool, forests, seeds and tie-breaking), 26 CC18 datasets, repeats 1–3. TOP-Gain versus sign count in Phi and in ROC-AUC, Wilcoxon over datasets, Holm over the two; bootstrap CIs. No direction is predicted. Net gain versus sign count is descriptive. The Holm family of the original five criteria is not changed.
- **Exploratory.** Sign-based stopping for TOP-Gain: on repeat 1 (five folds, 26 datasets), after TOP-Gain has chosen the feature of a step, a new forest pair (candidate seed 3000 + step, reference seed 4000 + step) gives the signs of the per-instance changes; ties are dropped and a one-sided binomial test (alpha = 0.05) is applied. The search stops before the first feature that is not significant (at least one feature is kept; at most the largest benchmark K). Reported: chosen sizes, and the ROC-AUC of the stopped panel against the panel with the largest K. The signs of different instances are not independent because the instances share forests, so the test level is nominal.

*Reporting.* All results are reported whatever their direction. If the primary test of part 1 does not favour TOP-Gain over a criterion, the corresponding mechanism claim (contribution 1, Sections IV-G, V and VI) is removed or limited to the first six datasets as a descriptive observation. Scripts: `topg_run_ranking_repro.py`, `topg_analyze_ranking_repro.py`, `topg_runtime_benchmark.py`, `topg_run_sensitivity.py --part E`, `topg_run_stopping_rule.py`, `topg_analyze_a15.py`. Outputs: `topg_results/topg_a15_*/`.

*A15 completion note (2026-12-28).* All five runs of A15 finished on 2026-12-27 without failures or missing cells. The registered analyses were run with scripts written before any result was read (`topg_analyze_ranking_repro.py`, `topg_analyze_a15.py`). Two analyses were added after the results were seen and are exploratory: the check of the floor correction with shuffled constants and with the same constants subtracted from the net gain (`topg_check_a15.py`), and a simulation of the sample size (`topg_sim_sample_size.py`).
