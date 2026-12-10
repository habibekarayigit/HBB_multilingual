# Second (sealed) external validation: pre-registration of the evaluation

Written: 2026-12-09 22:18 (+03:00). When this file was written, no DE/PL result of any kind had been computed or looked at.
Nothing had been computed from the labels or the predictions of the sealed set: the only inspection of
`data/external/ext2_eval.csv` was of the id, lang and split columns (item counts: DE test 3398, DE pool 500, PL test 961,
PL pool 500). Five of the eighteen external prediction files were being written; none had been opened. This file is not
edited after the analysis starts. Any forced change is appended at the end under a heading "DEVIATIONS", with the
date-time and the reason.

Code: `src/pame_external.py --ext ext2` (the same script as the AR/DA/GR analysis, generalised by an `--ext` option; the
default `--ext ext1` reproduces the AR/DA/GR outputs byte for byte). Outputs: `outputs/tables/T20_external2.csv`,
`T20_external2_paired.csv`, `T20_external2_labels.csv`, `EXTERNAL2_REPORT.md`. CPU only. Run once, after all 18
prediction files exist.

## 1. Data

* Targets: German, GermEval 2018 (DE), and Polish, PolEval 2019 (PL). File `data/external/ext2_eval.csv` with columns id,
  text, label, lang and split. Split `test` is scored. Split `pool` holds 500 training inputs per language: these are the
  unlabelled inputs for the inductive variant, and their labels serve as the label budget of the label-light mode
  (Section 3). The text column is never loaded.
* Sources: the 18 single-source XLM-R-base models of the study (TR, KO, JA, FI, HU, EN x seeds 42, 123, 456).
  Predictions: `outputs/predictions_external/xlm-roberta-base__<L>__single_source__s<seed>__ext2.csv`.
* Model identity. TR is accepted only for inference from the saved study checkpoint
  `outputs/models/xlm-roberta-base__TR__s<seed>`; it uses the study dev files (`__devpred`). For KO/JA/FI/HU/EN:
  * If the re-run's best_dev_macro_f1 equals the study log (|Δ| ≤ 1e-6, cross-checked against the own-language dev
    Macro-F1 of the study dev file), the study dev file is used.
  * Otherwise, the source is accepted only if `outputs/predictions_dev_external2/<run_id>.csv` exists, its run id, split,
    source and seed columns match, its gold column equals the study dev labels, and its own-language dev Macro-F1 equals
    the re-run log (|Δ| ≤ 1e-6). That file then replaces the study dev file for Step 1 and for the single-source
    selection of that source and seed. This is disclosed in the report and in a T20 column.
* A missing or rejected file stops the analysis; there is no partial run.

## 2. Methods (frozen; no setting is changed or tuned)

* **Label-free PAME.** PAME v2, unchanged, as in `src/pame_v2.py` and the AR/DA/GR analysis.
  * Sources: S_t = all six study languages.
  * Step 1: BCTS transfer calibration of each source on the DEV sets of L \ {s}, with language- and class-balanced
    weights.
  * Step 2: uniform log-linear pool.
  * Step 3: anchor pibar = mean training positive rate of the six languages (0.4273); q = sigma(U + logit pibar); plug-in
    expected-Macro-F1 top-k* on the unlabelled test inputs.

  This configuration (candidate C0) was retained by the dev-only, pre-registered re-selection of the Step 3 operating
  point in `outputs/pame_v3/` (PREREG.md, FROZEN_CONFIG.json).
* **PAME inductive (pool).** Steps 1-2 on the 500 pool inputs (labels not read). k* is chosen by the plug-in rule on the
  pool, tau = midpoint of the k*-th and (k*+1)-th largest pool q, and each test item is classified by q ≥ tau.
* **Label-light mode E14.** As defined in `src/pame_v2_extra.py` (run_e14) and applied to AR/DA/GR:
  * The anchor is the positive rate of N labelled pool items (logit clipped at 1e-6). Everything else is as in
    label-free PAME (plug-in on the test inputs).
  * **Primary label-light setting: N = 50.** N = 25, 100 and 200 are also reported.
  * Draws: 20 draws without replacement per (N, seed) x 3 seeds. The same draws are used for every method and procedure.
* **Comparators (label-free; as in the AR/DA/GR analysis):**
  * TR zero-shot (file argmax, i.e. p ≥ 0.5).
  * Best label-free single source (highest mean dev Macro-F1 on L \ {s}, mean over seeds; no target information) at 0.5.
  * Best label-free single source + Steps 1+3 with PAME's anchor.
  * Naive ensemble (mean of the six raw posteriors ≥ 0.5).
  * Majority vote (≥ 4 of 6 sources at 0.5).
  * Prior-free naive ensemble + Step 3 (= A1).
  * A6 quota.
  * ORACLE best cut of U on the test labels (analysis only).
* **Like-for-like label-light versions (same draws):**
  * E14 for the naive ensemble (its prior-free version, U_pf = mean_s [logit p_s − logit pi_eff(s)]) and for the best
    single source + Step 1.
  * E8b for PAME, the naive ensemble (cut on the mean raw posterior) and the best single source + Step 1. E8b = the cut on
    the score that maximises Macro-F1 on the N labelled pool items, as in pame_v2_extra.
* **Anchor sensitivity** of PAME at fixed anchors 0.1, 0.15, 0.2, 0.3, 0.4 and 0.5 (analysis only).

## 3. Statistics

* Per target and seed, then mean ± sd over seeds: Macro-F1, AUROC, predicted and true positive rate, FPR, FNR.
* Label-light cells: mean and 2.5/97.5 percentiles over the 60 (draw x seed) values.
* Paired item bootstrap, B = 10000, with identical item resamples for all methods of a target. Step 3 is re-run inside
  every replicate:
  * Label-free methods: as in the AR/DA/GR analysis.
  * E14 methods: the plug-in k* is recomputed on the resampled test inputs, with each draw's anchor held fixed. The
    replicate value of a seed is the mean over its 20 draws, so inference is conditional on the drawn label sets; their
    variability is reported via the percentiles.
* Seeds are paired: seed k of every method uses the seed-k models. A seed x item two-level version is also reported.
* **Primary family (Holm, m = 8)**, on DE and PL:
  1. label-free PAME − TR zero-shot;
  2. label-free PAME − best label-free single source;
  3. E14-N50 PAME − naive ensemble (label-free, mean posterior ≥ 0.5);
  4. E14-N50 PAME − E14-N50 naive ensemble (prior-free).

  The decision uses the Holm-adjusted p of the item bootstrap with Step 3 re-run (two-sided sign test,
  (count + 1)/(B + 1)), at α = 0.05. Holm-adjusted seed x item p-values are reported alongside. A comparison that cannot
  be computed enters as p = 1.
* Mean over DE and PL: replicate-wise mean of the per-target replicates (stratified bootstrap) for every row and
  contrast.
* Random streams:
  * Item resamples: `default_rng([20261209, 31, idx, chunk])`.
  * Seed draws: `default_rng([20261209, 37, idx, m])`.
  * Label draws: `default_rng([20261209, 8, 100 + idx, N, seed])`.

  Here idx = 3 for DE and 4 for PL, continuing AR = 0, DA = 1, GR = 2.
* Labels: test labels are read only for scoring and the ORACLE row. Pool labels are read only by the label-light
  procedures (E14, E8b), as the label budget.
