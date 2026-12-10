# PAME v3: pre-registration of the label-free operating-point selection (Step 3)

Written: 2026-12-09 22:06 (+03:00), before any candidate was evaluated. No selection result has been computed when this
file was written. The file is not edited after the selection run starts; any forced change is appended below under a
heading "DEVIATIONS" with date-time and reason.

Code: `src/pame_v3_select.py` (new file; `pame_v2.py`, `pame_v2_extra.py`, `pame_external.py` are not modified; the
helpers `fit_bcts`, `logit`, `plugin_decision`, `quantile_decision`, `em_prior_U`, `mf1` are imported from `pame_v2.py`
unchanged). Outputs: `outputs/pame_v3/`. CPU only.

## 1. Data used (development data only)

* DEV predictions of the 18 single-source XLM-R-base models (6 source languages x seeds 42/123/456) on the DEV sets of
  the six study languages L = {TR, KO, JA, FI, HU, EN}: `outputs/predictions_dev/*.csv` (rows with split == "dev" only;
  TR files carry the run-id suffix `__devpred`; the seed is taken from the run id).
* DEV labels of the six study languages (the `gold` column of the dev prediction files).
* Training positive rates of the six languages (from `data/splits` + `data/processed`, rows of split == "train" only;
  other rows are discarded at read time) and the effective training prior of each model (training log
  `outputs/logs/<run_id>.json`, `class_weights`; used by C8 = A1 only).
* Never read: study TEST labels or TEST predictions (`outputs/predictions/`), `outputs/predictions_external/`,
  `outputs/predictions_dev_external*/`, `data/external/`, `outputs/tables/T19_*`, `EXTERNAL_REPORT.md`, external training
  logs (`*__ext.json`). All file opens go through a path guard that raises on these patterns (asserted).

## 2. Fixed Steps 1-2 (unchanged from PAME v2)

For a set A of labelled languages available as sources (the target is not in A): for each source s in A,
u_s = a_s z_s + b_s (BCTS, class- and language-balanced cross-entropy on the DEV predictions of s on A \ {s});
U = mean_{s in A} u_s (uniform log-linear pool). pibar_A = mean training positive rate of the languages in A.

**Transfer reference scores (used by the estimators C2-C5).** For every reference language m in A, the pooled score that
m would receive as a target: U^(-m) = mean_{s in A \ {m}} u_s^(m), with u_s^(m) calibrated on the DEV sets of
A \ {m, s}, evaluated on m's DEV inputs. Class-conditional statistics are computed per reference language from m's DEV
labels and then averaged with equal weight per language (language-balanced). The target is never in A, so neither the
target's inputs nor its labels enter any reference statistic.

## 3. Candidates for Step 3 (q = sigma(U + logit(anchor)) unless stated)

Estimators of the target prevalence (all use only the unlabelled target pool U and the transfer references):

* **ACC** (adjusted classify-and-count, rule U >= 0): rate = share of pool items with U >= 0; TPR, FPR = language-
  balanced means over m of P(U^(-m) >= 0 | y = 1) and P(U^(-m) >= 0 | y = 0); pi_hat = clip((rate - FPR)/(TPR - FPR),
  0.02, 0.98); if TPR - FPR < 0.05, pi_hat = clip(rate, 0.02, 0.98).
* **PACC** (probabilistic ACC): mean of sigma(U) on the pool; m1, m0 = language-balanced class-conditional means of
  sigma(U^(-m)); pi_hat = clip((mean - m0)/(m1 - m0), 0.02, 0.98); same fallback (m1 - m0 < 0.05 -> clip(mean)).
* **HDy** (Gonzalez-Castro, Alaiz-Rodriguez & Alegre 2013): equal-width bins of sigma(U) on [0, 1]; reference class-
  conditional histograms = language-balanced average of the per-language normalised histograms of sigma(U^(-m));
  pi_hat(b) = argmin over the grid pi in {0, 0.001, ..., 1} of the Hellinger distance between the pool histogram and
  pi F1 + (1 - pi) F0; pi_hat = median over b in {10, 20, ..., 110} bins; then clip to [0.02, 0.98].
* **MS** (median sweep, Forman 2008, MS2 rule): thresholds theta in {-4.0, -3.9, ..., 4.0} on the U scale; for each theta
  the ACC estimate (rate(U >= theta) - FPR(theta))/(TPR(theta) - FPR(theta)) with language-balanced TPR/FPR of the
  references; keep thresholds with TPR - FPR >= 0.25 (if none, keep all with TPR - FPR > 0); pi_hat = median of the
  unclipped estimates, then clip to [0.02, 0.98]. (If no threshold has TPR - FPR > 0: pi_hat = pibar_A.)
* **EM** (added reference candidate, = ablation A7b of PAME v2): ML-EM prior of Saerens et al. (2002) on U
  (`pame_v2.em_prior_U`, bounds [0.05, 0.95]).

Candidate list (ids are the ones used in all tables):

| id | family | anchor | decision |
|---|---|---|---|
| C0 | PAME v2 | pibar_A | plug-in top-k* |
| C1_0.2, C1_0.3, C1_0.5 | fixed anchor | 0.2 / 0.3 / 0.5 | plug-in |
| C8 | PAME v2 A1 (prior-free) | pibar_A, with u_s = z_s - logit(pi_eff,s) (no calibration) | plug-in |
| C2 | transfer ACC | pi_hat_ACC | plug-in |
| C3 | transfer PACC | pi_hat_PACC | plug-in |
| C5 | median sweep | pi_hat_MS | plug-in |
| C4 | HDy | pi_hat_HDy | plug-in |
| C6_ACC, C6_PACC, C6_MS, C6_HDy | shrinkage | sigma(0.5 logit pibar_A + 0.5 logit pi_hat_k) | plug-in |
| C7_PIBAR | quota (= A6, added) | top round(pibar_A n) by U | quota |
| C7_ACC, C7_PACC, C7_MS, C7_HDy | quota | top round(pi_hat_k n) by U | quota |
| C9_EM | EM prior (= A7b, added) | pi_hat_EM | plug-in |

Plug-in rule = `pame_v2.plugin_decision` (smallest maximiser of expected Macro-F1). Quota rule =
`pame_v2.quantile_decision` (round half up, stable order).

## 4. Evaluation protocol (nested, development data only)

**Global (selection for new languages).** For every pseudo-target l in L: A = L \ {l} (five sources, Step-1
calibration sets L \ {l, s}; transfer references m in L \ {l} with sources L \ {l, m} calibrated on L \ {l, m, s}).
Pseudo-target pools: l's DEV items resampled with replacement to n_pool = 200 at each prevalence
p in {0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80}, stratified (round(p n) items drawn with replacement from l's DEV
positives, the rest from its DEV negatives, random order), R = 50 resamples per p. The resample indices depend only on
(l, p, r) (numpy default_rng seeded with 20261209 + 1000 * index(l) + 100 * index(p)) and are shared by all candidates
and all three model seeds. For every seed (42, 123, 456: that seed's 18 models), every resample and every candidate:
transductive Macro-F1 on the resampled pool (labels used only for scoring), predicted positive rate, and, for candidates
with an estimator, |pi_hat - p_true| with p_true = round(p n)/n (for C0/C1/C8 the anchor plays the role of pi_hat).
l's DEV labels are used only to build and score the pseudo-target pools; they never enter calibration, pooling or the
reference statistics for l.

**Per-target nested (for later study-target reporting).** For each study target t: pseudo-targets l in L \ {t},
A = L \ {t, l} (four sources, calibration sets L \ {t, l, s}; references m in L \ {t, l} with sources L \ {t, l, m}
calibrated on L \ {t, l, m, s}); same pools, R, p grid and seeds. Target t's DEV data are never used for t's selection.

## 5. Selection criterion and tie rule (pre-registered)

Criterion: mean Macro-F1 averaged uniformly over the 7 prevalence levels, the pseudo-targets and the 3 seeds (each cell
= mean over its R = 50 resamples). Global selection: 6 pseudo-targets; per-target selection: 5 pseudo-targets.

Tie rule: every candidate within 0.005 of the best criterion value is tied with the best; among the tied candidates the
simplest is selected, in the order C0 < C1 < C8 < C2 < C3 < C5 < C4 < C6 < C7 < C9; within a family:
C1_0.2 < C1_0.3 < C1_0.5; C6/C7 members in estimator order ACC < PACC < MS < HDy, with C7_PIBAR first in C7.

The globally selected candidate is frozen in `FROZEN_CONFIG.json` (id, all parameters, criterion value, time stamp,
SHA-256 of `src/pame_v3_select.py`). `apply_config(config, source_test_scores, dev_store)` applies it to any new target
pool. Reported in `SELECTION_REPORT.md`: Macro-F1 by candidate x prevalence, prevalence MAE by candidate x prevalence,
predicted-positive-rate error, worst case (minimum over pseudo-targets) per prevalence, per-pseudo-target means and the
per-target nested selections.

## 6. Sanity checks (run before the selection)

* Steps 1-2 and C0/C8 reproduce `pame_v2.run_variant` (variants main / A1) exactly when the pseudo-target's full DEV
  set is the pool (U max abs difference < 1e-9, identical predictions) for all 6 pseudo-targets x 3 seeds.
* Path guard: every file opened by `pame_v3_select.py` passes `_guard_path`; the script greps its own source for the
  forbidden path fragments outside the guard definition.
