# Prior-anchored multi-source ensembles for cross-lingual abusive language detection

Replication material for the article *Prior-anchored multi-source ensembles for cross-lingual abusive language detection with zero or few target labels* by Habibe Karayigit and Ali Akdagli.

The article proposes the **Prior-Anchored Multi-source Ensemble (PAME)**. PAME restores the operating point of abuse classifiers transferred to a new language and works in two modes:

- **PAME** needs no target labels.
- **PAME-L** sets its anchor from 50 labelled target items.

PAME has three steps:

1. **Transfer calibration.** Each source model is calibrated on the development data of the other languages.
2. **Log-linear pooling.** The calibrated scores are averaged in log-odds space.
3. **Prior-anchored cut.** The unlabelled target pool is cut at an anchor prevalence using a plug-in expected Macro-F1 rule.

The repository contains:

- all code;
- the split and few-shot identifiers;
- the gold labels without texts;
- the instance-level predictions of every run;
- every result table;
- the protocols with their SHA-256 values.

From these files, every number in the article can be rebuilt on a CPU.

## What is not included

| Not included | Reason | How to obtain it |
|---|---|---|
| Comment texts | Not redistributed | Download the corpora from their original providers (below) and place them under `data/processed/{LANG}.csv` with the columns `id,text,label`. Ids and splits are in `data/splits/`. |
| Fine-tuned model weights | Size | Not provided |

The texts are needed only in three cases:

- training the encoders (`src/train_encoder.py`, `run_all.py`);
- the descriptive corpus statistics (`src/build_tables.py`, `src/tokenizer_stats.py`);
- recomputing the exact-duplicate screen of the same-budget analysis.

For that screen, the flags computed from the texts are stored in `data/overlap_flags/`.

Corpora:

| Role | Corpora |
|---|---|
| Study languages | ATC (Turkish), BEEP! (Korean), LLM-jp Toxicity Dataset v1 (Japanese), RTP-LX Finnish, Hungarian Toxic Comments, OLID in the TweetEval release (English) |
| External tests | OffensEval 2020 Arabic, Danish and Greek (`strombergnlp/offenseval_2020`); GermEval 2018 (`philschmid/germeval18`); PolEval 2019 Task 6 with the expert labels of Ptaszynski et al. (2024); French portion of MLMA (Ousidhoum et al., 2019) |

## Layout

```
src/                      code (training, PAME, analyses, table builders)
run_*.py                  GPU job runners used for training and prediction
data/splits/              id,split per language; few-shot draws in data/splits/fewshot/
data/labels/              id,label per study language (no texts)
data/external/            id,label,lang,split of the external test sets (no texts)
data/overlap_flags/       exact-duplicate flags used by the same-budget analysis
outputs/predictions*/     instance-level predictions (run_id, id, gold, pred, prob_pos, seed, ...)
outputs/logs/             training logs (checkpoint selection scores)
outputs/file_times.csv    write times of the prediction files (used by the pairing check in src/pame.py)
outputs/pame/             per-item PAME outputs
outputs/dev_selection/    development-only re-selection: protocol, selection report, frozen configuration
outputs/tables/           every result table (CSV) and the generated reports (Markdown)
outputs/same_budget/      matched 50-label comparisons (pooled logistic, monotone pooled logistic, stacking)
outputs/french_mlma/      French MLMA held-out test: score arrays (no texts), results, provenance
protocols/                protocols and the frozen configuration, byte-identical to the hashed versions
```

## Environment

Python 3.12. The package versions are in `requirements.txt`. Every analysis runs on CPU; to force CPU, set `CUDA_VISIBLE_DEVICES` to an empty value. Training used one 16 GB GPU.

## Reproducing the results

Run the commands from the repository root. Each analysis writes to `outputs/tables/`, so copy the repository first if you want to compare the new files with the archived ones.

| Analysis | Command | Main outputs |
|---|---|---|
| Single-source, few-shot, joint and baseline tables (needs the texts) | `python src/build_tables.py` | `T4a`, `T4b`, `T10`–`T16` |
| PAME on the study languages | `python src/pame.py --boot 2000` | `T17_pame*.csv`, `PAME_REPORT.md` |
| Supplementary analyses E1–E14 | `python src/pame_supplementary.py --B 10000` | `T18_E*.csv`, `EXTRA_REPORT.md` |
| Development-only re-selection (19 operating-point rules) | `python src/pame_dev_selection.py` | `outputs/dev_selection/` |
| External test, Arabic, Danish and Greek | `python src/pame_external.py --ext ext1 --B 10000` | `T19_external*.csv` |
| Sealed external test, German and Polish | `python src/pame_external.py --ext ext2 --B 10000` | `T20_external2*.csv` |
| Robustness: model identity, regret, label budget, stress test, source weights | `python src/analyses_robustness.py --B 10000` | `T21_*.csv` |
| External-test diagnosis and mechanism | `python src/analyses_external_diagnosis.py --B 10000` | `T22_*.csv` |
| Greek label provenance and results without Greek | `python src/analyses_greek_sensitivity.py --B 10000` | `T23_*.csv` |
| Same-budget comparators (50 labels) | `cd src && python same_budget_comparators.py --pipeline .. --out ../outputs/same_budget` | `comparators_summary.csv`, `comparators_draws.csv` |
| French MLMA test | `cd src && python same_budget_comparators.py --pipeline .. --out ../outputs/french_mlma --fresh ../outputs/french_mlma/fr_scores.npz --fresh-only` | `outputs/french_mlma/comparators_summary.csv` |
| French reference points | `python src/french_reference_points.py . outputs/french_mlma/fr_scores.npz outputs/french_mlma/fr_reference_points.csv` | `fr_reference_points.csv` |
| Regret without Greek | `python src/regret_without_greek.py outputs/tables/T21_A3_regret.csv outputs/same_budget/regret_without_greek.csv` | `regret_without_greek.csv` |

The French score arrays were produced by `src/french_mlma_scores.py` from the 18 study models. Producing them again requires the models and the MLMA archive (SHA-256 `56db7efb1b64a2570f63d0cdb48d119c5e32eccff13f3c22bf17a4331956dc43`).

## Protocols and frozen configuration

The four files below are byte-identical to the versions whose SHA-256 values are given in the article:

| File | SHA-256 |
|---|---|
| `protocols/dev_only_reselection_protocol.md` | `1c26893e4fbbfc684fa63f2939320ce5a68fb31081f72fec0ea011abd5c2f98d` |
| `protocols/sealed_german_polish_protocol.md` | `bb93b2a2aaf17388ab3484ea3e60a348602d2d82aa6fd7ec2c379de5ed47ae87` |
| `protocols/frozen_pame_config.json` | `60ac875ea0061ebe0c186168119d8aa2abdcad682c9dd6bab4c06d3504a6945c` |
| `protocols/selection_script_as_frozen.py` | `e22a944ea6a11ebd2a3bf56f4d61145eb06182b3ff6be02f7131d50ec2bb1eaf` |

Check them with `sha256sum protocols/*`. The frozen selection script was run against the PAME module under its earlier file name. `src/pame_dev_selection.py` is the same script with only its import and path names updated to this layout.

## Citation

Please cite the article (see `CITATION.cff`) and the original corpora.

## Contact

Ali Akdagli (corresponding author), Department of Artificial Intelligence and Data Engineering, Mersin University, akdagli@mersin.edu.tr
