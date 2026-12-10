"""Post-chain GPU jobs (run after run_all.py and the post-processing chain have finished).

1. Fill the few-shot runs that failed in run_all.py (resumable run_all pass).
2. Development-set predictions for every single-source XLM-R-base model, so that PAME's calibration, weighting and
   any selection use DEV sets only (test sets are touched only for the final evaluation):
     - TR: the saved models are evaluated on every language's dev set (no retraining; test files untouched).
     - KO/JA/FI/HU/EN: retrained with the identical command as run_all.py plus --dev_preds (models were not saved);
       their earlier test files are kept in outputs/predictions_pre_retraining/ for reference.
3. Leave-target-out joint training (all five non-target languages concatenated), the multi-source training
   counterpart of PAME, for every target and seed.
Resumable: a step is skipped when its output file already exists.
"""
import argparse, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).parent
PY = sys.executable
OUT = ROOT / "outputs"
PRED, DEV, LOGS = OUT / "predictions", OUT / "predictions_dev", OUT / "logs"
BACK = OUT / "predictions_pre_retraining"
LOG = OUT / "run_extra.log"
SEEDS = [42, 123, 456]
LANGS = ["TR", "KO", "JA", "FI", "HU", "EN"]
XB = "FacebookAI/xlm-roberta-base"


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def run(tag, cmd, done_file):
    if done_file.exists():
        log(f"skip {tag}")
        return True
    t0 = time.time()
    r = subprocess.run([PY, *map(str, cmd)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    ok = r.returncode == 0 and done_file.exists()
    log(f"{tag} {'ok' if ok else 'FAILED rc=%s: %s' % (r.returncode, r.stderr[-800:])} ({(time.time() - t0) / 60:.1f} min)")
    return ok


ap = argparse.ArgumentParser()
ap.add_argument("--steps", nargs="+", default=["fill", "dev", "loto"], choices=["fill", "dev", "loto"])
STEPS = ap.parse_args().steps
log(f"start run_extra {STEPS}")
# 1. fill failed run_all jobs
if "fill" in STEPS:
    subprocess.run([PY, "run_all.py"], cwd=ROOT)
    log("run_all fill pass finished")

# 2a. TR: dev predictions from the saved models
for s in (SEEDS if "dev" in STEPS else []):
    rid = f"xlm-roberta-base__TR__single_source__s{s}__devpred"
    ok = run(rid, ["src/train_encoder.py", "--model", XB, "--init", f"outputs/models/xlm-roberta-base__TR__s{s}",
                   "--eval_only", "--run_id", rid, "--seed", s, "--dev_preds", "--skip_test_write"], DEV / f"{rid}.csv")
    if ok:
        (LOGS / f"{rid}.json").unlink(missing_ok=True)     # keep the training log of the TR model as the only TR log

# 2b. other single-source models: retrain with dev predictions
BACK.mkdir(parents=True, exist_ok=True)
for l in (["KO", "JA", "EN", "FI", "HU"] if "dev" in STEPS else []):
    for s in SEEDS:
        rid = f"xlm-roberta-base__{l}__single_source__s{s}"
        if not (DEV / f"{rid}.csv").exists():
            for src, dst in [(PRED / f"{rid}.csv", BACK / f"{rid}.csv"), (LOGS / f"{rid}.json", BACK / f"{rid}.json")]:
                if src.exists() and not dst.exists():
                    shutil.copy2(src, dst)
        run(rid, ["src/train_encoder.py", "--run_id", rid, "--model", XB, "--train", l, "--seed", s, "--dev_preds"],
            DEV / f"{rid}.csv")

# 3. leave-target-out joint training (all non-target languages)
for t in (["KO", "JA", "FI", "HU", "EN"] if "loto" in STEPS else []):
    src = [l for l in LANGS if l != t]
    for s in SEEDS:
        rid = f"xlm-roberta-base__{'+'.join(src)}__joint_full__s{s}"
        run(rid, ["src/train_encoder.py", "--run_id", rid, "--model", XB, "--train", *src, "--seed", s],
            PRED / f"{rid}.csv")
log(f"run_extra done {STEPS}")
