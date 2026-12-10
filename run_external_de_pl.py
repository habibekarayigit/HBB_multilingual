"""SEALED second external set (DE GermEval 2018, PL PolEval 2019; data/external/ext2_eval.csv from
src/prepare_germeval_poleval.py). Runs after run_chain.py. Retrained models are saved (outputs/models/) and also write
DEV predictions, which are moved to outputs/predictions_dev_external2/ so that pame never sees them.

Produces predictions of the 18 single-source XLM-R-base models on
the external file: TR models by inference from the saved checkpoints; KO/JA/FI/HU/EN models by a deterministic
re-run of their original training command (same arguments and seed) with --skip_test_write. The re-run's
best_dev_macro_f1 is compared with the original log to confirm that the same model was obtained.
Resumable: a run is skipped when its external prediction file exists."""
import json, subprocess, sys, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
OUT = HERE / "outputs"
EXT = HERE.parent / "data" / "external" / "ext2_eval.csv"
LOG = OUT / "run_external_de_pl.log"
XB = "FacebookAI/xlm-roberta-base"


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


log("waiting for run_chain ALL DONE")
chain = OUT / "run_chain.log"
while not chain.exists() or not any(l.endswith(" ALL DONE") and "waiting" not in l
                                     for l in chain.read_text(encoding="utf-8", errors="ignore").splitlines()):
    time.sleep(60)
log("start")
DEVX = OUT / "predictions_dev_external2"; DEVX.mkdir(parents=True, exist_ok=True)

for s in (42, 123, 456):
    for L in ("TR", "KO", "JA", "FI", "HU", "EN"):
        orig = f"xlm-roberta-base__{L}__single_source__s{s}"
        rid = orig + "__ext2"
        if (OUT / "predictions_external" / f"{rid}.csv").exists():
            log(f"skip {rid}")
            continue
        if L == "TR":
            cmd = ["src/train_encoder.py", "--model", XB, "--init", f"outputs/models/xlm-roberta-base__TR__s{s}",
                   "--eval_only", "--eval", "TR", "--seed", s, "--run_id", rid, "--skip_test_write",
                   "--extra_eval", EXT]
        else:
            cmd = ["src/train_encoder.py", "--model", XB, "--train", L, "--seed", s, "--run_id", rid,
                   "--skip_test_write", "--extra_eval", EXT, "--save_model", "--dev_preds"]
        t0 = time.time()
        r = subprocess.run([PY, *map(str, cmd)], cwd=HERE, capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        if (OUT / "predictions_dev" / f"{rid}.csv").exists():
            (OUT / "predictions_dev" / f"{rid}.csv").replace(DEVX / f"{rid}.csv")
        ok = r.returncode == 0 and (OUT / "predictions_external" / f"{rid}.csv").exists()
        same = ""
        if ok and L != "TR":
            a = json.loads((OUT / "logs" / f"{orig}.json").read_text(encoding="utf-8"))["best_dev_macro_f1"]
            b = json.loads((OUT / "logs" / f"{rid}.json").read_text(encoding="utf-8"))["best_dev_macro_f1"]
            same = f" dev_f1 orig={a:.6f} rerun={b:.6f} {'IDENTICAL' if abs(a - b) < 1e-9 else 'DIFFERENT'}"
        log(f"{rid} {'ok' if ok else 'FAILED rc=' + str(r.returncode) + ': ' + r.stderr[-600:]}"
            f" ({(time.time() - t0) / 60:.1f} min){same}")
log("ALL DONE")
