"""External validation of the frozen PAME configuration on languages never used in the study design
(OffensEval 2020 AR, DA, GR; data/external/ext_eval.csv from src/prepare_offenseval2020.py).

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
EXT = HERE.parent / "data" / "external" / "ext_eval.csv"
LOG = OUT / "run_external.log"
XB = "FacebookAI/xlm-roberta-base"


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


log("start")

for s in (42, 123, 456):
    for L in ("TR", "KO", "JA", "FI", "HU", "EN"):
        orig = f"xlm-roberta-base__{L}__single_source__s{s}"
        rid = orig + "__ext"
        if (OUT / "predictions_external" / f"{rid}.csv").exists():
            log(f"skip {rid}")
            continue
        if L == "TR":
            cmd = ["src/train_encoder.py", "--model", XB, "--init", f"outputs/models/xlm-roberta-base__TR__s{s}",
                   "--eval_only", "--eval", "TR", "--seed", s, "--run_id", rid, "--skip_test_write",
                   "--extra_eval", EXT]
        else:
            cmd = ["src/train_encoder.py", "--model", XB, "--train", L, "--seed", s, "--run_id", rid,
                   "--skip_test_write", "--extra_eval", EXT]
        t0 = time.time()
        r = subprocess.run([PY, *map(str, cmd)], cwd=HERE, capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        ok = r.returncode == 0 and (OUT / "predictions_external" / f"{rid}.csv").exists()
        same = ""
        if ok and L != "TR":
            a = json.loads((OUT / "logs" / f"{orig}.json").read_text(encoding="utf-8"))["best_dev_macro_f1"]
            b = json.loads((OUT / "logs" / f"{rid}.json").read_text(encoding="utf-8"))["best_dev_macro_f1"]
            same = f" dev_f1 orig={a:.6f} rerun={b:.6f} {'IDENTICAL' if abs(a - b) < 1e-9 else 'DIFFERENT'}"
        log(f"{rid} {'ok' if ok else 'FAILED rc=' + str(r.returncode) + ': ' + r.stderr[-600:]}"
            f" ({(time.time() - t0) / 60:.1f} min){same}")
log("ALL DONE")
