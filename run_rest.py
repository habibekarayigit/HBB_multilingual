"""Finish all remaining GPU work in one detached process:
dev predictions -> leave-target-out joint -> remaining run_all jobs -> translate-test, frozen probes, tokenizer stats."""
import subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).parent; PY = sys.executable; LOG = ROOT / "outputs" / "run_rest.log"
def log(m):
    with open(LOG, "a", encoding="utf-8") as f: f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n")
STEPS = [
    ("dev", ["run_extra.py", "--steps", "dev"], "run_extra_dev.stdout"),
    ("loto", ["run_extra.py", "--steps", "loto"], "run_extra_loto.stdout"),
    ("run_all", ["run_all.py"], "run_all2.stdout"),
    ("translate", ["src/translate_test.py"], "post_translate.log"),
    ("frozen_xlmr", ["src/frozen_probe.py", "--encoder", "FacebookAI/xlm-roberta-base", "--kind", "hf"], "post_frozen1.log"),
    ("frozen_labse", ["src/frozen_probe.py", "--encoder", "sentence-transformers/LaBSE", "--kind", "st"], "post_frozen2.log"),
    ("frozen_mpnet", ["src/frozen_probe.py", "--encoder", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
                      "--kind", "st", "--max_len", "128"], "post_frozen3.log"),
    ("tokstats", ["src/tokenizer_stats.py", "--models", "google-bert/bert-base-multilingual-cased",
                  "FacebookAI/xlm-roberta-base", "cis-lmu/glot500-base"], "post_tok.log"),
]
only = sys.argv[1:]
log(f"start {only or 'all'}")
for name, cmd, out in STEPS:
    if only and name not in only: continue
    t0 = time.time()
    with open(ROOT / "outputs" / out, "a", encoding="utf-8") as f:
        rc = subprocess.run([PY, *cmd], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    log(f"step {name} rc={rc} ({(time.time() - t0) / 60:.1f} min)")
log("ALL DONE")
