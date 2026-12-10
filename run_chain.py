"""Sequential GPU/CPU chain after run_external.py (the earlier run_rest/run_after chain stopped at run_all 195/198):
remaining run_all jobs -> translate-test -> frozen probes -> tokenizer stats -> fills -> PAME v2 -> tables -> extra
analyses. Every step is resumable, so the chain can simply be started again if it is interrupted."""
import os, subprocess, sys, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
OUT = HERE / "outputs"
LOG = OUT / "run_chain.log"


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def finished(path):
    return path.exists() and any(l.endswith(" ALL DONE") and "waiting" not in l
                                 for l in path.read_text(encoding="utf-8", errors="ignore").splitlines())


log("waiting for run_external ALL DONE")
while not finished(OUT / "run_external.log"):
    time.sleep(60)
for tag, cmd, env in [
    ("rest", ["run_rest.py", "run_all", "translate", "frozen_xlmr", "frozen_labse", "frozen_mpnet", "tokstats"], {}),
    ("loto_fill", ["run_extra.py", "--steps", "loto"], {}),
    ("run_all_fill", ["run_all.py"], {}),
    ("pame", ["src/pame.py"], {"CUDA_VISIBLE_DEVICES": ""}),
    ("build_tables", ["src/build_tables.py"], {"CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"}),
    ("pame_supplementary", ["src/pame_supplementary.py", "--B", "10000", "--bks", "1000"], {"CUDA_VISIBLE_DEVICES": ""}),
]:
    t0 = time.time()
    with open(OUT / f"chain_{tag}.stdout", "a", encoding="utf-8") as f:
        rc = subprocess.run([PY, *cmd], cwd=HERE, stdout=f, stderr=subprocess.STDOUT,
                            env={**os.environ, **env}).returncode
    log(f"step {tag} rc={rc} ({(time.time() - t0) / 60:.1f} min)")
log("ALL DONE")
