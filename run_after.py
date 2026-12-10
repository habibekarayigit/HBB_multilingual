"""Wait for run_rest.py to finish, then re-run the resumable steps to fill any failed runs
(e.g. the LOTO HU-target seed 123 that hit a CUDA error), then rebuild PAME v2 and the tables."""
import subprocess, sys, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
LOG = HERE / "outputs" / "run_after.log"


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def step(tag, cmd):
    t0 = time.time()
    r = subprocess.run([PY, *map(str, cmd)], cwd=HERE)
    log(f"step {tag} rc={r.returncode} ({(time.time() - t0) / 60:.1f} min)")


log("waiting for run_rest ALL DONE")
rest = HERE / "outputs" / "run_rest.log"
while "ALL DONE" not in rest.read_text(encoding="utf-8", errors="ignore"):
    time.sleep(60)
log("run_rest finished")
step("loto_fill", ["run_extra.py", "--steps", "loto"])
step("run_all_fill", ["run_all.py"])
step("pame", ["src/pame.py"])
step("build_tables", ["src/build_tables.py"])
log("ALL DONE")
