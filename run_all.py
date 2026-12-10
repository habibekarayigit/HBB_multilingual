"""Run the full encoder training in a fixed order; skips runs whose prediction file already exists (resumable)."""
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).parent
PY = sys.executable
PRED = ROOT / "outputs" / "predictions"
LOG = ROOT / "outputs" / "run_all.log"
SEEDS = [42, 123, 456]
XB = "FacebookAI/xlm-roberta-base"
jobs = []

def J(run_id, *args):
    jobs.append((run_id, ["src/train_encoder.py", "--run_id", run_id, *map(str, args)]))

# 1. XLM-R-base, Turkish source (saved for few-shot)
for s in SEEDS:
    J(f"xlm-roberta-base__TR__single_source__s{s}", "--model", XB, "--train", "TR", "--seed", s, "--save_model")
# 2. XLM-R-base single-source rows of the matrix and in-language references
for l in ["KO", "JA", "EN", "FI", "HU"]:
    for s in SEEDS:
        J(f"xlm-roberta-base__{l}__single_source__s{s}", "--model", XB, "--train", l, "--seed", s)
# 3. few-shot adaptation from the seed-matched Turkish model
for t, sizes in [("JA", [50, 100, 200]), ("KO", [50, 100, 200]), ("EN", [50, 100, 200]), ("FI", [50, 100, 200]), ("HU", [50, 100])]:
    for n in sizes:
        for s in SEEDS:
            for d in (1, 2, 3):
                J(f"xlm-roberta-base__TR+{t}{n}__fewshot_N{n}__s{s}__d{d}", "--model", XB,
                  "--init", f"outputs/models/xlm-roberta-base__TR__s{s}", "--fewshot", t, "--n_shot", n,
                  "--draw", d, "--seed", s, "--epochs", 5)
# 4. joint training: full concatenation and per-language quota floor(8000/K)
for mix in [["TR", "EN"], ["TR", "JA"], ["TR", "KO"], ["KO", "EN"], ["TR", "KO", "EN"], ["TR", "KO", "JA"]]:
    for s in SEEDS:
        J(f"xlm-roberta-base__{'+'.join(mix)}__joint_full__s{s}", "--model", XB, "--train", *mix, "--seed", s)
        J(f"xlm-roberta-base__{'+'.join(mix)}__joint_match8k__s{s}", "--model", XB, "--train", *mix, "--seed", s,
          "--size_match", 8000)
# 5. other encoders: Turkish source and Japanese in-language reference
for m, short, extra in [("google-bert/bert-base-multilingual-cased", "bert-base-multilingual-cased", []),
                        ("cis-lmu/glot500-base", "glot500-base", []),
                        ("FacebookAI/xlm-roberta-large", "xlm-roberta-large", ["--lr", "1e-5", "--bs", "8", "--grad_accum", "2"])]:
    for l in ["TR", "JA"]:
        for s in SEEDS:
            J(f"{short}__{l}__single_source__s{s}", "--model", m, "--train", l, "--seed", s, *extra)

def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")

log(f"start: {len(jobs)} jobs")
for i, (rid, cmd) in enumerate(jobs, 1):
    if (PRED / f"{rid}.csv").exists():
        log(f"[{i}/{len(jobs)}] skip {rid}")
        continue
    t0 = time.time()
    r = subprocess.run([PY, *cmd], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    status = "ok" if r.returncode == 0 and (PRED / f"{rid}.csv").exists() else f"FAILED rc={r.returncode}: {r.stderr[-800:]}"
    log(f"[{i}/{len(jobs)}] {rid} {status} ({(time.time() - t0) / 60:.1f} min)")
log("all done")
