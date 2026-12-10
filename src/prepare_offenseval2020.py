"""Build the external validation set (languages never used in the study design): OffensEval 2020 Arabic, Danish
and Greek, sub-task A (NOT = 0, OFF = 1), from the HuggingFace parquet conversion of strombergnlp/offenseval_2020.

split = 'test'  : official test set (scored)
split = 'pool'  : 500 random training inputs per language, used only as an UNLABELLED pool for the inductive
                  PAME variant (labels are kept in the file for completeness but are never read by PAME).
Cleaning: strip whitespace, drop empty texts and exact duplicate texts within each split, drop pool items whose
text also occurs in the test set."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "offenseval2020"
OUTF = ROOT / "data" / "external" / "ext_eval.csv"
LANG = {"ar": "AR", "da": "DA", "gr": "GR"}
POOL_N, SEED = 500, 20261209

rows, stats = [], []
for c, L in LANG.items():
    te = pd.read_parquet(SRC / f"{c}_test.parquet")
    tr = pd.read_parquet(SRC / f"{c}_train.parquet")
    te, tr = te.dropna(subset=["subtask_a"]).copy(), tr.dropna(subset=["subtask_a"]).copy()
    for d in (te, tr):
        d["text"] = d["text"].astype(str).str.strip()
        d["label"] = d["subtask_a"].astype(int)
    te = te[te["text"] != ""].drop_duplicates("text")
    tr = tr[(tr["text"] != "") & ~tr["text"].isin(set(te["text"]))].drop_duplicates("text")
    pool = tr.sample(n=min(POOL_N, len(tr)), random_state=SEED)
    for split, d in (("test", te), ("pool", pool)):
        rows.append(pd.DataFrame({"id": [f"{L}_{split}_{i}" for i in d["id"].astype(str)], "text": d["text"],
                                  "label": d["label"], "lang": L, "split": split}))
        stats.append((L, split, len(d), int(d["label"].sum()), round(float(d["label"].mean()), 4)))

pd.concat(rows, ignore_index=True).to_csv(OUTF, index=False)
for s in stats:
    print(*s)
print("->", OUTF)
