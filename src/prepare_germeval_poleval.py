"""SEALED second external set (fresh languages, not used in method development):
German GermEval 2018 (philschmid/germeval18; binary OFFENSE = 1, OTHER = 0) and Polish PolEval 2019 Task 6
(ptaszynski/PolishCyberbullyingDataset; GENERAL TAG 1 = harmful). Same cleaning as prepare_offenseval2020.py.
split 'test' = official test set; split 'pool' = 500 random training inputs (unlabelled pool / label budget)."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "fresh"
OUTF = ROOT / "data" / "external" / "ext2_eval.csv"
POOL_N, SEED = 500, 20261209
SPECS = {"DE": ("de", "text", lambda s: (s.astype(str) == "OFFENSE").astype(int)),
         "PL": ("pl", "TEXT", lambda s: s.astype(int))}
LABCOL = {"DE": "binary", "PL": "GENERAL TAG"}

rows, stats = [], []
for L, (c, tcol, lab) in SPECS.items():
    parts = {}
    for split in ("test", "train"):
        d = pd.read_parquet(SRC / f"{c}_{split}.parquet").dropna(subset=[tcol, LABCOL[L]]).copy()
        d["text"] = d[tcol].astype(str).str.strip()
        d["label"] = lab(d[LABCOL[L]])
        d["rid"] = range(len(d))
        parts[split] = d[d["text"] != ""].drop_duplicates("text")
    te, tr = parts["test"], parts["train"]
    tr = tr[~tr["text"].isin(set(te["text"]))]
    pool = tr.sample(n=min(POOL_N, len(tr)), random_state=SEED)
    for split, d in (("test", te), ("pool", pool)):
        rows.append(pd.DataFrame({"id": [f"{L}_{split}_{i}" for i in d["rid"]], "text": d["text"],
                                  "label": d["label"], "lang": L, "split": split}))
        stats.append((L, split, len(d), int(d["label"].sum()), round(float(d["label"].mean()), 4)))
pd.concat(rows, ignore_index=True).to_csv(OUTF, index=False)
for s in stats:
    print(*s)
print("->", OUTF)
