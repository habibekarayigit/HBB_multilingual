"""Create or validate split files (data/splits/{LANG}.csv: id,split) and the few-shot draws.

Usage
  python src/make_splits.py check                       # report sizes/class balance of existing splits
  python src/make_splits.py stratified --lang KO --train 0.7 --dev 0.15 --seed 42
  python src/make_splits.py hungarian --pool 200 --seed 42   # HU: stratified adaptation pool + test (fixes the empty-pool problem)
  python src/make_splits.py official --lang DA --max_train 8000   # OffensEval: keep the official test set
  python src/make_splits.py fewshot --lang KO --sizes 50 100 200 --draws 3 --source train
  python src/make_splits.py fewshot --lang HU --sizes 50 100 --draws 3 --source pool

Existing splits from the original Colab runs should be reused whenever they are correct (copy their ids into
data/splits/{LANG}.csv). Only Hungarian needs a new split.
"""
import argparse

import pandas as pd
from sklearn.model_selection import train_test_split

from common import FEWSHOT, PROCESSED, SPLITS, load_lang


def _save(df, lang):
    SPLITS.mkdir(parents=True, exist_ok=True)
    df[["id", "split"]].to_csv(SPLITS / f"{lang}.csv", index=False)


def check(_):
    for f in sorted(SPLITS.glob("*.csv")):
        lang = f.stem
        df = load_lang(lang)
        print(f"\n{lang}: {len(df)} items")
        tab = df.groupby("split")["label"].agg(["count", "sum", "mean"]).rename(
            columns={"count": "n", "sum": "abusive", "mean": "share_abusive"})
        print(tab.round(3).to_string())
        if (tab["abusive"] == 0).any() or (tab["abusive"] == tab["n"]).any():
            print(f"  WARNING: {lang} has a split with only one class")


def stratified(a):
    df = pd.read_csv(PROCESSED / f"{a.lang}.csv", dtype={"id": str})
    tr, rest = train_test_split(df, train_size=a.train, stratify=df["label"], random_state=a.seed)
    dev_share = a.dev / (1 - a.train)
    dv, te = train_test_split(rest, train_size=dev_share, stratify=rest["label"], random_state=a.seed)
    out = pd.concat([tr.assign(split="train"), dv.assign(split="dev"), te.assign(split="test")])
    _save(out, a.lang)
    print(out.groupby("split")["label"].agg(["count", "mean"]))


def hungarian(a):
    df = pd.read_csv(PROCESSED / "HU.csv", dtype={"id": str})
    pool, test = train_test_split(df, train_size=a.pool, stratify=df["label"], random_state=a.seed)
    # inside the pool keep 20% as dev for full fine-tuning on the pool
    ptr, pdv = train_test_split(pool, test_size=0.2, stratify=pool["label"], random_state=a.seed)
    out = pd.concat([ptr.assign(split="pool"), pdv.assign(split="pool_dev"), test.assign(split="test")])
    _save(out, "HU")
    print(out.groupby("split")["label"].agg(["count", "sum", "mean"]))


def official(a):
    """Use an official test set (column official_split = train/test in data/processed/{LANG}.csv); dev = 10% of train."""
    df = pd.read_csv(PROCESSED / f"{a.lang}.csv", dtype={"id": str})
    tr = df[df["official_split"] == "train"]; te = df[df["official_split"] == "test"]
    if a.max_train and len(tr) > a.max_train:
        tr, _ = train_test_split(tr, train_size=a.max_train, stratify=tr["label"], random_state=a.seed)
    trn, dv = train_test_split(tr, test_size=0.1, stratify=tr["label"], random_state=a.seed)
    out = pd.concat([trn.assign(split="train"), dv.assign(split="dev"), te.assign(split="test")])
    _save(out, a.lang)
    print(out.groupby("split")["label"].agg(["count", "mean"]))


def fewshot(a):
    df = load_lang(a.lang)
    src = df[df["split"] == a.source]
    FEWSHOT.mkdir(parents=True, exist_ok=True)
    for n in a.sizes:
        if n > len(src):
            print(f"skip N={n}: only {len(src)} items in '{a.source}'")
            continue
        for k in range(1, a.draws + 1):
            if n == len(src):
                pick = src
            else:
                pick, _ = train_test_split(src, train_size=n, stratify=src["label"], random_state=1000 * k + n)
            pick[["id"]].to_csv(FEWSHOT / f"{a.lang}_N{n}_d{k}.csv", index=False)
            print(f"{a.lang} N={n} draw={k}: {int(pick['label'].sum())} abusive / {n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    s = sub.add_parser("stratified"); s.add_argument("--lang", required=True)
    s.add_argument("--train", type=float, default=0.7); s.add_argument("--dev", type=float, default=0.15)
    s.add_argument("--seed", type=int, default=42)
    h = sub.add_parser("hungarian"); h.add_argument("--pool", type=int, default=200); h.add_argument("--seed", type=int, default=42)
    o = sub.add_parser("official"); o.add_argument("--lang", required=True)
    o.add_argument("--max_train", type=int, default=8000); o.add_argument("--seed", type=int, default=42)
    f = sub.add_parser("fewshot"); f.add_argument("--lang", required=True)
    f.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200]); f.add_argument("--draws", type=int, default=3)
    f.add_argument("--source", default="train")
    a = ap.parse_args()
    {"check": check, "stratified": stratified, "hungarian": hungarian, "official": official, "fewshot": fewshot}[a.cmd](a)
