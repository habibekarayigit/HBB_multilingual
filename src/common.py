"""Shared paths, data loading and the standard prediction-file schema used by every script."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"      # one CSV per language: id,text,label  (label: 1 = abusive/toxic/offensive, 0 = not)
SPLITS = DATA / "splits"
LABELS = DATA / "labels"            # id,label only (public copy; the texts come from the original providers)            # one CSV per language: id,split      (split: train/dev/test/pool)
FEWSHOT = SPLITS / "fewshot"        # few-shot draws: {LANG}_N{n}_d{k}.csv with column id
OUT = ROOT / "outputs"
PRED = OUT / "predictions"
METRICS = OUT / "metrics"
LOGS = OUT / "logs"
MODELS = OUT / "models"

LANGS = ["TR", "KO", "JA", "FI", "HU", "EN"]
EXTRA_LANGS = ["TR2", "DA", "EL", "AR"]   # OffensEval 2020 (TR2 = OffensEval Turkish, second Turkish source)

# Prediction files: one row per (example, run). Every training/eval script writes exactly these columns.
PRED_COLUMNS = ["run_id", "model", "condition", "train_sources", "target_lang", "split", "id",
                "gold", "pred", "prob_pos", "seed", "n_shot", "draw"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_lang(lang: str) -> pd.DataFrame:
    """Return id,text,label,split for one language (processed data joined with its split file)."""
    src = PROCESSED / f"{lang}.csv"
    if not src.exists():           # public copy: labels without texts
        src = LABELS / f"{lang}.csv"
    df = pd.read_csv(src, dtype={"id": str})
    sp = pd.read_csv(SPLITS / f"{lang}.csv", dtype={"id": str})
    df = df.merge(sp, on="id", how="inner")
    df["label"] = df["label"].astype(int)
    assert set(df["label"].unique()) <= {0, 1}, f"{lang}: labels must be 0/1"
    return df


def load_split(lang: str, split: str) -> pd.DataFrame:
    df = load_lang(lang)
    return df[df["split"] == split].reset_index(drop=True)


def load_fewshot(lang: str, n: int, draw: int) -> pd.DataFrame:
    ids = pd.read_csv(FEWSHOT / f"{lang}_N{n}_d{draw}.csv", dtype={"id": str})["id"]
    df = load_lang(lang)
    return df[df["id"].isin(set(ids))].reset_index(drop=True)


def write_predictions(rows: pd.DataFrame, run_id: str) -> Path:
    PRED.mkdir(parents=True, exist_ok=True)
    missing = [c for c in PRED_COLUMNS if c not in rows.columns]
    assert not missing, f"missing prediction columns: {missing}"
    path = PRED / f"{run_id}.csv"
    rows[PRED_COLUMNS].to_csv(path, index=False)
    return path


def write_log(obj: dict, run_id: str) -> Path:
    LOGS.mkdir(parents=True, exist_ok=True)
    path = LOGS / f"{run_id}.json"
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
