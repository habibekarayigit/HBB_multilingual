"""Translate-test baseline: NLLB-200 (distilled 600M) translates each target test set into Turkish (beam 4, inputs
truncated to 128 tokens); the saved Turkish XLM-R-base models (3 seeds) classify the translations.
Writes outputs/translations/{L}.csv and outputs/predictions/translate_test__TR__s{seed}.csv."""
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

from common import OUT, load_split, write_predictions

CODES = {"KO": "kor_Hang", "JA": "jpn_Jpan", "FI": "fin_Latn", "HU": "hun_Latn", "EN": "eng_Latn"}
dev = torch.device("cuda")
TDIR = OUT / "translations"; TDIR.mkdir(parents=True, exist_ok=True)

name = "facebook/nllb-200-distilled-600M"
tok = AutoTokenizer.from_pretrained(name)
mt = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.bfloat16).to(dev).eval()
tgt_id = tok.convert_tokens_to_ids("tur_Latn")
for lang, code in CODES.items():
    f = TDIR / f"{lang}.csv"
    if f.exists():
        continue
    te = load_split(lang, "test")
    tok.src_lang = code
    outs = []
    for i in range(0, len(te), 32):
        enc = tok(te["text"].astype(str).tolist()[i:i + 32], return_tensors="pt", padding=True, truncation=True,
                  max_length=128).to(dev)
        with torch.no_grad():
            gen = mt.generate(**enc, forced_bos_token_id=tgt_id, num_beams=4, max_length=128)
        outs += tok.batch_decode(gen, skip_special_tokens=True)
    pd.DataFrame({"id": te["id"], "translation_tr": outs}).to_csv(f, index=False)
    print("translated", lang, len(outs), flush=True)
del mt; torch.cuda.empty_cache()

for seed in (42, 123, 456):
    mdir = OUT / "models" / f"xlm-roberta-base__TR__s{seed}"
    ctok = AutoTokenizer.from_pretrained(mdir)
    clf = AutoModelForSequenceClassification.from_pretrained(mdir).to(dev).eval()
    rows = []
    for lang in CODES:
        te = load_split(lang, "test").merge(pd.read_csv(TDIR / f"{lang}.csv", dtype={"id": str}), on="id")
        probs = []
        for i in range(0, len(te), 64):
            enc = ctok(te["translation_tr"].astype(str).tolist()[i:i + 64], truncation=True, max_length=128,
                       padding=True, return_tensors="pt").to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                probs.append(torch.softmax(clf(**enc).logits.float(), -1)[:, 1].cpu().numpy())
        p = np.concatenate(probs)
        rows.append(pd.DataFrame({"run_id": f"translate_test__TR__s{seed}", "model": "nllb600m+xlm-roberta-base",
                                  "condition": "translate_test", "train_sources": "TR", "target_lang": lang,
                                  "split": "test", "id": te["id"], "gold": te["label"], "pred": (p >= 0.5).astype(int),
                                  "prob_pos": np.round(p, 6), "seed": seed, "n_shot": 0, "draw": 0}))
    write_predictions(pd.concat(rows, ignore_index=True), f"translate_test__TR__s{seed}")
    print("classified seed", seed, flush=True)
