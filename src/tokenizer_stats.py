"""Tokenisation statistics per language and model (the mechanism behind the morphology hypothesis).

  python src/tokenizer_stats.py --models bert-base-multilingual-cased xlm-roberta-base cis-lmu/glot500-base

Writes outputs/metrics/tokenizer_stats.csv with, per (model, language, test set):
  tokens_per_word        subword tokens per whitespace word (not meaningful for Japanese: no spaces)
  share_words_split      share of whitespace words split into >= 2 subwords
  tokens_per_100_chars   comparable across all languages, including Japanese
  truncation_rate        share of texts longer than max_len tokens (128 in the experiments)
  unk_rate               share of unknown tokens
"""
import argparse

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from common import LANGS, METRICS, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--langs", nargs="*", default=LANGS)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    rows = []
    for name in a.models:
        tok = AutoTokenizer.from_pretrained(name)
        for lang in a.langs:
            try:
                texts = load_split(lang, a.split)["text"].astype(str).tolist()
            except FileNotFoundError:
                continue
            n_tok, n_words, n_split, n_chars, n_unk, n_trunc = 0, 0, 0, 0, 0, 0
            for t in texts:
                ids = tok(t, add_special_tokens=True)["input_ids"]
                n_trunc += len(ids) > a.max_len
                body = tok(t, add_special_tokens=False)["input_ids"]
                n_tok += len(body); n_chars += len(t)
                n_unk += sum(1 for i in body if i == tok.unk_token_id)
                for w in t.split():
                    k = len(tok(w, add_special_tokens=False)["input_ids"])
                    n_words += 1; n_split += k >= 2
            rows.append({"model": name.split("/")[-1], "lang": lang, "texts": len(texts),
                         "tokens_per_word": n_tok / max(n_words, 1), "share_words_split": n_split / max(n_words, 1),
                         "tokens_per_100_chars": 100 * n_tok / max(n_chars, 1),
                         "truncation_rate": n_trunc / max(len(texts), 1), "unk_rate": n_unk / max(n_tok, 1)})
    out = pd.DataFrame(rows)
    METRICS.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(METRICS / "tokenizer_stats.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
