"""Feature-transfer baselines on FULL test sets: frozen encoder features + logistic regression trained on the source.

  python src/frozen_probe.py --encoder xlm-roberta-base --kind hf          # frozen XLM-R (mean-pooled last layer)
  python src/frozen_probe.py --encoder sentence-transformers/LaBSE --kind st
  python src/frozen_probe.py --encoder sentence-transformers/paraphrase-multilingual-mpnet-base-v2 --kind st

This replaces the earlier frozen-encoder ablation (MLP head, lr 2e-5, 3 epochs), which underfits by design, and
evaluates all methods on the complete test sets instead of 200-item subsets.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from common import LANGS, load_split, set_seed, write_log, write_predictions


@torch.no_grad()
def embed_hf(name, texts, max_len, device, bs=64):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def embed_st(name, texts, max_len, device):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name, device=str(device))
    m.max_seq_length = max_len
    return m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--kind", choices=["hf", "st"], required=True)
    ap.add_argument("--source", default="TR")
    ap.add_argument("--eval", nargs="*", default=LANGS)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb = (lambda t: embed_hf(a.encoder, t, a.max_len, device)) if a.kind == "hf" else \
          (lambda t: embed_st(a.encoder, t, a.max_len, device))

    tr = load_split(a.source, "train")
    clf = LogisticRegression(C=a.C, max_iter=2000, class_weight="balanced", random_state=a.seed)
    clf.fit(emb(tr["text"].tolist()), tr["label"])
    short = a.encoder.split("/")[-1]
    run_id = f"frozen_{short}__{a.source}__probe__s{a.seed}"
    rows = []
    for lang in a.eval:
        try:
            te = load_split(lang, "test")
        except FileNotFoundError:
            continue
        p = clf.predict_proba(emb(te["text"].tolist()))[:, 1]
        rows.append(pd.DataFrame({"run_id": run_id, "model": f"frozen_{short}", "condition": "feature_probe",
                                  "train_sources": a.source, "target_lang": lang, "split": "test", "id": te["id"],
                                  "gold": te["label"], "pred": (p >= 0.5).astype(int), "prob_pos": np.round(p, 6),
                                  "seed": a.seed, "n_shot": 0, "draw": 0}))
    write_predictions(pd.concat(rows, ignore_index=True), run_id)
    write_log({"run_id": run_id, "args": vars(a), "n_train": len(tr)}, run_id)
    print("done", run_id)


if __name__ == "__main__":
    main()
