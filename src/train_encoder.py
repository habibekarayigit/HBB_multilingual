"""Fine-tune a multilingual encoder and write predictions (with probabilities) for every evaluation language.

Covers Blocks A, B, C, D, E with one script:
  monolingual / zero-shot / matrix:  --train TR             (select on TR dev, evaluate on all test sets)
  joint training:                    --train TR KO EN       (dev = concatenation of the sources' dev sets)
  size-matched joint training:       --train TR KO EN --size_match 8000
  few-shot (from a saved source model): --init outputs/models/<run> --fewshot HU --n_shot 50 --draw 1
  full FT on the HU adaptation pool: --train HU --train_split pool --dev_split pool_dev

Examples
  python src/train_encoder.py --model xlm-roberta-base --train TR --seed 42 --save_model
  python src/train_encoder.py --model xlm-roberta-base --init outputs/models/xlm-roberta-base__TR__s42 \
         --fewshot KO --n_shot 50 --draw 1 --seed 42 --epochs 5
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import LANGS, MODELS, OUT, PRED_COLUMNS, load_fewshot, load_split, set_seed, write_log, write_predictions


_CACHE = {}


def encode(tok, texts, max_len):
    """Tokenise once (fast tokenizer, batched) and cache by the content of the text list.
    (Keying by id(texts) was unsafe: a freed list's id can be reused by another evaluation set.)"""
    key = (id(tok), max_len, len(texts), hash(tuple(texts)))
    if key not in _CACHE:
        _CACHE[key] = tok(list(texts), truncation=True, max_length=max_len)["input_ids"]
    return _CACHE[key]


def batches(tok, texts, labels, bs, max_len, shuffle, seed):
    ids = encode(tok, texts, max_len)
    idx = np.arange(len(ids))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    pad = tok.pad_token_id
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        L = max(len(ids[k]) for k in j)
        x = np.full((len(j), L), pad, dtype=np.int64); m = np.zeros((len(j), L), dtype=np.int64)
        for r, k in enumerate(j):
            x[r, :len(ids[k])] = ids[k]; m[r, :len(ids[k])] = 1
        yield {"input_ids": torch.from_numpy(x), "attention_mask": torch.from_numpy(m)}, torch.tensor([labels[k] for k in j])


@torch.no_grad()
def predict(model, tok, df, bs, max_len, device):
    model.eval()
    probs = []
    texts = df["text"].astype(str).tolist()
    for enc, _ in batches(tok, texts, df["label"].tolist(), bs, max_len, False, 0):
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(**enc).logits.float()
        probs.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    p = np.concatenate(probs) if probs else np.array([])
    return p, (p >= 0.5).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", nargs="*", default=[], help="source languages")
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--dev_split", default="dev")
    ap.add_argument("--init", default=None, help="saved model dir to start from (few-shot)")
    ap.add_argument("--fewshot", default=None, help="target language for few-shot adaptation")
    ap.add_argument("--n_shot", type=int, default=0)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--size_match", type=int, default=0, help="subsample the joint training set to this total size")
    ap.add_argument("--eval", nargs="*", default=LANGS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--eval_only", action="store_true", help="only evaluate the model given by --init (e.g., on new languages)")
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--dev_preds", action="store_true",
                    help="also write predictions on every language's DEV set to outputs/predictions_dev/<run_id>.csv")
    ap.add_argument("--skip_test_write", action="store_true", help="do not (re)write the test prediction file")
    ap.add_argument("--extra_eval", default=None,
                    help="CSV (id,text,label,lang,split) of external data; predictions go to outputs/predictions_external/")
    ap.add_argument("--small_rule", type=int, default=2000,
                    help="if a non-few-shot training set is smaller than this: 10 epochs + class-weighted loss, best dev checkpoint")
    a = ap.parse_args()

    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    short = a.model.split("/")[-1]
    if a.eval_only and a.init:
        short = a.init.rstrip("/\\").replace("\\", "/").split("/")[-1].split("__")[0]

    if a.eval_only:
        assert a.init, "--eval_only needs --init <saved model dir>"
        sources = a.init.rstrip("/\\").split("__")[1]
        condition = "single_source" if "+" not in sources else "joint"
        train_df, dev_df = pd.DataFrame({"text": [], "label": []}), None
    elif a.fewshot:
        condition = f"fewshot_N{a.n_shot}"
        train_df = load_fewshot(a.fewshot, a.n_shot, a.draw)
        dev_df = None                      # no target dev in few-shot: fixed number of epochs, last checkpoint
        sources = (a.init.rstrip("/\\").split("__")[1] if a.init else "none") + f"+{a.fewshot}{a.n_shot}"
    else:
        parts = [load_split(l, a.train_split).assign(src=l) for l in a.train]
        train_df = pd.concat(parts, ignore_index=True)
        if a.size_match and len(train_df) > a.size_match:
            per = a.size_match // len(a.train)
            train_df = pd.concat([g.sample(min(per, len(g)), random_state=a.seed) for _, g in train_df.groupby("src")],
                                 ignore_index=True)
        dev_df = pd.concat([load_split(l, a.dev_split) for l in a.train], ignore_index=True)
        sources = "+".join(a.train)
        condition = "joint" if len(a.train) > 1 else "single_source"
        if a.size_match:
            condition += f"_sizematched{a.size_match}"

    run_id = a.run_id or "__".join([short, sources, condition, f"s{a.seed}"] + ([f"d{a.draw}"] if a.draw else [])
                                   + (["evalonly_" + "-".join(a.eval)] if a.eval_only else []))
    weights = None
    if not a.fewshot and not a.eval_only and len(train_df) < a.small_rule:
        a.epochs = max(a.epochs, 10)
        pos = float(train_df["label"].mean())
        weights = torch.tensor([0.5 / (1 - pos), 0.5 / pos], dtype=torch.float)
    tok = AutoTokenizer.from_pretrained(a.init or a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.init or a.model, num_labels=2,
                                                               ignore_mismatched_sizes=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = max(1, (len(train_df) // (a.bs * a.grad_accum) + 1) * a.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best, best_state, history = -1.0, None, []
    t0 = time.time()
    train_texts, train_labels = train_df["text"].astype(str).tolist(), train_df["label"].tolist()
    for ep in range(0 if a.eval_only else a.epochs):
        model.train()
        for i, (enc, y) in enumerate(batches(tok, train_texts, train_labels, a.bs, a.max_len, True, a.seed + ep)):
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(**enc).logits.float()
                loss = torch.nn.functional.cross_entropy(
                    logits, y.to(device), weight=None if weights is None else weights.to(device)) / a.grad_accum
            loss.backward()
            if (i + 1) % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        if dev_df is not None and len(dev_df):
            _, dp = predict(model, tok, dev_df, 64, a.max_len, device)
            f1 = f1_score(dev_df["label"], dp, average="macro")
            history.append({"epoch": ep + 1, "dev_macro_f1": round(float(f1), 4)})
            if f1 > best:
                best = f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)       # checkpoint selected on the SOURCE dev set only

    rows = []
    for lang in a.eval:
        try:
            te = load_split(lang, "test")
        except FileNotFoundError:
            continue
        p, yhat = predict(model, tok, te, 64, a.max_len, device)
        rows.append(pd.DataFrame({"run_id": run_id, "model": short, "condition": condition, "train_sources": sources,
                                  "target_lang": lang, "split": "test", "id": te["id"], "gold": te["label"],
                                  "pred": yhat, "prob_pos": np.round(p, 6), "seed": a.seed,
                                  "n_shot": a.n_shot, "draw": a.draw}))
    out = None if a.skip_test_write else write_predictions(pd.concat(rows, ignore_index=True), run_id)
    if a.dev_preds:
        drows = []
        for lang in a.eval:
            try:
                dv = load_split(lang, "dev")
            except FileNotFoundError:
                continue
            p, yhat = predict(model, tok, dv, 64, a.max_len, device)
            drows.append(pd.DataFrame({"run_id": run_id, "model": short, "condition": condition, "train_sources": sources,
                                       "target_lang": lang, "split": "dev", "id": dv["id"], "gold": dv["label"],
                                       "pred": yhat, "prob_pos": np.round(p, 6), "seed": a.seed,
                                       "n_shot": a.n_shot, "draw": a.draw}))
        dd = OUT / "predictions_dev"; dd.mkdir(parents=True, exist_ok=True)
        pd.concat(drows, ignore_index=True)[PRED_COLUMNS].to_csv(dd / f"{run_id}.csv", index=False)
    if a.extra_eval:
        ext = pd.read_csv(a.extra_eval, dtype={"id": str}, keep_default_na=False)
        p, yhat = predict(model, tok, ext, 64, a.max_len, device)
        ed = OUT / "predictions_external"; ed.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"run_id": run_id, "model": short, "condition": condition, "train_sources": sources,
                      "target_lang": ext["lang"], "split": ext["split"], "id": ext["id"], "gold": ext["label"],
                      "pred": yhat, "prob_pos": np.round(p, 6), "seed": a.seed, "n_shot": a.n_shot,
                      "draw": a.draw})[PRED_COLUMNS].to_csv(ed / f"{run_id}.csv", index=False)
    if a.save_model and not a.eval_only:
        d = MODELS / f"{short}__{'+'.join(a.train) or sources}__s{a.seed}"
        model.save_pretrained(d); tok.save_pretrained(d)
    write_log({"run_id": run_id, "args": vars(a), "n_train": len(train_df),
               "n_train_per_source": (train_df["src"].value_counts().to_dict() if "src" in train_df else {}),
               "class_weights": None if weights is None else [round(float(x), 4) for x in weights], "dev_history": history,
               "best_dev_macro_f1": best, "minutes": round((time.time() - t0) / 60, 2)}, run_id)
    print(f"done {run_id} -> {out}")


if __name__ == "__main__":
    main()
