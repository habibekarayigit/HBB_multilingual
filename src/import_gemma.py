"""Reuse Habibe's Gemma 3 12B (prompt T2) test predictions on the corrected test sets (same items, filtered by id)."""
import pandas as pd

from common import ROOT, load_split, write_predictions

H = ROOT / "gemma_predictions"
rows = []
for lang in ["TR", "KO", "JA", "FI", "HU", "EN"]:
    g = pd.read_csv(H / f"gemma3-12b__none__zeroshot_T2__s0__{lang}.csv", dtype={"id": str})
    te = load_split(lang, "test")[["id", "label"]]
    m = te.merge(g, on="id", how="left")
    assert m["prob_1"].notna().all(), f"{lang}: missing Gemma predictions"
    assert (m["label"] == m["y_true"]).all(), f"{lang}: label mismatch"
    rows.append(pd.DataFrame({"run_id": "gemma-3-12b__prompt_T2__zeroshot", "model": "gemma-3-12b-it", "condition": "llm_zeroshot_prompt",
                              "train_sources": "none", "target_lang": lang, "split": "test", "id": m["id"], "gold": m["label"],
                              "pred": m["y_pred"].astype(int), "prob_pos": m["prob_1"], "seed": 0, "n_shot": 0, "draw": 0}))
    print(lang, len(m))
write_predictions(pd.concat(rows, ignore_index=True), "gemma-3-12b__prompt_T2__zeroshot")
