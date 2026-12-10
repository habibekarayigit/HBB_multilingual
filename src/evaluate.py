"""Metrics, confidence intervals, chance baselines and paired tests from the standard prediction files.

  python src/evaluate.py metrics                 # -> outputs/metrics/metrics_by_run.csv and metrics_summary.csv
  python src/evaluate.py chance                  # -> outputs/metrics/chance_baselines.csv (per test set)
  python src/evaluate.py compare RUN_A RUN_B --lang JA   # paired bootstrap on the same test items
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

from common import LANGS, EXTRA_LANGS, METRICS, PRED, load_split

B = 1000  # bootstrap resamples


def macro_f1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)


def scores(y, p, prob):
    y, p = np.asarray(y), np.asarray(p)
    tn = int(((y == 0) & (p == 0)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum()); tp = int(((y == 1) & (p == 1)).sum())
    out = {"n": len(y), "pos": int(y.sum()), "macro_f1": macro_f1(y, p),
           "f1_pos": f1_score(y, p, zero_division=0), "accuracy": accuracy_score(y, p),
           "macro_precision": precision_score(y, p, average="macro", zero_division=0),
           "macro_recall": recall_score(y, p, average="macro", zero_division=0),
           "fpr": fp / (fp + tn) if fp + tn else np.nan, "fnr": fn / (fn + tp) if fn + tp else np.nan,
           "tp": tp, "fp": fp, "tn": tn, "fn": fn}
    if prob is not None and len(np.unique(y)) == 2 and not np.isnan(prob).all():
        out["auroc"] = roc_auc_score(y, prob)
        out["pr_auc"] = average_precision_score(y, prob)
    return out


def boot_ci(y, p, rng):
    y, p = np.asarray(y), np.asarray(p)
    vals = [macro_f1(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))]
    return np.percentile(vals, [2.5, 97.5])


def metrics(_):
    rng = np.random.default_rng(12345)
    rows = []
    for f in sorted(PRED.glob("*.csv")):
        df = pd.read_csv(f, dtype={"id": str})
        for (run, lang), g in df.groupby(["run_id", "target_lang"]):
            prob = g["prob_pos"].to_numpy(dtype=float) if "prob_pos" in g else None
            s = scores(g["gold"], g["pred"], prob)
            lo, hi = boot_ci(g["gold"], g["pred"], rng)
            first = g.iloc[0]
            rows.append({"run_id": run, "model": first["model"], "condition": first["condition"],
                         "train_sources": first["train_sources"], "target_lang": lang, "seed": first["seed"],
                         "n_shot": first["n_shot"], "draw": first["draw"], **s, "macro_f1_ci_low": lo,
                         "macro_f1_ci_high": hi})
    m = pd.DataFrame(rows)
    METRICS.mkdir(parents=True, exist_ok=True)
    m.round(4).to_csv(METRICS / "metrics_by_run.csv", index=False)
    keys = ["model", "condition", "train_sources", "target_lang", "n_shot"]
    spec = {"runs": ("macro_f1", "size"), "macro_f1_mean": ("macro_f1", "mean"), "macro_f1_sd": ("macro_f1", "std"),
            "fpr_mean": ("fpr", "mean"), "fnr_mean": ("fnr", "mean")}
    if "auroc" in m:
        spec["auroc_mean"] = ("auroc", "mean")
    agg = m.groupby(keys).agg(**spec).reset_index()
    agg.round(4).to_csv(METRICS / "metrics_summary.csv", index=False)
    print(agg.round(3).to_string(index=False))


def chance(_):
    rows = []
    rng = np.random.default_rng(7)
    for lang in LANGS + EXTRA_LANGS:
        try:
            y = load_split(lang, "test")["label"].to_numpy()
        except FileNotFoundError:
            continue
        pi = y.mean()
        sims = [macro_f1(y, rng.integers(0, 2, len(y))) for _ in range(2000)]
        rows.append({"target_lang": lang, "n": len(y), "share_pos": round(pi, 4),
                     "random_uniform_macro_f1": round(float(np.mean(sims)), 4),
                     "all_negative_macro_f1": round(macro_f1(y, np.zeros_like(y)), 4),
                     "all_positive_macro_f1": round(macro_f1(y, np.ones_like(y)), 4)})
    out = pd.DataFrame(rows)
    METRICS.mkdir(parents=True, exist_ok=True)
    out.to_csv(METRICS / "chance_baselines.csv", index=False)
    print(out.to_string(index=False))


def compare(a):
    def get(run):
        for f in PRED.glob("*.csv"):
            df = pd.read_csv(f, dtype={"id": str})
            g = df[(df["run_id"] == run) & (df["target_lang"] == a.lang)]
            if len(g):
                return g.set_index("id")
        raise SystemExit(f"run {run} / {a.lang} not found")
    x, z = get(a.run_a), get(a.run_b)
    ids = x.index.intersection(z.index)
    y = x.loc[ids, "gold"].to_numpy(); pa = x.loc[ids, "pred"].to_numpy(); pb = z.loc[ids, "pred"].to_numpy()
    obs = macro_f1(y, pa) - macro_f1(y, pb)
    rng = np.random.default_rng(99)
    diffs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        diffs.append(macro_f1(y[i], pa[i]) - macro_f1(y[i], pb[i]))
    diffs = np.array(diffs)
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    print(f"{a.run_a} vs {a.run_b} on {a.lang} (n={len(y)}): diff={obs:+.4f}, "
          f"95% CI [{np.percentile(diffs, 2.5):+.4f}, {np.percentile(diffs, 97.5):+.4f}], two-sided p={p:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("metrics"); sub.add_parser("chance")
    c = sub.add_parser("compare"); c.add_argument("run_a"); c.add_argument("run_b"); c.add_argument("--lang", required=True)
    a = ap.parse_args()
    {"metrics": metrics, "chance": chance, "compare": compare}[a.cmd](a)
