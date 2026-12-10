"""PAME v2: Prior-Adapted Multi-source Ensemble, pre-declared fixed method (no variant search, no tuning on test labels).

For a target language t with sources S_t = L \\ {t} (single-source XLM-R-base models, seed k):

  Step 1  transfer calibration (DEV only)   u_s = a_s z_s + b_s, a_s > 0, bias-corrected temperature scaling fitted by
          class- and language-balanced cross-entropy on the DEV predictions of model s on C_{s,t} = L \\ {t, s};
  Step 2  pooling                           U(x) = mean_{s in S_t} u_s(x)  (uniform log-linear pool);
  Step 3  operating point on the unlabelled target test inputs: pi_bar_t = mean_{l in S_t} training positive rate of l,
          q(x) = sigmoid(U(x) + logit pi_bar_t), plug-in expected-Macro-F1 rule (top-k* by q).

Target labels (test or dev) are read only by the final evaluation (evaluate_* functions). Steps 1-3 live in
`run_variant` and the functions it calls; they read labels only of languages != t (asserted).

Ablations A1-A9 change one component at a time (A7/A7b: prior and decision as specified); ORACLE rows use target labels
and are analysis-only.

Inputs
  outputs/predictions/*.csv          test predictions (pipeline schema)
  outputs/predictions_dev/*.csv      dev predictions written by run_extra.py (paired per run with the test file)
  outputs/logs/<run_id>.json         class_weights -> effective training prior (0.5 if class-weighted)
Outputs (real mode)
  outputs/pame/PAME__LOTO__<condition>__s<seed>.csv   per-item predictions, pipeline schema
  outputs/pame/pame_details.json                    calibration maps, weights, selections, priors
  outputs/tables/T17_pame.csv, T17_pame_ablation.csv, T17_pame_paired.csv, PAME_REPORT.md
Dry run (--dry_run_test_as_dev): TEST predictions are substituted for the missing DEV predictions only to exercise the
code paths; everything is written to --dry_out (never to outputs/) and marked DRY RUN. The numbers are not results.

Real mode writes the final tables only when all 6 targets x 3 seeds main cells and the required comparator runs
exist; otherwise it exits with code 2 and creates nothing, unless --allow_partial is given (files then prefixed
PARTIAL_ and flagged).

Usage (from the repository root):  python src/pame.py [--targets KO JA FI HU EN TR] [--boot 2000] [--allow_partial]
                              python src/pame.py --dry_run_test_as_dev
"""
from __future__ import annotations

import argparse
import filecmp
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LANGS, LOGS, OUT, PRED, ROOT, load_split  # noqa: E402

AGGL = ["KO", "JA", "FI", "HU"]                    # agglutinative targets (Holm family)
DEFAULT_TARGETS = ["KO", "JA", "FI", "HU", "EN", "TR"]
SEEDS = [42, 123, 456]
BASE = "xlm-roberta-base"
EPS = 1e-6
LO, HI = 0.05, 0.95                                 # bounds of the ML-EM prior (A7)
BETA_A3 = 10.0
DEV_DIR = OUT / "predictions_dev"
OUT_DIR = OUT / "pame"
TAB = OUT / "tables"
DRY_DEFAULT = OUT / "dry_run"
DRY_TAG = "DRY RUN (test predictions substituted for dev predictions; code-path check only, NOT results)"
V1_DIR = OUT / "predictions_pre_retraining"       # pre-retraining test files kept by run_extra.py (read only)
# A retrained run (train_encoder.py --dev_preds) writes its test file and then, in the same process, its dev file a
# few seconds later (observed: 4 s). Accept 0 <= mtime(dev) - mtime(test) <= MAX_PAIR_GAP_S only.
MAX_PAIR_GAP_S = 3600.0
F1_TOL = 1e-6              # own-language dev Macro-F1 (dev file) vs best_dev_macro_f1 (training log)


class MissingDevPredictions(RuntimeError):
    pass


# ================================================================================================ basic helpers
def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def logit_raw(p):
    p = np.asarray(p, dtype=float)
    return np.log(p) - np.log1p(-p)


def mf1(y, yhat):
    y = np.asarray(y).astype(bool); yhat = np.asarray(yhat).astype(bool)
    tp = np.sum(y & yhat); fp = np.sum(~y & yhat); fn = np.sum(y & ~yhat); tn = len(y) - tp - fp - fn
    f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f1n = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
    return 0.5 * (f1p + f1n)


def mf1_boot(y, yhat, idx):
    """Macro-F1 on every bootstrap resample (rows of idx). Copied from src/pame.py."""
    Y = y[idx].astype(bool); P = yhat[idx].astype(bool)
    tp = (Y & P).sum(1); fp = (~Y & P).sum(1); fn = (Y & ~P).sum(1); tn = idx.shape[1] - tp - fp - fn
    with np.errstate(invalid="ignore", divide="ignore"):
        f1p = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f1n = np.where(2 * tn + fp + fn > 0, 2 * tn / (2 * tn + fp + fn), 0.0)
    return 0.5 * (f1p + f1n)


def auroc(y, s):
    y = np.asarray(y)
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def avgprec(y, s):
    y = np.asarray(y)
    return average_precision_score(y, s) if 0 < y.sum() < len(y) else np.nan


# ================================================================================================ Step 1: BCTS
def bcts_weights(y_list):
    """w_i = 1 / (2 |C| n_{l, y_i}): every language has total weight 1/|C|, split equally between its two classes."""
    C = len(y_list)
    out = []
    for y in y_list:
        y = np.asarray(y, dtype=float)
        if np.isnan(y).any():
            raise ValueError("NaN label reached the calibration step")
        n1, n0 = (y == 1).sum(), (y == 0).sum()
        out.append(np.where(y == 1, 1.0 / (2 * C * max(n1, 1)), 1.0 / (2 * C * max(n0, 1))))
    return out


def fit_cal(z, y, w):
    """Weighted cross-entropy fit of sigma(a z + b), a = exp(alpha) > 0 (L-BFGS-B, analytic gradient).
    Same objective/optimiser as src/pame.py:fit_cal (bias=True)."""
    z = np.asarray(z, float); y = np.asarray(y, float); w = np.asarray(w, float)

    def f(x):
        a = np.exp(x[0]); b = x[1]
        s = a * z + b
        loss = np.logaddexp(0, s) - y * s
        g = expit(s) - y
        return float((w * loss).sum()), np.array([float((w * g * z).sum() * a), float((w * g).sum())])

    r = minimize(f, np.zeros(2), jac=True, method="L-BFGS-B", bounds=[(-6, 3), (-20, 20)])
    return float(np.exp(r.x[0])), float(r.x[1])


def fit_bcts(z_list, y_list):
    """Bias-corrected temperature scaling with the balanced weights of eq. (2). Returns (a, b)."""
    w = bcts_weights(y_list)
    return fit_cal(np.concatenate(z_list), np.concatenate([np.asarray(y, float) for y in y_list]), np.concatenate(w))


# ================================================================================================ Step 3 helpers
def plugin_decision(q):
    """Plug-in expected-Macro-F1 rule: predict the top k* items by q, k* = smallest argmax_k E-MacroF1_k.
    Items with equal q are ordered by position (stable sort). Returns (pred, k*)."""
    q = np.asarray(q, float); n = len(q)
    o = np.argsort(-q, kind="stable"); qs = q[o]; Q = qs.sum(); k = np.arange(n + 1)
    tp = np.concatenate([[0.0], np.cumsum(qs)]); fp = k - tp; fn = Q - tp; tn = (n - Q) - fp
    f1p = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    f1n = 2 * tn / np.maximum(2 * tn + fp + fn, 1e-12)
    ks = int(np.argmax(0.5 * (f1p + f1n)))                     # np.argmax returns the first (smallest) maximiser
    pred = np.zeros(n, dtype=int); pred[o[:ks]] = 1
    return pred, ks


def expected_mf1(q, pred):
    """Expected-count Macro-F1 of a prediction vector under posteriors q (used for the brute-force unit test)."""
    q = np.asarray(q, float); pred = np.asarray(pred).astype(bool); n = len(q); Q = q.sum()
    tp = q[pred].sum(); fp = pred.sum() - tp; fn = Q - tp; tn = n - Q - fp
    f1p = 2 * tp / max(2 * tp + fp + fn, 1e-12); f1n = 2 * tn / max(2 * tn + fp + fn, 1e-12)
    return 0.5 * (f1p + f1n)


def quantile_decision(q, pi):
    n = len(q); k = int(np.floor(pi * n + 0.5))                # round half up
    o = np.argsort(-np.asarray(q, float), kind="stable")
    pred = np.zeros(n, dtype=int); pred[o[:k]] = 1
    return pred, k


def em_prior(q, pi_ref):
    """Maximum-likelihood target prior of Saerens, Latinne & Decaestecker (2002) from posteriors q computed under the
    reference prior pi_ref, constrained to [LO, HI].  The EM update pi <- mean_i q_i(pi) with
    q_i(pi) = sigma(logit q_i - logit pi_ref + logit pi) has a unique interior fixed point (the log-likelihood
    sum_i log(pi r_i + 1 - pi), r_i the likelihood ratio, is concave in pi); it is found exactly by bisection on the
    fixed-point equation (same solver as src/pame.py:mle_prior). Returns (pi_hat, hit_bound)."""
    return em_prior_U(logit_raw(np.clip(q, 1e-15, 1 - 1e-15)) - float(logit(pi_ref)))


def em_prior_U(U):
    """em_prior written on the balanced log-likelihood ratios U = logit q - logit pi_ref (numerically exact when q
    saturates at 0 or 1 in floating point)."""
    U = np.asarray(U, float)
    g = lambda th: expit(U + th).mean() - expit(th)
    a, b = float(logit(LO)), float(logit(HI))
    if g(a) <= 0:
        return LO, True
    if g(b) >= 0:
        return HI, True
    for _ in range(60):
        m = 0.5 * (a + b)
        if g(m) > 0:
            a = m
        else:
            b = m
    return float(expit(0.5 * (a + b))), False


def em_prior_iterative(q, pi_ref, iters=100000, tol=1e-12):
    """Plain Saerens et al. EM iteration (reference implementation for the unit test; clipped to [LO, HI])."""
    q = np.asarray(q, float); pi = pi_ref
    for _ in range(iters):
        a = (pi / pi_ref) * q; b = ((1 - pi) / (1 - pi_ref)) * (1 - q)
        new = min(max(float((a / (a + b)).mean()), LO), HI)
        if abs(new - pi) < tol:
            return new
        pi = new
    return pi


def oracle_threshold(y, s):
    """ORACLE (analysis only): best top-k cut of score s chosen on the TARGET labels."""
    o = np.argsort(-s, kind="stable"); ys = y[o]; n = len(y); P = ys.sum(); k = np.arange(n + 1)
    tp = np.concatenate([[0], np.cumsum(ys)]); fp = k - tp; fn = P - tp; tn = (n - P) - fp
    f1p = 2 * tp / np.maximum(2 * tp + fp + fn, 1); f1n = 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    kb = int(np.argmax(f1p + f1n)); pred = np.zeros(n, dtype=int); pred[o[:kb]] = 1
    return pred


# ================================================================================================ data
class SourceRun:
    """One single-source model (language s, seed k): test and dev predictions of the SAME trained model."""

    def __init__(self, lang, seed, test_prob, dev_prob, dev_pred, eff_prior, test_run_id="", dev_run_id="",
                 pairing=None):
        self.lang, self.seed = lang, seed
        self.pairing = pairing or {}          # evidence that dev and test predictions come from the same model
        self.test_prob = test_prob            # {l: prob aligned to Store.test_ids[l]}
        self.dev_prob = dev_prob              # {l: prob aligned to Store.dev_ids[l]}
        self.dev_pred = dev_pred              # {l: 0/1 prediction of the model (argmax) on dev}
        self.eff_prior = eff_prior
        self.test_run_id, self.dev_run_id = test_run_id, dev_run_id

    def complete(self):
        return all(l in self.test_prob for l in LANGS) and all(l in self.dev_prob for l in LANGS)


class Store:
    """Labels, training priors and source runs. Steps 1-3 only read dev_y[l] / test_prob for l != target."""

    def __init__(self, test_ids, test_y, dev_ids, dev_y, train_prior, src, P=None, dry=False, notes=None):
        self.test_ids, self.test_y, self.dev_ids, self.dev_y = test_ids, test_y, dev_ids, dev_y
        self.train_prior, self.src, self.P, self.dry = train_prior, src, P, dry
        self.notes = notes or []

    def run(self, s, seed):
        r = self.src.get((s, seed))
        return r if r is not None and r.complete() else None


def _read_preds(files):
    files = [f for f in files if "__fewshot_" not in os.path.basename(f)]
    if not files:
        return pd.DataFrame(columns=["run_id", "model", "condition", "train_sources", "target_lang", "split", "id",
                                     "gold", "pred", "prob_pos", "seed", "n_shot", "draw", "_file"])
    out = []
    for f in files:
        d = pd.read_csv(f, dtype={"id": str})
        d["_file"] = f
        out.append(d)
    return pd.concat(out, ignore_index=True)


def _align(g, ids, col):
    v = g.drop_duplicates("id").set_index("id")[col].reindex(ids).to_numpy(dtype=float)
    return None if np.isnan(v).any() else v


def _eff_prior(run_id, lang, train_prior, train_n):
    """0.5 when the run's log shows class weights (balanced loss), else the training positive rate of the source."""
    lp = LOGS / f"{run_id}.json"
    if lp.exists():
        try:
            j = json.loads(lp.read_text(encoding="utf-8"))
            if "class_weights" in j:
                return (0.5 if j["class_weights"] is not None else train_prior[lang]), "log"
        except Exception:
            pass
    return (0.5 if train_n[lang] < 2000 else train_prior[lang]), "size-rule (log missing)"


def _log_best_dev_f1(log_path):
    """best_dev_macro_f1 stored in a training log, or None if unavailable."""
    lp = Path(log_path)
    if not lp.exists():
        return None
    try:
        v = json.loads(lp.read_text(encoding="utf-8")).get("best_dev_macro_f1")
    except Exception:
        return None
    return float(v) if v is not None and float(v) >= 0 else None


_TIMES = None


def _mtime(p):
    """File time of a prediction file: the time recorded in outputs/file_times.csv when the file was written
    (a git checkout does not keep file times); otherwise the file system time."""
    global _TIMES
    if _TIMES is None:
        f = OUT / "file_times.csv"
        _TIMES = (pd.read_csv(f).set_index("file")["mtime"].to_dict() if f.exists() else {})
    key = Path(p).resolve().relative_to(ROOT).as_posix() if Path(p).resolve().is_relative_to(ROOT) else None
    return float(_TIMES[key]) if key in _TIMES else os.path.getmtime(p)


def verify_pairing(s, seed, rid, drid, tfile, dfile, dq):
    """Checks that the dev file and the test file of source s, seed `seed` come from the same trained model.
    Returns (ok, evidence dict, reason).
      (1) run_id: dev run_id = test run_id (retrained KO/JA/FI/HU/EN) or test run_id + '__devpred' (TR saved model).
      (2) timing: retrained runs write the test file and then the dev file in one process,
          0 <= mtime(dev) - mtime(test) <= MAX_PAIR_GAP_S; TR: the dev file is newer than the test file.
      (3) content: the model's own-language dev Macro-F1 recomputed from the dev file equals best_dev_macro_f1 of
          the training log outputs/logs/<test run_id>.json (the checkpoint-selection score of that model).
      (4) retrained runs: if the test file is byte-identical to the pre-retraining copy in
          outputs/predictions_pre_retraining/, it is accepted only when the pre-retraining log has the same
          best_dev_macro_f1 as the new log (the deterministic retrain reproduced the original run); otherwise it is
          treated as a stale/restored old test file and rejected. (A plain 'reject if identical' rule would reject
          genuine retrains: KO s42 and s456 were reproduced byte for byte.)"""
    ev = dict(test_file=os.path.basename(tfile), dev_file=os.path.basename(dfile))
    gap = _mtime(dfile) - _mtime(tfile)
    ev["dev_minus_test_mtime_s"] = round(gap, 1)
    if drid == rid + "__devpred":
        ev["kind"] = "TR saved model evaluated on dev"
        if gap < 0:
            return False, ev, "dev file older than test file; pairing not verifiable"
    elif drid == rid:
        ev["kind"] = "retrained (test and dev written by one process)"
        if not 0 <= gap <= MAX_PAIR_GAP_S:
            return False, ev, (f"mtime(dev) - mtime(test) = {gap / 3600:+.2f} h outside "
                               f"[0, {MAX_PAIR_GAP_S / 3600:.0f} h] (not the same run?)")
    else:
        return False, ev, f"dev run_id {drid} does not match test run_id {rid}"
    own = dq[dq.target_lang == s].drop_duplicates("id")
    best = _log_best_dev_f1(LOGS / f"{rid}.json")
    ev["log_best_dev_macro_f1"] = best
    if not len(own) or best is None:
        return False, ev, "own-language dev predictions or training-log best_dev_macro_f1 missing; pairing not verifiable"
    own_f1 = float(f1_score(own["gold"].astype(int), own["pred"].astype(int), average="macro"))
    ev["own_dev_macro_f1"] = own_f1
    if abs(own_f1 - best) > F1_TOL:
        return False, ev, (f"own-language dev Macro-F1 in the dev file ({own_f1:.5f}) differs from best_dev_macro_f1 "
                           f"of the training log ({best:.5f}); not the selected checkpoint of the same model")
    if drid == rid:
        v1 = V1_DIR / os.path.basename(tfile)
        ident = bool(v1.exists() and filecmp.cmp(tfile, v1, shallow=False))
        ev["identical_to_v1_test_file"] = ident
        if ident:
            v1_best = _log_best_dev_f1(V1_DIR / f"{rid}.json")
            ev["v1_log_best_dev_macro_f1"] = v1_best
            if v1_best is None or abs(v1_best - best) > F1_TOL:
                return False, ev, (f"test file is byte-identical to the pre-retraining copy {v1.name} but the "
                                   f"pre-retraining log does not match the new log (stale/restored test file?)")
            ev["retrain_reproduced_v1"] = True
    ev["verified"] = True
    return True, ev, ""


def load_store(dry_run=False):
    test_ids, test_y, dev_ids, dev_y, train_prior, train_n = {}, {}, {}, {}, {}, {}
    for l in LANGS:
        te = load_split(l, "test")[["id", "label"]]; dv = load_split(l, "dev")[["id", "label"]]
        tr = load_split(l, "train")[["label"]]
        test_ids[l] = te["id"].astype(str).to_numpy(); test_y[l] = te["label"].to_numpy(int)
        dev_ids[l] = dv["id"].astype(str).to_numpy(); dev_y[l] = dv["label"].to_numpy(int)
        train_prior[l] = float(tr["label"].mean()); train_n[l] = len(tr)
    P = _read_preds(glob.glob(str(PRED / "*.csv")))
    P = P[P["split"].fillna("test") == "test"]
    notes = []
    if dry_run:
        dev_ids, dev_y = dict(test_ids), dict(test_y)            # dev := test (code-path check only)
        D = None
    else:
        D = _read_preds(glob.glob(str(DEV_DIR / "*.csv")))
        D = D[D["split"] == "dev"] if len(D) else D
        if not len(D):
            raise MissingDevPredictions(
                f"No dev predictions found in {DEV_DIR}. PAME v2 fits calibration (step 1) and the label-free source "
                f"selection on DEV predictions only; they are written by run_extra.py after the GPU chain "
                f"(xlm-roberta-base__TR__single_source__s<seed>__devpred.csv and "
                f"xlm-roberta-base__<L>__single_source__s<seed>.csv). Re-run when they exist, or use "
                f"--dry_run_test_as_dev for a code-path check.")
        # The seed is taken from the run_id (..._s<seed>[__devpred]): the TR dev predictions are produced by an
        # eval-only call without --seed, so their `seed` column holds train_encoder's default (42) for every model.
        rs = D["run_id"].astype(str).str.extract(r"__s(\d+)(?:__|$)")[0]
        bad = D.loc[rs.notna() & (rs.astype(float) != D["seed"].astype(float)), "run_id"].unique()
        if len(bad):
            notes.append(f"dev seed column differs from the run_id seed in {len(bad)} run(s) "
                         f"({', '.join(sorted(bad))}); run_id seed used")
        D = D.assign(seed=rs.astype(float).fillna(D["seed"].astype(float)).astype(int))
    src = {}
    q = P[(P.model == BASE) & (P.condition == "single_source") & P.train_sources.isin(LANGS)]
    for (s, seed), g in q.groupby(["train_sources", "seed"]):
        seed = int(seed)
        if seed not in SEEDS:
            continue
        rids = g.run_id.unique()
        if len(rids) != 1:
            notes.append(f"{s} s{seed}: {len(rids)} test runs found ({list(rids)}); source skipped")
            continue
        rid = rids[0]; tfile = g["_file"].iloc[0]
        tp = {}
        for l, h in g.groupby("target_lang"):
            v = _align(h, test_ids[l], "prob_pos")
            if v is not None:
                tp[l] = v
        eff, eff_src = _eff_prior(rid, s, train_prior, train_n)
        if eff_src != "log":
            notes.append(f"{s} s{seed}: effective prior from {eff_src}")
        if dry_run:
            dp = dict(tp)
            dpred = {l: (h.drop_duplicates("id").set_index("id")["pred"].reindex(test_ids[l]).to_numpy(dtype=float))
                     for l, h in g.groupby("target_lang") if l in tp}
            drid = rid + "  [DRY RUN: test used as dev]"
            pairing = {"kind": "DRY RUN: test predictions used as dev"}
        else:
            dq = D[(D.model == BASE) & (D.condition == "single_source") & (D.train_sources == s) & (D.seed == seed)]
            if not len(dq):
                notes.append(f"{s} s{seed}: no dev predictions; source unavailable")
                continue
            drids = dq.run_id.unique()
            if len(drids) != 1:
                notes.append(f"{s} s{seed}: {len(drids)} dev runs found; source skipped")
                continue
            drid = drids[0]; dfile = dq["_file"].iloc[0]
            # pairing: dev and test predictions must come from the same trained model
            ok, pairing, why = verify_pairing(s, seed, rid, drid, tfile, dfile, dq)
            if not ok:
                notes.append(f"{s} s{seed}: {why}; skipped")
                continue
            dp, dpred = {}, {}
            for l, h in dq.groupby("target_lang"):
                v = _align(h, dev_ids[l], "prob_pos")
                if v is not None:
                    dp[l] = v
                    dpred[l] = h.drop_duplicates("id").set_index("id")["pred"].reindex(dev_ids[l]).to_numpy(float)
                    gold = h.drop_duplicates("id").set_index("id")["gold"].reindex(dev_ids[l]).to_numpy(float)
                    if not np.array_equal(gold, dev_y[l].astype(float)):
                        raise RuntimeError(f"dev gold of {drid} on {l} does not match data/ (wrong split?)")
        r = SourceRun(s, seed, tp, dp, dpred, eff, rid, drid, pairing)
        if not r.complete():
            notes.append(f"{s} s{seed}: incomplete predictions (test langs {sorted(tp)}, dev langs {sorted(dp)})")
        src[(s, seed)] = r
    if not dry_run and not any(r.complete() for r in src.values()):
        raise MissingDevPredictions(
            f"Dev predictions in {DEV_DIR} could not be paired with any single-source test run. Details:\n  "
            + "\n  ".join(notes))
    return Store(test_ids, test_y, dev_ids, dev_y, train_prior, src, P, dry_run, notes)


# ================================================================================================ PAME core (steps 1-3)
VARIANTS = {
    # key: (condition name, description, settings)
    "main": ("pame", "PAME v2 (main)", {}),
    "A1": ("pame_A1_nocal", "A1 no calibration: u_s = z_s - logit(pi_eff_s)", {"calib": "none"}),
    "A2": ("pame_A2_inlangcal", "A2 in-language BCTS (C = {s})", {"calib": "inlang"}),
    "A3": ("pame_A3_weighted", "A3 weighted pool, w_s ~ exp(10 * mean dev AUROC on C_{s,t})", {"weights": "auroc"}),
    "A4": ("pame_A4_linear", "A4 linear pool U = logit(mean_s sigma(u_s))", {"pool": "linear"}),
    "A5": ("pame_A5_argmax", "A5 argmax decision (q >= 0.5)", {"decision": "argmax"}),
    "A6": ("pame_A6_quantile", "A6 quantile decision, top round(pi_bar n)", {"decision": "quantile"}),
    "A7": ("pame_A7_em_argmax", "A7 ML-EM prior on q, then argmax", {"prior": "em", "decision": "argmax"}),
    "A7b": ("pame_A7b_em_plugin", "A7b ML-EM prior on q, then plug-in", {"prior": "em", "decision": "plugin"}),
    "A8": ("pame_A8_TRonly", "A8 TR only: transfer-calibrated TR model + plug-in rule", {"sources": "TR"}),
    "A9": ("pame_A9_nostep3", "A9 ensemble without step 3 (argmax of sigma(U))", {"prior": "none",
                                                                                     "decision": "argmax"}),
}
MAIN_CFG = dict(sources="loto", calib="transfer", weights="uniform", pool="loglinear", prior="pibar",
                decision="plugin")


def cfg_of(key):
    return {**MAIN_CFG, **VARIANTS[key][2]}


def sources_for(t, cfg):
    return ["TR"] if cfg["sources"] == "TR" else [l for l in LANGS if l != t]


def calib_langs(s, t, mode):
    C = [s] if mode == "inlang" else [l for l in LANGS if l not in (t, s)]
    assert t not in C, "target language in a calibration set"
    return C


def calibrate(store, s, seed, t, mode):
    """Step 1. Returns (a_s, b_s, C) with u_s = a_s z_s + b_s."""
    r = store.run(s, seed)
    if mode == "none":
        return 1.0, -float(logit(r.eff_prior)), []
    C = calib_langs(s, t, mode)
    a, b = fit_bcts([logit(r.dev_prob[l]) for l in C], [store.dev_y[l] for l in C])
    return a, b, C


def dev_auroc(store, s, seed, t):
    r = store.run(s, seed)
    v = [auroc(store.dev_y[l], r.dev_prob[l]) for l in calib_langs(s, t, "transfer")]
    return float(np.nanmean(v)) if not np.all(np.isnan(v)) else 0.5


def pool_scores(u, pool, w):
    """Step 2. u: |S| x n balanced log-likelihood ratios."""
    if pool == "loglinear":
        return w @ u
    # linear pool of the balanced posteriors, mapped back to the log-odds scale (stable log-sum-exp form)
    lw = np.log(w)[:, None]
    return logsumexp(lw - np.logaddexp(0, -u), axis=0) - logsumexp(lw - np.logaddexp(0, u), axis=0)


def run_variant(store, t, seed, key):
    """Steps 1-3 for target t, seed `seed`, variant `key`. Reads target TEST PROBABILITIES only (never target labels).
    Returns None if a required source run is missing."""
    cfg = cfg_of(key)
    S = sources_for(t, cfg)
    if t in S or any(store.run(s, seed) is None for s in S):
        return None
    cal = {s: calibrate(store, s, seed, t, cfg["calib"]) for s in S}
    z = np.vstack([logit(store.run(s, seed).test_prob[t]) for s in S])
    u = np.vstack([cal[s][0] * z[i] + cal[s][1] for i, s in enumerate(S)])
    if cfg["weights"] == "auroc":
        sc = np.array([dev_auroc(store, s, seed, t) for s in S])
        w = np.exp(BETA_A3 * (sc - sc.max())); w = w / w.sum()
    else:
        sc = None; w = np.full(len(S), 1.0 / len(S))
    U = pool_scores(u, cfg["pool"], w)
    pi_bar = float(np.mean([store.train_prior[l] for l in S]))
    em_hat, em_hit = np.nan, None
    if cfg["prior"] == "none":
        pi_used = 0.5
    else:
        pi_used = pi_bar
    q = expit(U + float(logit(pi_used)))
    if cfg["prior"] == "em":
        em_hat, em_hit = em_prior_U(U)          # = em_prior(q, pi_bar), evaluated on U for numerical exactness
        pi_used = em_hat
        q = expit(U + float(logit(em_hat)))
    if cfg["decision"] == "plugin":
        pred, k = plugin_decision(q)
    elif cfg["decision"] == "quantile":
        pred, k = quantile_decision(q, pi_used)
    else:
        pred = (q >= 0.5).astype(int); k = int(pred.sum())
    return dict(target=t, seed=seed, variant=key, sources=S, U=U, q=q, pred=pred, k=k, pi_bar=pi_bar,
                pi_used=pi_used, em_hat=em_hat, em_hit=em_hit, weights=w.tolist(),
                dev_auroc=None if sc is None else sc.tolist(),
                calib={s: dict(a=cal[s][0], b=cal[s][1], C=cal[s][2]) for s in S})


def best_label_free_single(store, t):
    """Best single source chosen WITHOUT target labels: highest mean DEV Macro-F1 (model's own argmax) over
    C_{s,t} = L \\ {t, s}, averaged over seeds. All candidate sources are scored on the same seeds: the seeds for which
    every source in S_t has a run (with complete inputs: all three); if there is no such seed, each source falls back
    to its own available seeds. Ties -> first in LANGS order."""
    best, best_sc, scores = None, -np.inf, {}
    cands = [l for l in LANGS if l != t]
    common = [sd for sd in SEEDS if all(store.run(s, sd) is not None for s in cands)]
    for s in cands:
        v = []
        for seed in (common or SEEDS):
            r = store.run(s, seed)
            if r is None:
                continue
            v += [mf1(store.dev_y[l], r.dev_pred[l]) for l in calib_langs(s, t, "transfer")]
        if v:
            scores[s] = float(np.mean(v))
            if scores[s] > best_sc:
                best, best_sc = s, scores[s]
    return best, scores


# ================================================================================================ evaluation
class Method:
    def __init__(self, key, label, kind, runs, note="", seeded=True):
        self.key, self.label, self.kind, self.runs, self.note = key, label, kind, runs, note
        # runs: list of dict(seed, pred (float, nan = invalid), score (or None), pi_bar, em_hat, em_hit, k)
        # seeded: runs are indexed by the training seed 42/123/456 (False for Gemma and the frozen probes, whose single
        # run is not tied to a fine-tuning seed)
        self.seeded = seeded


def boot_idx(t, n, B):
    rng = np.random.default_rng(20261209 + 7919 * LANGS.index(t) + n)      # identical resamples for every method
    return rng.integers(0, n, (B, n))


def seed_draws(t, B, m):
    rng = np.random.default_rng(424242 + LANGS.index(t) + 101 * m)       # identical seed draws for paired methods
    return rng.integers(0, m, (B, m))


def valid_mask(M):
    return np.all([~np.isnan(r["pred"]) for r in M.runs], axis=0)


def boot_matrix(y, M, mask, idx):
    return np.vstack([mf1_boot(y[mask], r["pred"][mask].astype(int), idx) for r in M.runs])


def two_level(Mb, t):
    """Seed x item bootstrap: replicate b averages the per-run Macro-F1 of a multiset of runs drawn with replacement
    (runs ordered by seed, so paired methods with the same seed list share the same draws); single-run methods
    (Gemma, frozen probes) keep their one run."""
    m, B = Mb.shape
    if m == 1:
        return Mb[0]
    return Mb[seed_draws(t, B, m).T, np.arange(B)].mean(0)


def common_seeds(A, Bm):
    """Paired comparisons of two seed-indexed methods always use exactly the seeds both have (seed k of PAME shares
    source models with seed k of the single-source comparators), whatever the number of runs on either side. The
    intersection may be empty (then the comparison is not computed). Non-seeded methods (Gemma, frozen probes) keep
    their single run and are compared with every run of the other method."""
    if not (A.seeded and Bm.seeded):
        return A, Bm
    keep = {r["seed"] for r in A.runs} & {r["seed"] for r in Bm.runs}
    return (Method(A.key, A.label, A.kind, [r for r in A.runs if r["seed"] in keep], A.note, True),
            Method(Bm.key, Bm.label, Bm.kind, [r for r in Bm.runs if r["seed"] in keep], Bm.note, True))


def pval(d):
    B = len(d)
    return float(min(1.0, 2 * min(((d <= 0).sum() + 1) / (B + 1), ((d >= 0).sum() + 1) / (B + 1))))


def summarize(t, y, M, B):
    if not M.runs:
        return {}
    m = valid_mask(M); yy = y[m]
    f = [mf1(yy, r["pred"][m].astype(int)) for r in M.runs]
    bf = boot_matrix(y, M, m, boot_idx(t, int(m.sum()), B)).mean(0)
    sc = [r for r in M.runs if r.get("score") is not None]
    P = [r["pred"][m].astype(int) for r in M.runs]
    pib = [r.get("pi_bar") for r in M.runs if r.get("pi_bar") is not None]
    em = [r.get("em_hat") for r in M.runs if r.get("em_hat") is not None and not np.isnan(r.get("em_hat"))]
    return dict(macro_f1_mean=float(np.mean(f)), macro_f1_sd=float(np.std(f, ddof=1)) if len(f) > 1 else 0.0,
                ci_low=float(np.percentile(bf, 2.5)), ci_high=float(np.percentile(bf, 97.5)),
                auroc=float(np.nanmean([auroc(yy, r["score"][m]) for r in sc])) if sc else np.nan,
                ap=float(np.nanmean([avgprec(yy, r["score"][m]) for r in sc])) if sc else np.nan,
                fpr=float(np.mean([((p == 1) & (yy == 0)).sum() / max((yy == 0).sum(), 1) for p in P])),
                fnr=float(np.mean([((p == 0) & (yy == 1)).sum() / max((yy == 1).sum(), 1) for p in P])),
                pred_pos_rate=float(np.mean([p.mean() for p in P])), true_rate=float(yy.mean()),
                pi_bar=float(np.mean(pib)) if pib else np.nan,
                em_prior=float(np.mean(em)) if em else np.nan,
                em_bound_hits=int(sum(bool(r.get("em_hit")) for r in M.runs)) if em else np.nan,
                n_runs=len(M.runs), n_items=int(m.sum()), per_seed_mf1=";".join(f"{r['seed']}:{x:.4f}"
                                                                                for r, x in zip(M.runs, f)))


def paired(t, y, A, Bm, B):
    empty = dict(diff=np.nan, d_lo=np.nan, d_hi=np.nan, p_item=np.nan, p_two_level=np.nan, n_items=0,
                 seeds_A=",".join(str(r["seed"]) for r in A.runs), seeds_B=",".join(str(r["seed"]) for r in Bm.runs))
    if not A.runs or not Bm.runs:
        return empty
    A, Bm = common_seeds(A, Bm)
    if not A.runs or not Bm.runs:
        return {**empty, "note": "no common seed"}
    m = valid_mask(A) & valid_mask(Bm)
    yy = y[m]; idx = boot_idx(t, int(m.sum()), B)
    Ab, Bb = boot_matrix(y, A, m, idx), boot_matrix(y, Bm, m, idx)
    obs = np.mean([mf1(yy, r["pred"][m].astype(int)) for r in A.runs]) - \
        np.mean([mf1(yy, r["pred"][m].astype(int)) for r in Bm.runs])
    d = Ab.mean(0) - Bb.mean(0)
    d2 = two_level(Ab, t) - two_level(Bb, t)
    return dict(diff=float(obs), d_lo=float(np.percentile(d, 2.5)), d_hi=float(np.percentile(d, 97.5)),
                p_item=pval(d), p_two_level=pval(d2), n_items=int(m.sum()),
                seeds_A=",".join(str(r["seed"]) for r in A.runs), seeds_B=",".join(str(r["seed"]) for r in Bm.runs))


def holm(p):
    """Holm step-down over the FULL family len(p). A missing p-value (NaN: comparison not available) is counted as
    p = 1, so the family size never shrinks; its adjusted value is reported as NaN."""
    p = np.asarray(p, float); miss = np.isnan(p); pv = np.where(miss, 1.0, p)
    o = np.argsort(pv, kind="stable"); m = len(pv); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * pv[j]); adj[j] = min(1.0, run)
    adj[miss] = np.nan
    return adj


def file_runs(store, t, model, condition, src):
    P = store.P
    q = P[(P.model == model) & (P.condition == condition) & (P.train_sources == src) & (P.target_lang == t)]
    out = []
    for rid, g in q.groupby("run_id"):
        g = g.drop_duplicates("id").set_index("id").reindex(store.test_ids[t])
        if g["pred"].isna().all():
            continue
        sd = g["seed"].dropna()
        out.append(dict(seed=int(sd.iloc[0]) if len(sd) else 0, pred=g["pred"].to_numpy(float),
                        score=None if g["prob_pos"].isna().any() else g["prob_pos"].to_numpy(float)))
    return sorted(out, key=lambda r: r["seed"])


def source_runs(store, s, t):
    out = []
    for seed in SEEDS:
        r = store.src.get((s, seed))
        if r is not None and t in r.test_prob:
            p = r.test_prob[t]
            out.append(dict(seed=seed, pred=(p >= 0.5).astype(float), score=p))
    return out


def comparators(store, t):
    """Fixed comparator list; a comparator with no prediction file is kept with empty runs (printed as '—')."""
    C = []
    C.append(Method("TR-ZS", "TR zero-shot XLM-R-base (tau = 0.5)" if t != "TR" else
                    "TR in-language XLM-R-base (supervised reference, not zero-shot)", "comparator",
                    file_runs(store, t, BASE, "single_source", "TR")))
    bl, scores = best_label_free_single(store, t)
    C.append(Method("best-LF-single", f"best single source, selected on dev without target labels ({bl})",
                    "comparator", source_runs(store, bl, t) if bl else [],
                    note=json.dumps({k: round(v, 4) for k, v in scores.items()})))
    loto = "+".join(l for l in LANGS if l != t)
    C.append(Method("LOTO-joint", f"leave-target-out joint training ({loto})", "comparator",
                    file_runs(store, t, BASE, "joint", loto)))
    C.append(Method("Gemma-ZS", "Gemma 3 12B zero-shot prompt", "comparator",
                    file_runs(store, t, "gemma-3-12b-it", "llm_zeroshot_prompt", "none"), seeded=False))
    C.append(Method("translate-test", "translate-test (NLLB-600M -> TR, XLM-R-base TR model)", "comparator",
                    file_runs(store, t, "nllb600m+xlm-roberta-base", "translate_test", "TR")))
    for m in ["frozen_xlm-roberta-base", "frozen_LaBSE", "frozen_paraphrase-multilingual-mpnet-base-v2"]:
        C.append(Method(f"probe:{m}", f"frozen probe {m.replace('frozen_', '')} (TR)", "comparator",
                        file_runs(store, t, m, "feature_probe", "TR"), seeded=False))
    for m, lab in [("xlm-roberta-large", "XLM-R-large TR zero-shot"), ("bert-base-multilingual-cased",
                                                                       "mBERT TR zero-shot"),
                   ("glot500-base", "Glot500-base TR zero-shot")]:
        C.append(Method(f"{m}:TR", lab, "comparator", file_runs(store, t, m, "single_source", "TR")))
    cands = [s for s in LANGS if s != t and source_runs(store, s, t)]
    if cands:
        y = store.test_y[t]
        bo = max(cands, key=lambda s: np.mean([mf1(y, r["pred"].astype(int)) for r in source_runs(store, s, t)]))
        C.append(Method("ORACLE-best-single", f"ORACLE best single source on target test labels ({bo})", "oracle",
                        source_runs(store, bo, t)))
    return C, bl


PARTIAL_TAG = "PARTIAL (inputs incomplete; not final results)"
PRIMARY = ["PAME - TR-ZS", "PAME - best-LF-single"]
REQUIRED_COMPARATORS = ["TR-ZS", "best-LF-single", "LOTO-joint"]     # seed-indexed, 3 runs each (LOTO: not for TR)


def completeness(targets, R, comps_of):
    """Reasons why the outputs would not be the final tables ([] = complete): a default target not requested, a
    missing (target, seed) main cell, or a required comparator with fewer than the three seeds."""
    why = [f"target {t} not requested (the final tables cover {', '.join(DEFAULT_TARGETS)})"
           for t in DEFAULT_TARGETS if t not in targets]
    for t in targets:
        miss = [sd for sd in SEEDS if (t, sd, "main") not in R]
        if miss:
            why.append(f"{t}: PAME main cell missing for seed(s) {miss}")
        if t not in comps_of:
            continue
        for M in comps_of[t][0]:
            if M.key in REQUIRED_COMPARATORS and not (M.key == "LOTO-joint" and t == "TR"):
                have = sorted(r["seed"] for r in M.runs)
                if have != SEEDS:
                    why.append(f"{t}: comparator {M.key} has seeds {have or 'none'} (needs {SEEDS})")
    return why


def holm_primary(PR):
    """Holm adjustment within each primary contrast over the pre-declared family KO, JA, FI, HU (m = 4 always): a
    target whose comparison is missing (no row or p = NaN) enters as p = 1 and its adjusted p is left empty."""
    PR = PR.copy()
    PR["primary"] = PR.comparison.isin(PRIMARY) & PR.target.isin(AGGL)
    PR["p_holm"] = np.nan; PR["p_holm_two_level"] = np.nan
    PR["holm_family"] = np.where(PR["primary"], f"{','.join(AGGL)} (m={len(AGGL)}; missing p counted as 1)", "")
    for c in PRIMARY:
        for col, out in [("p_item", "p_holm"), ("p_two_level", "p_holm_two_level")]:
            pv = []
            for t in AGGL:
                m = (PR.comparison == c) & (PR.target == t)
                pv.append(float(PR.loc[m, col].iloc[0]) if m.any() else np.nan)
            adj = holm(np.array(pv))
            for t, v in zip(AGGL, adj):
                PR.loc[(PR.comparison == c) & (PR.target == t), out] = v
    return PR


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--dry_run_test_as_dev", action="store_true",
                    help="substitute TEST predictions for the missing DEV predictions (code-path check only); "
                         "outputs go to --dry_out and are marked DRY RUN")
    ap.add_argument("--dry_out", default=str(DRY_DEFAULT))
    ap.add_argument("--allow_partial", action="store_true",
                    help="real mode: write outputs even if some of the 6 targets x 3 seeds main cells or the required "
                         "comparator runs are missing; files are then prefixed PARTIAL_ and flagged (default: exit 2)")
    a = ap.parse_args(argv)
    if a.boot < 2000:
        print(f"note: --boot {a.boot} < 2000 (specification requires B >= 2000 for reported results)")
    t0 = time.time()
    dry = a.dry_run_test_as_dev
    if dry:
        out_pred = out_tab = Path(a.dry_out)
        res = out_pred.resolve()
        if str(res).lower().startswith(str(OUT.resolve()).lower()):
            sys.exit(f"refusing to write a dry run inside {OUT}")
        pfx = "DRYRUN_"
        print("*** " + DRY_TAG + " ***")
    else:
        out_pred, out_tab, pfx = OUT_DIR, TAB, ""
    try:
        store = load_store(dry)
    except MissingDevPredictions as e:
        print("PAME v2 not run: " + str(e))
        return 2
    for n in store.notes:
        print("note:", n)

    # ---------------- steps 1-3 for every target, seed and variant (no target labels)
    R, skipped = {}, []
    for t in a.targets:
        for seed in SEEDS:
            for key in VARIANTS:
                r = run_variant(store, t, seed, key)
                if r is None:
                    if not (key == "A8" and t == "TR"):
                        skipped.append(f"{t} s{seed} {key}")
                    continue
                R[(t, seed, key)] = r
    if not any(k[2] == "main" for k in R):
        print("PAME v2 not run: no (target, seed) has all five source models with paired dev and test predictions.\n  "
              + "\n  ".join(store.notes))
        return 2
    if skipped:
        print(f"skipped (missing source runs): {', '.join(skipped)}")
    print(f"steps 1-3 done for {len(R)} (target, seed, variant) cells ({time.time() - t0:.1f}s)", flush=True)

    # ---------------- completeness: final tables need every main cell, the full Holm family and the required
    # comparator runs; anything less is PARTIAL (real mode: exit 2 unless --allow_partial; nothing is created)
    comps_of = {t: comparators(store, t) for t in a.targets if any((t, sd, "main") in R for sd in SEEDS)}
    partial = completeness(a.targets, R, comps_of)
    if partial:
        print("PARTIAL inputs:\n  " + "\n  ".join(partial))
        if not dry and not a.allow_partial:
            print("PAME v2 not written: inputs are incomplete (see above). Re-run when all runs exist, or pass "
                  "--allow_partial to write PARTIAL_-prefixed, flagged outputs.")
            return 2
        pfx += "PARTIAL_"
    out_pred.mkdir(parents=True, exist_ok=True); out_tab.mkdir(parents=True, exist_ok=True)

    # ---------------- per-item predictions (pipeline schema)
    for key, (cond, _, _) in list(VARIANTS.items()) + [("ORACLE", ("pame_ORACLE_threshold", "", {}))]:
        for seed in SEEDS:
            rows = []
            for t in a.targets:
                r = R.get((t, seed, "main" if key == "ORACLE" else key))
                if r is None:
                    continue
                if key == "ORACLE":
                    pred, prob = oracle_threshold(store.test_y[t], r["U"]), expit(r["U"])
                else:
                    pred, prob = r["pred"], r["q"]
                rid = f"{pfx}PAME__{'TR' if key == 'A8' else 'LOTO'}__{cond}__s{seed}"
                rows.append(pd.DataFrame({"run_id": rid, "model": "PAME", "condition": cond,
                                          "train_sources": "TR" if key == "A8" else "LOTO", "target_lang": t,
                                          "split": "test", "id": store.test_ids[t], "gold": store.test_y[t],
                                          "pred": pred, "prob_pos": np.round(prob, 6), "seed": seed, "n_shot": 0,
                                          "draw": 0}))
            if rows:
                df = pd.concat(rows, ignore_index=True)
                if dry:
                    df["DRY_RUN"] = DRY_TAG
                if partial:
                    df["PARTIAL"] = PARTIAL_TAG
                df.to_csv(out_pred / f"{rows[0]['run_id'].iloc[0]}.csv", index=False)

    # ---------------- evaluation (target labels used from here on only)
    B = a.boot
    main_rows, abl_rows, pair_rows, details = [], [], [], {}
    for t in a.targets:
        y = store.test_y[t]

        def meth(key, kind):
            runs = []
            for seed in SEEDS:
                r = R.get((t, seed, key))
                if r is not None:
                    runs.append(dict(seed=seed, pred=r["pred"].astype(float), score=r["U"], pi_bar=r["pi_bar"],
                                     em_hat=r["em_hat"], em_hit=r["em_hit"], k=r["k"]))
            return Method(key, VARIANTS[key][1], kind, runs)

        PM = meth("main", "pame")
        if not PM.runs:
            continue
        comps, bl = comps_of[t]
        orc = Method("ORACLE-threshold", "ORACLE best threshold on target test labels applied to U", "oracle",
                     [dict(seed=r["seed"], pred=oracle_threshold(y, r["score"]).astype(float), score=r["score"])
                      for r in PM.runs])
        for M in [PM] + comps + [orc]:
            row = dict(target=t, row=M.key, method=M.label, kind=M.kind, note=M.note)
            row.update(summarize(t, y, M, B) if M.runs else dict(macro_f1_mean=np.nan))
            main_rows.append(row)
            if M is not PM:
                pt = paired(t, y, PM, M, B)
                pair_rows.append(dict(target=t, comparison=f"PAME - {M.key}", comparator=M.label, kind=M.kind, **pt))
        for key in VARIANTS:
            if key == "main":
                continue
            M = meth(key, "ablation")
            row = dict(target=t, variant=key, condition=VARIANTS[key][0], method=VARIANTS[key][1])
            if M.runs:
                row.update(summarize(t, y, M, B))
                pt = paired(t, y, M, PM, B)
                row.update({"diff_vs_main": pt["diff"], "diff_lo": pt["d_lo"], "diff_hi": pt["d_hi"],
                            "p_vs_main": pt["p_item"], "p_vs_main_two_level": pt["p_two_level"]})
            else:
                row["macro_f1_mean"] = np.nan
            abl_rows.append(row)
        details[t] = {"best_label_free_single": bl,
                      "seeds": {str(seed): {k: R[(t, seed, k)]["calib"] | {} for k in ["main"] if (t, seed, k) in R}
                                for seed in SEEDS},
                      "pi_bar": PM.runs[0]["pi_bar"], "true_rate": float(y.mean()),
                      "k_star": {str(r["seed"]): r["k"] for r in PM.runs},
                      "A3_weights": {str(seed): dict(zip(R[(t, seed, "A3")]["sources"], R[(t, seed, "A3")]["weights"]))
                                     for seed in SEEDS if (t, seed, "A3") in R},
                      "A3_dev_auroc": {str(seed): dict(zip(R[(t, seed, "A3")]["sources"],
                                                           R[(t, seed, "A3")]["dev_auroc"]))
                                       for seed in SEEDS if (t, seed, "A3") in R},
                      "A2_calib": {str(seed): R[(t, seed, "A2")]["calib"] for seed in SEEDS if (t, seed, "A2") in R},
                      "A7_em": {str(seed): [R[(t, seed, "A7")]["em_hat"], R[(t, seed, "A7")]["em_hit"]]
                                for seed in SEEDS if (t, seed, "A7") in R},
                      "A8_calib": {str(seed): R[(t, seed, "A8")]["calib"] for seed in SEEDS if (t, seed, "A8") in R}}
    S = pd.DataFrame(main_rows); A = pd.DataFrame(abl_rows); PR = pd.DataFrame(pair_rows)
    # Holm across the four agglutinative targets for the two primary contrasts
    # (pre-declared family of m = 4 per contrast; a target without the comparison counts as p = 1, never dropped)
    PR = holm_primary(PR)
    if partial:
        for D_ in (S, A, PR):
            D_.insert(0, "PARTIAL", PARTIAL_TAG)
    if dry:
        for D_ in (S, A, PR):
            D_.insert(0, "DRY_RUN", DRY_TAG)
    S.round(4).to_csv(out_tab / f"{pfx}T17_pame.csv", index=False)
    A.round(4).to_csv(out_tab / f"{pfx}T17_pame_ablation.csv", index=False)
    PR.round(4).to_csv(out_tab / f"{pfx}T17_pame_paired.csv", index=False)
    meta = {"dry_run": DRY_TAG if dry else False, "partial": partial or False, "sources": {f"{s}:s{seed}": dict(
        test_run_id=r.test_run_id, dev_run_id=r.dev_run_id, eff_prior=r.eff_prior, complete=r.complete(),
        pairing=r.pairing)
        for (s, seed), r in sorted(store.src.items())}, "train_prior": store.train_prior, "notes": store.notes,
        "skipped": skipped, "targets": details, "boot": B}
    (out_pred / f"{pfx}pame_details.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    write_report(out_tab / f"{pfx}PAME_REPORT.md", store, S, A, PR, a, dry, skipped, time.time() - t0, partial)
    print(f"done ({time.time() - t0:.1f}s); tables in {out_tab}, predictions in {out_pred}")
    return 0


# ================================================================================================ report
FORMULATION = r"""
Notation. $\mathcal{L}=\{\mathrm{TR},\mathrm{KO},\mathrm{JA},\mathrm{FI},\mathrm{HU},\mathrm{EN}\}$; target $t$; sources
$\mathcal{S}_t=\mathcal{L}\setminus\{t\}$; for seed $k$, $p_s(x)$ is the positive-class probability of the XLM-R-base
model fine-tuned on language $s$, and
$$z_s(x)=\operatorname{logit}\big(\operatorname{clip}(p_s(x),10^{-6},1-10^{-6})\big).\tag{1}$$

**Step 1: transfer calibration (development sets only).** For every $s\in\mathcal{S}_t$, with
$\mathcal{C}_{s,t}=\mathcal{L}\setminus\{t,s\}$,
$$(a_s,b_s)=\arg\min_{a>0,\,b}\ \sum_{\ell\in\mathcal{C}_{s,t}}\sum_{i\in\mathcal{D}^{\mathrm{dev}}_\ell} w_i\Big[\log\big(1+e^{a z_s(x_i)+b}\big)-y_i\big(a z_s(x_i)+b\big)\Big],
\qquad w_i=\frac{1}{2\,|\mathcal{C}_{s,t}|\,n_{\ell,y_i}},\tag{2}$$
$$u_s(x)=a_s z_s(x)+b_s .\tag{3}$$
Each language carries total weight $1/|\mathcal{C}_{s,t}|$ and each class half of it, so $u_s$ estimates the balanced
log-likelihood ratio $\log p_s(x\mid y=1)/p_s(x\mid y=0)$ (reference prior $1/2$).

**Step 2: pooling.**
$$U(x)=\frac{1}{|\mathcal{S}_t|}\sum_{s\in\mathcal{S}_t}u_s(x).\tag{4}$$

**Step 3: operating point on the unlabelled target pool** $X_t=\{x_1,\dots,x_n\}$ (target test inputs, no labels).
$$\bar\pi_t=\frac{1}{|\mathcal{S}_t|}\sum_{\ell\in\mathcal{S}_t}\pi^{\mathrm{train}}_\ell,\qquad
q(x)=\sigma\big(U(x)+\operatorname{logit}\bar\pi_t\big).\tag{5}$$
With $q_{(1)}\ge\dots\ge q_{(n)}$ and $Q=\sum_i q_i$, for $k=0,\dots,n$:
$$\widehat{TP}_k=\sum_{j\le k}q_{(j)},\quad \widehat{FP}_k=k-\widehat{TP}_k,\quad \widehat{FN}_k=Q-\widehat{TP}_k,\quad
\widehat{TN}_k=n-Q-\widehat{FP}_k,\tag{6}$$
$$\widehat{\mathrm{MF1}}_k=\frac12\left(\frac{2\widehat{TP}_k}{2\widehat{TP}_k+\widehat{FP}_k+\widehat{FN}_k}+\frac{2\widehat{TN}_k}{2\widehat{TN}_k+\widehat{FN}_k+\widehat{FP}_k}\right),\qquad
k^\ast=\min\arg\max_k\widehat{\mathrm{MF1}}_k ,\tag{7}$$
and the $k^\ast$ items with the largest $q$ are predicted abusive.

**Ablations** (one change each): A1 $u_s=z_s-\operatorname{logit}\pi^{\mathrm{eff}}_s$ ($\pi^{\mathrm{eff}}_s=1/2$ for
class-weighted sources, else the training positive rate); A2 eq. (2) with $\mathcal{C}=\{s\}$ (own dev set);
A3 $U=\sum_s\omega_s u_s$, $\omega_s\propto\exp\{10\cdot\overline{\mathrm{AUROC}}^{\mathrm{dev}}_{s,\mathcal{C}_{s,t}}\}$;
A4 $U=\operatorname{logit}\big(|\mathcal{S}_t|^{-1}\sum_s\sigma(u_s)\big)$; A5 $\hat y=\mathbb{1}[q\ge 1/2]$;
A6 top $\lfloor\bar\pi_t n+\tfrac12\rceil$ items; A7 maximum-likelihood prior of Saerens et al. (2002),
$$\hat\pi_t=\arg\max_{\pi\in[0.05,0.95]}\sum_{i=1}^n\log\big(\pi e^{U(x_i)}+1-\pi\big),\tag{8}$$
the fixed point of $\pi\leftarrow n^{-1}\sum_i\sigma(U(x_i)+\operatorname{logit}\pi)$, followed by argmax of
$\sigma(U+\operatorname{logit}\hat\pi_t)$ (A7b: plug-in rule instead); A8 $\mathcal{S}_t=\{\mathrm{TR}\}$ (so
$\bar\pi_t=\pi^{\mathrm{train}}_{\mathrm{TR}}$) with eqs. (2)-(7); A9 $\hat y=\mathbb{1}[U(x)\ge 0]$ (no step 3).
ORACLE (analysis only): the top-$k$ cut of $U$ maximising Macro-F1 on the target test labels.
"""

DATA_TABLE = """| step | data read | target-language labels |
|---|---|---|
| 1 calibration (eq. 2) | DEV predictions + DEV labels of source model s on L \\ {t, s} | never |
| 2 pooling (eq. 4) | target TEST probabilities of the five source models | never |
| 3 prior (eq. 5) | TRAINING positive rates of the languages in S_t | never |
| 3 decision (eqs. 6-7) | q on the target TEST inputs | never |
| A2 calibration | DEV predictions + DEV labels of s on its own language s (also its checkpoint-selection set) | never |
| A3 weights | DEV AUROC of s on L \\ {t, s} | never |
| A7 prior (eq. 8) | q on the target TEST inputs | never |
| best label-free single source | DEV Macro-F1 of s on L \\ {t, s} (mean over seeds) | never |
| evaluation, oracle rows | target TEST labels | scoring only |
"""


def _f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def write_report(path, store, S, A, PR, a, dry, skipped, secs, partial=None):
    L = []
    if partial:
        L += [f"# PARTIAL OUTPUT: not the final PAME v2 tables\n", f"**{PARTIAL_TAG}.** Missing inputs:\n"]
        L += [f"- {w}" for w in partial] + [""]
    if dry:
        L += [f"# DRY RUN: PAME v2 code-path check\n", f"**{DRY_TAG}.** Every number below is computed with TEST "
              "predictions standing in for DEV predictions and must not be read, quoted or interpreted.\n"]
    else:
        L += ["# PAME v2: pre-declared Prior-Adapted Multi-source Ensemble (auto-generated by src/pame.py)\n"]
    L += [f"Targets: {', '.join(a.targets)}. Seeds: {SEEDS}. Bootstrap replicates: {a.boot}. Run time {secs:.0f} s.\n",
          "Training positive rates: " + ", ".join(f"{l}={store.train_prior[l]:.4f}" for l in LANGS) + ".\n",
          "Effective training priors (A1): " + ", ".join(
              f"{s}={r.eff_prior:.4f}" for (s, sd), r in sorted(store.src.items()) if sd == 42) + ".\n",
          "## Formulation\n", FORMULATION, "\n## Data used at each step\n", DATA_TABLE]
    if not dry:
        ver = [(k, r) for k, r in sorted(store.src.items()) if r.pairing.get("verified")]
        L += ["## Dev/test pairing of the source models\n",
              "Each source model's dev and test predictions were accepted only if (1) the run_ids match (TR: test "
              "run_id + `__devpred`), (2) the dev file was written after the test file (retrained runs: within "
              f"{MAX_PAIR_GAP_S / 3600:.0f} h, same process), (3) the model's own-language dev Macro-F1 recomputed "
              "from the dev file equals `best_dev_macro_f1` of its training log (|Δ| ≤ 1e-6), and (4) a retrained "
              "run's test file that is byte-identical to the pre-retraining copy in "
              "outputs/predictions_pre_retraining/ is accepted only if the pre-retraining log has the same "
              "`best_dev_macro_f1` (the deterministic retrain reproduced the original run); otherwise it is rejected "
              f"as a stale test file. Verified: {len(ver)} source runs.\n",
              "| source | seed | dev − test mtime (s) | own dev Macro-F1 (dev file) | best_dev_macro_f1 (log) | "
              "test file = pre-retraining copy |",
              "|---|---|---|---|---|---|"]
        L += [f"| {s} | {sd} | {r.pairing['dev_minus_test_mtime_s']:.0f} | {r.pairing['own_dev_macro_f1']:.5f} | "
              f"{r.pairing['log_best_dev_macro_f1']:.5f} | "
              f"{ {True: 'yes (reproduced)', False: 'no'}.get(r.pairing.get('identical_to_v1_test_file'), 'n/a (TR)')} |"
              for (s, sd), r in ver] + [""]
    if store.notes or skipped:
        L.append("## Availability notes\n")
        L += [f"- {n}" for n in store.notes] + [f"- skipped: {s}" for s in skipped]
        L.append("")
    L.append("## Main results and comparators\n")
    L.append("Macro-F1 is the mean ± sd over seeds; the 95% CI is an item bootstrap of the seed-averaged Macro-F1. "
             "Δ and p: paired item bootstrap PAME minus row (identical resamples), on the seeds both methods have "
             "(seed-indexed rows; Gemma and the frozen probes have one run, compared with every PAME seed). "
             "'—' = predictions not present.\n")
    for t in a.targets:
        q = S[S.target == t]
        if q.empty:
            continue
        L.append(f"### {t}\n")
        L.append("| method | Macro-F1 | 95% CI | AUROC | AP | FPR | FNR | pred.+ rate | true rate | π̄_t | Δ PAME−row | p (item) | p (seed×item) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in q.iterrows():
            pr = PR[(PR.target == t) & (PR.comparison == f"PAME - {r['row']}")]
            if pd.isna(r.get("macro_f1_mean")):
                L.append(f"| {r['method']} | — | — | — | — | — | — | — | — | — | — | — | — |")
                continue
            dd = "" if pr.empty or pd.isna(pr['diff'].iloc[0]) else f"{pr['diff'].iloc[0]:+.3f}"
            p1 = "" if pr.empty else _f(pr['p_item'].iloc[0], 4)
            p2 = "" if pr.empty else _f(pr['p_two_level'].iloc[0], 4)
            L.append(f"| {r['method']} | {r['macro_f1_mean']:.3f} ± {r['macro_f1_sd']:.3f} | "
                     f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {_f(r.get('auroc'))} | {_f(r.get('ap'))} | "
                     f"{_f(r['fpr'])} | {_f(r['fnr'])} | {_f(r['pred_pos_rate'])} | {_f(r['true_rate'])} | "
                     f"{_f(r.get('pi_bar'))} | {dd} | {p1} | {p2} |")
        L.append("")
    L.append("## Primary contrasts (Holm across KO, JA, FI, HU within each contrast)\n")
    L.append("The Holm family is fixed at m = 4 per contrast; a target without the comparison enters as p = 1.\n")
    L.append("| target | contrast | Δ Macro-F1 | 95% CI | p (item) | p Holm | p (seed×item) | p Holm (seed×item) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in PR[PR.primary].iterrows():
        L.append(f"| {r.target} | {r.comparison} | {r['diff']:+.3f} | [{r.d_lo:+.3f}, {r.d_hi:+.3f}] | "
                 f"{_f(r.p_item, 4)} | {_f(r.p_holm, 4)} | {_f(r.p_two_level, 4)} | {_f(r.p_holm_two_level, 4)} |")
    L.append("\n## Ablations (Δ = ablation − main, paired item bootstrap)\n")
    L.append("| target | ablation | Macro-F1 | Δ vs main | p | pred.+ rate | true rate | EM prior (bound hits) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in A.iterrows():
        if pd.isna(r.get("macro_f1_mean")):
            L.append(f"| {r.target} | {r.method} | — | — | — | — | — | — |")
            continue
        em = "" if pd.isna(r.get("em_prior")) else f"{r['em_prior']:.3f} ({int(r['em_bound_hits'])}/{int(r['n_runs'])})"
        L.append(f"| {r.target} | {r.method} | {r.macro_f1_mean:.3f} ± {r.macro_f1_sd:.3f} | {r.diff_vs_main:+.3f} | "
                 f"{_f(r.p_vs_main, 4)} | {_f(r.pred_pos_rate)} | {_f(r.true_rate)} | {em} |")
    L.append("\nA2 calibrates each source on its own dev set, which was also used to select that model's checkpoint, "
             "so A2 is mildly optimistic; the main configuration does not share this because C_{s,t} excludes s.")
    L.append("\nORACLE rows choose a threshold or a source with the target's test labels; they are analysis-only "
             "upper references and are not methods. All other rows use no target labels except for scoring. "
             "p-values: two-sided bootstrap sign test, (count + 1)/(B + 1).")
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
