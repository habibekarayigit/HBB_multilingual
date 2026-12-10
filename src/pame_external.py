"""External validation of the FROZEN PAME configuration on three languages never used in the study design
(OffensEval 2020 Arabic AR, Danish DA, Greek GR; data/external/ext_eval.csv written by src/prepare_offenseval2020.py).

Nothing of PAME is changed. For an external target t (not in L = {TR, KO, JA, FI, HU, EN}) every study language is a
source, S_t = L, and the six single-source XLM-R-base models of seed k are combined exactly as in src/pame.py:

  Step 1  u_s = a_s z_s + b_s, (a_s, b_s) = eq. (2) of pame (pame.fit_bcts: bias-corrected temperature scaling,
          language- and class-balanced weights) fitted on the DEV predictions + DEV labels of model s on
          C_{s,t} = L \\ {t, s} = L \\ {s} (t is not a study language);
  Step 2  U = mean_s u_s (uniform log-linear pool over the six sources);
  Step 3  pibar = mean_{l in L} training positive rate of l (the values pame uses), q = sigmoid(U + logit pibar),
          plug-in expected-Macro-F1 rule (pame.plugin_decision) on the unlabelled target TEST inputs
          (transductive, as in the paper).
  Inductive variant: Steps 1-2 on the target's 'pool' inputs (500 OffensEval training texts, labels never read),
          k* by the plug-in rule on the pool, tau = midpoint of the k*-th and (k*+1)-th largest pool q
          (pame_supplementary.k_to_tau, as in E2a), every test item classified by q >= tau.

Comparators (none reads target labels): TR zero-shot at 0.5; best label-free single source (pame.best_label_free_single:
mean DEV Macro-F1 of the model's argmax on L \\ {s}, mean over seeds) at 0.5; naive ensemble (mean of the six raw
posteriors >= 0.5); majority vote (> half of the sources at 0.5, i.e. >= 4 of 6); prior-free naive ensemble + Step 3
(= ablation A1: U = mean_s [logit p_s - logit pi_eff(s)]); A6 quota (PAME q, top round(pibar n)); best label-free single
source + Steps 1+3 with PAME's anchor pibar. ORACLE (analysis only, uses the test labels): best top-k cut of U.

Statistics: per target and seed, mean +- sd over seeds; paired item bootstrap (B = 10000, identical resamples for all
methods; Step 3 re-run inside every replicate for every method that has a Step 3) and the seed x item two-level
version; primary family = {PAME - TR-ZS, PAME - best-LF-single} x {AR, DA, GR}, Holm m = 6; mean over the three
targets with a stratified bootstrap (independent resamples per target, replicate-wise mean).

Target labels: read from ext_eval.csv into `Gold` and used only in `evaluate*` (scoring) and the ORACLE row. The
'pool' labels are never read by the label-free analysis (counted in the data table of the report only); they are
read only by the separate label-budget section (E14/E8b, pool labels = the N-item label budget by design).

Inputs   data/external/ext_eval.csv (id,label,lang,split; the text column is never loaded)
         outputs/predictions_external/xlm-roberta-base__<L>__single_source__s<seed>__ext.csv (18 files)
         outputs/logs/<run_id>.json (ext and study training logs: model identity checks)
         outputs/predictions_dev_external/<run_id>.csv (only for a re-run that did NOT reproduce the study model:
           its own DEV predictions, accepted if its own-language dev Macro-F1 equals the re-run log's
           best_dev_macro_f1; they then replace the study dev file of that source/seed for Step 1 and the
           single-source selection in this analysis; reported in EXTERNAL_REPORT.md and T19 column
           dev_substituted_source)
         outputs/predictions_dev/, outputs/predictions/ via pame.load_store (dev predictions + verified pairing)
Outputs  outputs/tables/T19_external.csv, T19_external_paired.csv, T19_external_labels.csv (label-budget section),
         EXTERNAL_REPORT.md
         (PARTIAL_ prefix with --allow_partial when not all 18 external prediction files are present and verified)

Usage (from the repository root, CPU):  python src/pame_external.py [--ext ext1|ext2] [--B 10000] [--allow_partial]
  --ext ext2: sealed DE/PL set (GermEval 2018, PolEval 2019): ext2_eval.csv, *__ext2.csv predictions,
  predictions_dev_external2/, outputs T20_external2*.csv and EXTERNAL2_REPORT.md; adds the pre-registered E14-N50
  rows and primary family of EXT2_PREREG.md. The default ext1 reproduces the AR/DA/GR outputs.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pame as P2  # noqa: E402  (imported, not modified)
from pame import (BASE, LANGS, SEEDS, auroc, best_label_free_single, fit_bcts, holm, logit, mf1,  # noqa: E402
                     oracle_threshold, plugin_decision, pval, quantile_decision)
from common import LOGS, OUT, ROOT  # noqa: E402

EXT_DIR = OUT / "predictions_external"
TAB = OUT / "tables"
RNG_SEED = 20261209
F1_TOL = 1e-6
PARTIAL_TAG = "PARTIAL (not all 18 external prediction files present; not final results)"
# random-stream index of every external target (ext1 keeps AR = 0, DA = 1, GR = 2; ext2 continues)
RNG_IDX = {"AR": 0, "DA": 1, "GR": 2, "DE": 3, "PL": 4}
E14_PRIMARY_N = 50                     # ext2: label-light setting bootstrapped and tested (EXT2_PREREG.md)

# Per external set. ext1 = AR/DA/GR (strings reproduce the original outputs byte for byte); ext2 = sealed DE/PL set
# (evaluation fixed in outputs/tables/EXT2_PREREG.md before any DE/PL result was computed).
EXT_SETS = {
    "ext1": dict(targets=["AR", "DA", "GR"], file="ext_eval.csv", suffix="__ext", dev_dir="predictions_dev_external",
                 out="T19_external", report="EXTERNAL_REPORT.md", mean="MEAN3", tlist="AR, DA, GR",
                 tand="AR, DA and GR", nword="three",
                 desc="OffensEval 2020 sub-task A, NOT = 0, OFF = 1; never used in the study design",
                 pool_desc="500 OffensEval 2020 training items",
                 primary=["PAME - TR-ZS", "PAME - best-LF-single"],
                 holm_desc="PAME - {TR-ZS, best-LF-single} x {AR, DA, GR} (m = 6)",
                 primary_text="Primary family: PAME − TR-ZS and PAME − best-LF-single on AR, DA, GR, Holm m = 6",
                 e14_methods=False, prereg=None),
    "ext2": dict(targets=["DE", "PL"], file="ext2_eval.csv", suffix="__ext2", dev_dir="predictions_dev_external2",
                 out="T20_external2", report="EXTERNAL2_REPORT.md", mean="MEAN2", tlist="DE, PL", tand="DE and PL",
                 nword="two",
                 desc="SEALED second external set: German GermEval 2018 (OFFENSE = 1, OTHER = 0) and Polish PolEval "
                      "2019 Task 6 (harmful = 1); never used in the study design or in method development",
                 pool_desc="500 GermEval 2018 / PolEval 2019 training items",
                 primary=["PAME - TR-ZS", "PAME - best-LF-single", f"E14N{E14_PRIMARY_N}:PAME - NAIVE@0.5",
                          f"E14N{E14_PRIMARY_N}:PAME - E14N{E14_PRIMARY_N}:NAIVE"],
                 holm_desc=f"{{PAME - TR-ZS, PAME - best-LF-single, E14N{E14_PRIMARY_N}:PAME - NAIVE@0.5, "
                           f"E14N{E14_PRIMARY_N}:PAME - E14N{E14_PRIMARY_N}:NAIVE}} x {{DE, PL}} (m = 8)",
                 primary_text=f"Primary family (pre-registered in EXT2_PREREG.md): label-free PAME − TR-ZS, label-free "
                              f"PAME − best-LF-single, E14-N{E14_PRIMARY_N} PAME − naive ensemble (label-free, mean "
                              f"posterior >= 0.5) and E14-N{E14_PRIMARY_N} PAME − E14-N{E14_PRIMARY_N} naive ensemble "
                              f"(prior-free) on DE and PL, Holm m = 8. E14 rows (label-light; pool labels = the "
                              f"budget): {20} draws of N = {E14_PRIMARY_N} pool items x 3 seeds, the same draws as the "
                              f"label-budget section; in every bootstrap replicate the plug-in k* is re-run per draw "
                              f"with the draw's anchor fixed and the result averaged over the draws of a seed "
                              f"(inference conditional on the drawn label sets; their spread is in the label-budget "
                              f"section)",
                 e14_methods=True, prereg="EXT2_PREREG.md"),
}
CFG = {}
EXT_TARGETS, EXT_FILE, PRIMARY, MEANK = [], None, [], ""


def configure(name):
    global EXT_TARGETS, EXT_FILE, PRIMARY, MEANK, DEV_EXT_DIR
    CFG.clear(); CFG.update(EXT_SETS[name]); CFG["name"] = name
    EXT_TARGETS = list(CFG["targets"]); EXT_FILE = ROOT / "data" / "external" / CFG["file"]
    PRIMARY = list(CFG["primary"]); MEANK = CFG["mean"]; DEV_EXT_DIR = OUT / CFG["dev_dir"]
    assert not set(EXT_TARGETS) & set(LANGS)


def ext_rid(s, seed):
    return f"{BASE}__{s}__single_source__s{seed}{CFG['suffix']}"


# ================================================================================================ helpers copied from
# src/pame_supplementary.py (copied, not imported: that file may be edited concurrently). Identical arithmetic.
def k_to_tau(qs_desc, k):
    """Score threshold from a top-k cut: midpoint between the k-th and (k+1)-th largest score (pame_supplementary E2a)."""
    m = len(qs_desc)
    if k <= 0:
        return np.inf
    if k >= m:
        return -np.inf
    return 0.5 * (qs_desc[k - 1] + qs_desc[k])


def mf1_counts(tp, k, P, n):
    fp = k - tp; fn = P - tp; tn = n - P - fp
    with np.errstate(invalid="ignore", divide="ignore"):
        f1p = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f1n = np.where(2 * tn + fp + fn > 0, 2 * tn / (2 * tn + fp + fn), 0.0)
    return 0.5 * (f1p + f1n)


def plugin_k_rows(qs):
    """Row-wise plug-in k* (eq. 7) for rows of q sorted in decreasing order (same arithmetic as plugin_decision)."""
    m, n = qs.shape
    tp = np.concatenate([np.zeros((m, 1)), np.cumsum(qs, 1)], 1)
    Q = tp[:, -1:]; k = np.arange(n + 1)[None, :]
    fp = k - tp; fn = Q - tp; tn = (n - Q) - fp
    f1p = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    f1n = 2 * tn / np.maximum(2 * tn + fp + fn, 1e-12)
    return np.argmax(0.5 * (f1p + f1n), axis=1)


def eval_idx(y, idx, specs):
    """Macro-F1 on every resample (rows of idx) for every spec:
       ('fixed', pred)   predictions fixed on the full test set
       ('plugin', q)     Step 3 re-run on the resampled pool: k* recomputed, top-k* by q
       ('quota', q, k)   top-k by q on the resampled pool (k fixed by the quota)"""
    m, n = idx.shape
    Y = y[idx]; P = Y.sum(1)
    out, groups, sgroups = {}, {}, {}
    for name, sp in specs.items():
        if sp[0] == "fixed":
            Pr = sp[1][idx].astype(bool)
            out[name] = mf1_counts((Y.astype(bool) & Pr).sum(1), Pr.sum(1), P, n)
        elif sp[0] == "plugin_shift":
            sgroups.setdefault(id(sp[1]), []).append(name)
        else:
            groups.setdefault(id(sp[1]), []).append(name)
    # ('plugin_shift', L, c): plug-in re-run with q = sigmoid(L + c) (E14: anchor c = logit pi_hat fixed per draw).
    # q is strictly increasing in L, so one sort by L serves every c (exactness asserted where the spec is built).
    for names in sgroups.values():
        Lr = specs[names[0]][1][idx]
        o = np.argsort(-Lr, axis=1, kind="stable")
        ys = np.take_along_axis(Y, o, 1); Ls = np.take_along_axis(Lr, o, 1)
        cy = np.concatenate([np.zeros((m, 1)), np.cumsum(ys, 1)], 1)
        for name in names:
            ks = plugin_k_rows(expit(Ls + specs[name][2]))
            out[name] = mf1_counts(cy[np.arange(m), ks], ks, P, n)
    for names in groups.values():
        q = specs[names[0]][1]
        Qr = q[idx]
        o = np.argsort(-Qr, axis=1, kind="stable")
        ys = np.take_along_axis(Y, o, 1)
        cy = np.concatenate([np.zeros((m, 1)), np.cumsum(ys, 1)], 1)
        qs = None
        for name in names:
            sp = specs[name]
            if sp[0] == "plugin":
                if qs is None:
                    qs = np.take_along_axis(Qr, o, 1)
                ks = plugin_k_rows(qs)
            else:
                ks = np.full(m, int(sp[2]))
            out[name] = mf1_counts(cy[np.arange(m), ks], ks, P, n)
    return out


# ================================================================================================ data
class Ext:
    """External inputs WITHOUT labels: ids per (target, split) and source-model probabilities."""

    def __init__(self, ids):
        self.ids = ids                        # {(t, split): np.array of ids}
        self.prob = {}                        # {(s, seed): {(t, split): prob}}
        self.pred = {}                        # {(s, seed): {(t, 'test'): file argmax prediction}}
        self.evidence = {}                    # {(s, seed): dict}


class Gold:
    """Target TEST labels; read only by evaluation and the ORACLE row."""

    def __init__(self, y):
        self.y = y                            # {t: np.array int aligned to Ext.ids[(t, 'test')]}


def load_ext_inputs():
    d = pd.read_csv(EXT_FILE, usecols=["id", "label", "lang", "split"], dtype={"id": str})
    assert d["id"].is_unique, f"duplicate ids in {EXT_FILE.name}"
    counts = d.groupby(["lang", "split"])["label"].agg(n="size", n_pos="sum", pos_rate="mean").reset_index()
    ids, y = {}, {}
    for t in EXT_TARGETS:
        for sp in ["test", "pool"]:
            ids[(t, sp)] = d.loc[(d.lang == t) & (d.split == sp), "id"].to_numpy(str)
            assert len(ids[(t, sp)]), f"no {sp} items for {t}"
        y[t] = d.loc[(d.lang == t) & (d.split == "test"), "label"].to_numpy(int)     # test labels only
    del d                                                                             # pool labels never kept
    return Ext(ids), Gold(y), counts


DEV_EXT_DIR = OUT / "predictions_dev_external"


def substitute_dev(store, s, seed, rid, b_ext, log):
    """DEV predictions of a re-run model that did not reproduce the study model: outputs/predictions_dev_external/
    <rid>.csv, accepted only if its own-language dev Macro-F1 equals the re-run log's best_dev_macro_f1 (|Δ| ≤ 1e-6)
    and its gold column equals the study dev labels. Returns (ok, evidence incl. the pending SourceRun, reason)."""
    f = DEV_EXT_DIR / f"{rid}.csv"
    if not f.exists():
        return False, {}, f"{f.name} not found in {DEV_EXT_DIR.name}/"
    try:
        d = pd.read_csv(f, dtype={"id": str})
    except Exception as e:
        return False, {}, f"{f.name} unreadable ({type(e).__name__})"
    if set(d["run_id"].astype(str).unique()) != {rid} or set(d["split"].astype(str).unique()) != {"dev"} \
            or set(d["train_sources"].astype(str).unique()) != {s} or set(d["seed"].astype(int).unique()) != {seed}:
        return False, {}, "run_id / split / train_sources / seed columns of the dev file do not match"
    own = d[d.target_lang == s].drop_duplicates("id")
    own_f1 = float(f1_score(own["gold"].astype(int), own["pred"].astype(int), average="macro")) if len(own) else np.nan
    if not abs(own_f1 - b_ext) <= F1_TOL:
        return False, {}, f"own-language dev Macro-F1 of the file ({own_f1:.6f}) != re-run log ({b_ext:.6f})"
    dp, dpred = {}, {}
    for l in LANGS:
        h = d[d.target_lang == l].drop_duplicates("id").set_index("id")
        v = h["prob_pos"].reindex(store.dev_ids[l]).to_numpy(float)
        g = h["gold"].reindex(store.dev_ids[l]).to_numpy(float)
        if np.isnan(v).any():
            return False, {}, f"dev predictions for {l} incomplete"
        if not np.array_equal(g, store.dev_y[l].astype(float)):
            return False, {}, f"dev gold of {l} does not match data/"
        dp[l] = v; dpred[l] = h["pred"].reindex(store.dev_ids[l]).to_numpy(float)
    old = store.run(s, seed)
    eff = 0.5 if log.get("class_weights") is not None else store.train_prior[s]
    new = P2.SourceRun(s, seed, old.test_prob, dp, dpred, eff, old.test_run_id, rid,
                       {**old.pairing, "own_dev_macro_f1": own_f1, "substituted_dev_file": str(f)})
    return True, dict(dev_substituted=True, substitute_dev_file=f"{DEV_EXT_DIR.name}/{f.name}",
                      study_own_dev_macro_f1=old.pairing.get("own_dev_macro_f1"),
                      own_dev_macro_f1_dev_file=own_f1, study_eff_prior=old.eff_prior, eff_prior=eff,
                      _sub_run=new), ""


def verify_ext_model(store, s, seed, df):
    """Evidence that the external predictions come from the same trained model whose DEV predictions Step 1 uses.
    Returns (ok, evidence, reason)."""
    rid = ext_rid(s, seed)
    ev = dict(file=f"{rid}.csv")
    if set(df["run_id"].astype(str).unique()) != {rid}:
        return False, ev, f"run_id column {sorted(df['run_id'].astype(str).unique())} != {rid}"
    if set(df["seed"].astype(int).unique()) != {seed} or set(df["train_sources"].astype(str).unique()) != {s}:
        return False, ev, "seed / train_sources column does not match the file name"
    lp = LOGS / f"{rid}.json"
    if not lp.exists():
        return False, ev, f"log {lp.name} missing (run still in progress?)"
    j = json.loads(lp.read_text(encoding="utf-8")); a = j.get("args", {})
    if int(a.get("seed", -1)) != seed:
        return False, ev, "seed in the external log differs"
    r = store.run(s, seed)
    if r is None:
        return False, ev, "study dev/test predictions of this model not available or not verified by pame"
    ev["study_dev_run_id"] = r.dev_run_id
    ev["own_dev_macro_f1_dev_file"] = r.pairing.get("own_dev_macro_f1")
    if s == "TR":
        init = str(a.get("init") or "").replace("\\", "/").rstrip("/")
        ev["kind"] = "TR saved checkpoint, inference only"
        ev["init"] = init
        if not (init.endswith(f"models/{BASE}__TR__s{seed}") and a.get("eval_only")):
            return False, ev, f"TR external run is not eval-only from outputs/models/{BASE}__TR__s{seed}"
    else:
        ev["kind"] = "deterministic re-run of the original training command"
        if list(a.get("train") or []) != [s]:
            return False, ev, f"external run trained on {a.get('train')} (expected [{s}])"
        b_ext = j.get("best_dev_macro_f1")
        b_org = P2._log_best_dev_f1(LOGS / f"{r.test_run_id}.json")
        ev["ext_log_best_dev_macro_f1"] = b_ext; ev["study_log_best_dev_macro_f1"] = b_org
        if b_ext is None or b_org is None:
            return False, ev, "best_dev_macro_f1 missing in the re-run log or the study log"
        if abs(float(b_ext) - b_org) > F1_TOL:
            # The re-run did not reproduce the study model (GPU nondeterminism). Accepted only with the DEV
            # predictions of the re-run model itself, which then replace the study dev file for this source/seed.
            ok, sub, why = substitute_dev(store, s, seed, rid, float(b_ext), j)
            if not ok:
                return False, ev, (f"best_dev_macro_f1 of the re-run ({b_ext}) differs from the study log ({b_org}) "
                                   f"and no valid substitute dev file: {why}")
            ev.update(sub)
            ev["kind"] = "re-run NOT identical to the study model; its own dev predictions used (substitution)"
            ev["verified"] = True
            return True, ev, ""
        if ev["own_dev_macro_f1_dev_file"] is None or abs(float(b_ext) - ev["own_dev_macro_f1_dev_file"]) > F1_TOL:
            return False, ev, "re-run best_dev_macro_f1 differs from the own-language dev Macro-F1 in the dev file"
    ev["verified"] = True
    return True, ev, ""


def load_ext_predictions(store, ext, gold):
    """Reads every present external prediction file; returns (missing, rejected) lists."""
    missing, rejected = [], []
    for seed in SEEDS:
        for s in LANGS:
            f = EXT_DIR / f"{ext_rid(s, seed)}.csv"
            if not f.exists():
                missing.append(f.name)
                continue
            try:
                df = pd.read_csv(f, dtype={"id": str})
            except Exception as e:                       # file being written
                rejected.append(f"{f.name}: unreadable ({type(e).__name__})")
                continue
            ok, ev, why = verify_ext_model(store, s, seed, df)
            if not ok:
                rejected.append(f"{f.name}: {why}")
                continue
            prob, pred, bad = {}, {}, ""
            for t in EXT_TARGETS:
                for sp in ["test", "pool"]:
                    h = df[(df.target_lang == t) & (df.split == sp)].drop_duplicates("id").set_index("id")
                    v = h["prob_pos"].reindex(ext.ids[(t, sp)]).to_numpy(float)
                    if np.isnan(v).any():
                        bad = f"incomplete {t}/{sp} predictions ({int(np.isnan(v).sum())} missing)"
                        break
                    prob[(t, sp)] = v
                    if sp == "test":
                        pred[(t, sp)] = h["pred"].reindex(ext.ids[(t, sp)]).to_numpy(int)
                        # integrity only (file written against the same evaluation file); never used by a method
                        g = h["gold"].reindex(ext.ids[(t, sp)]).to_numpy(float)
                        if not np.array_equal(g, gold.y[t].astype(float)):
                            bad = f"gold column of {t}/test does not match {EXT_FILE.name}"
                            break
                if bad:
                    break
            if bad:
                rejected.append(f"{f.name}: {bad}")
                continue
            ev["argmax_equals_p_ge_0.5"] = bool(all(np.array_equal(pred[(t, 'test')], (prob[(t, 'test')] >= 0.5)
                                                                   .astype(int)) for t in EXT_TARGETS))
            sub = ev.pop("_sub_run", None)
            if sub is not None:                          # file fully accepted: use the re-run model's own dev file
                store.src[(s, seed)] = sub
            ext.prob[(s, seed)] = prob; ext.pred[(s, seed)] = pred; ext.evidence[(s, seed)] = ev
    return missing, rejected


# ================================================================================================ methods (no labels)
def calib_ext(store, s, seed):
    """Step 1 for an external target: eq. (2) on the DEV sets of L \\ {s} (the target is not a study language)."""
    C = [l for l in LANGS if l != s]
    assert not set(C) & set(EXT_TARGETS)
    r = store.run(s, seed)
    a, b = fit_bcts([logit(r.dev_prob[l]) for l in C], [store.dev_y[l] for l in C])
    return a, b, C


def run_methods(store, ext, t, pibar, bl, cal):
    """All methods for external target t, per seed. Reads source probabilities on the target inputs, DEV data of the
    study languages and their training rates; never target labels. Returns {key: {label, runs: [...]}}."""
    M = {}

    def add(key, label, run):
        M.setdefault(key, dict(label=label, runs=[]))["runs"].append(run)

    n = len(ext.ids[(t, "test")])
    kq = int(np.floor(pibar * n + 0.5))
    for seed in SEEDS:
        S = [s for s in LANGS if (s, seed) in ext.prob]
        if not S:
            continue
        zt = np.vstack([logit(ext.prob[(s, seed)][(t, "test")]) for s in S])
        zp = np.vstack([logit(ext.prob[(s, seed)][(t, "pool")]) for s in S])
        A = np.array([cal[(s, seed)][0] for s in S])[:, None]; Bc = np.array([cal[(s, seed)][1] for s in S])[:, None]
        U = (A * zt + Bc).mean(0)                                      # Steps 1-2 (uniform log-linear pool)
        q = expit(U + float(logit(pibar)))                             # Step 3 anchor
        pred, k = plugin_decision(q)                                   # Step 3 decision (transductive)
        meta = dict(seed=seed, sources="+".join(S), n_sources=len(S))
        add("PAME", "PAME (frozen; transductive Step 3 on the test inputs)",
            dict(**meta, pred=pred, score=U, rerun=("plugin", q), k=k, tau=np.nan))
        # inductive: k* on the unlabelled pool inputs, midpoint threshold on q, applied to test
        Up = (A * zp + Bc).mean(0); qp = expit(Up + float(logit(pibar)))
        _, kp = plugin_decision(qp)
        tau = k_to_tau(np.sort(qp)[::-1], kp)
        add("PAME-ind", "PAME inductive (k* on the unlabelled 'pool' inputs, tau = midpoint, q >= tau on test)",
            dict(**meta, pred=(q >= tau).astype(int), score=U, rerun=None, k=np.nan, k_pool=kp, tau=tau))
        # comparators
        if ("TR", seed) in ext.prob:
            p = ext.prob[("TR", seed)][(t, "test")]
            add("TR-ZS", "TR zero-shot XLM-R-base (file prediction, tau = 0.5)",
                dict(seed=seed, sources="TR", n_sources=1, pred=ext.pred[("TR", seed)][(t, "test")], score=p,
                     rerun=None))
        if bl and (bl, seed) in ext.prob:
            p = ext.prob[(bl, seed)][(t, "test")]
            add("best-LF-single", f"best label-free single source ({bl}; dev-selected) at 0.5",
                dict(seed=seed, sources=bl, n_sources=1, pred=(p >= 0.5).astype(int), score=p, rerun=None))
            a, b = cal[(bl, seed)][:2]
            ub = a * logit(p) + b; qb = expit(ub + float(logit(pibar)))
            pb, kb = plugin_decision(qb)
            add("best-LF+S13", f"best label-free single source ({bl}) + Steps 1+3, PAME anchor pibar",
                dict(seed=seed, sources=bl, n_sources=1, pred=pb, score=ub, rerun=("plugin", qb), k=kb))
        Pm = np.vstack([ext.prob[(s, seed)][(t, "test")] for s in S])
        add("NAIVE@0.5", "naive ensemble: mean of raw posteriors >= 0.5",
            dict(**meta, pred=(Pm.mean(0) >= 0.5).astype(int), score=Pm.mean(0), rerun=None))
        votes = (Pm >= 0.5).sum(0)
        add("MAJ@0.5", "majority vote at 0.5 (more than half of the sources; >= 4 of 6)",
            dict(**meta, pred=(2 * votes > len(S)).astype(int), score=votes / len(S), rerun=None))
        Upf = np.mean([logit(ext.prob[(s, seed)][(t, "test")]) - float(logit(store.run(s, seed).eff_prior))
                       for s in S], axis=0)
        qpf = expit(Upf + float(logit(pibar)))
        ppf, kpf = plugin_decision(qpf)
        add("A1", "prior-free naive ensemble + Step 3 (= ablation A1: u_s = z_s - logit pi_eff(s))",
            dict(**meta, pred=ppf, score=Upf, rerun=("plugin", qpf), k=kpf))
        p6, k6 = quantile_decision(q, pibar)
        assert k6 == kq
        add("A6", "A6 quota: PAME q, top round(pibar n) (k in the per-seed table)",
            dict(**meta, pred=p6, score=U, rerun=("quota", q, k6), k=k6))
    return M


# ================================================================================================ evaluation (labels)
def rng_for(t, chunk):
    return np.random.default_rng([RNG_SEED, 31, RNG_IDX[t], chunk])


def seed_draws(t, B, m):
    return np.random.default_rng([RNG_SEED, 37, RNG_IDX[t], m]).integers(0, m, (B, m))


def bootstrap(t, y, M, B, chunk=1000):
    """Identical item resamples for every method and seed. Per run: 'R' = Step 3 re-run inside the replicate (methods
    with a Step 3; = 'F' otherwise), 'F' = predictions fixed on the full test set."""
    specs = {}
    for k, m in M.items():
        for i, r in enumerate(m["runs"]):
            if "draws" in r:                   # label-light run: one spec per labelled draw, averaged per seed below
                for j, d in enumerate(r["draws"]):
                    specs[f"{k}|{i}|{j}|F"] = ("fixed", np.asarray(d["pred"], int))
                    specs[f"{k}|{i}|{j}|R"] = d["rerun"]
                continue
            specs[f"{k}|{i}|F"] = ("fixed", np.asarray(r["pred"], int))
            if r["rerun"] is not None:
                specs[f"{k}|{i}|R"] = r["rerun"]
    ident = eval_idx(y, np.arange(len(y))[None, :], {k: v for k, v in specs.items() if k.endswith("|R")})
    for k, v in ident.items():                 # engine check: re-run on the original sample = stored predictions
        assert abs(v[0] - mf1(y, specs[k[:-1] + "F"][1])) < 1e-12, f"bootstrap engine mismatch {k}"
    out = {k: np.empty(B) for k in specs}
    for c, st in enumerate(range(0, B, chunk)):
        mm = min(chunk, B - st)
        idx = rng_for(t, c).integers(0, len(y), (mm, len(y)))
        for k, v in eval_idx(y, idx, specs).items():
            out[k][st:st + mm] = v
    def rep(k, i, r, ver):
        if "draws" in r:
            return np.mean([out[f"{k}|{i}|{j}|{ver}"] for j in range(len(r["draws"]))], axis=0)
        return out.get(f"{k}|{i}|{ver}", out[f"{k}|{i}|F"])

    for k, m in M.items():
        m["seeds"] = [r["seed"] for r in m["runs"]]
        m["obs"] = [float(np.mean([mf1(y, d["pred"]) for d in r["draws"]])) if "draws" in r else mf1(y, r["pred"])
                    for r in m["runs"]]
        m["R"] = {"F": np.vstack([rep(k, i, r, "F") for i, r in enumerate(m["runs"])]),
                  "R": np.vstack([rep(k, i, r, "R") for i, r in enumerate(m["runs"])])}


def two_level(R, t):
    m, B = R.shape
    return R[0] if m == 1 else R[seed_draws(t, B, m).T, np.arange(B)].mean(0)


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def paired(t, A, Bm):
    """Δ = A − Bm on the seeds both have (seed k of every method uses the seed-k source models)."""
    common = sorted(set(A["seeds"]) & set(Bm["seeds"]))
    if not common:
        return None
    ia = [A["seeds"].index(s) for s in common]; ib = [Bm["seeds"].index(s) for s in common]
    obs = float(np.mean(np.asarray(A["obs"])[ia]) - np.mean(np.asarray(Bm["obs"])[ib]))
    out = dict(diff=obs, seeds_common=",".join(map(str, common)))
    for ver, tag in [("R", ""), ("F", "_fixed")]:
        RA, RB = A["R"][ver][ia], Bm["R"][ver][ib]
        d = RA.mean(0) - RB.mean(0); d2 = two_level(RA, t) - two_level(RB, t)
        lo, hi = ci(d); lo2, hi2 = ci(d2)
        out.update({f"d_lo{tag}": lo, f"d_hi{tag}": hi, f"p_item{tag}": pval(d), f"d2_lo{tag}": lo2,
                    f"d2_hi{tag}": hi2, f"p_two_level{tag}": pval(d2), f"_d{tag}": d, f"_d2{tag}": d2})
    return out


def run_metrics(y, r):
    if "draws" in r:                           # label-light run: metrics averaged over the labelled draws
        per = [run_metrics(y, dict(pred=d["pred"], score=r["score"])) for d in r["draws"]]
        return {x: float(np.mean([p_[x] for p_ in per])) for x in per[0]}
    p = np.asarray(r["pred"], int)
    return dict(macro_f1=mf1(y, p), auroc=auroc(y, r["score"]), pred_pos_rate=float(p.mean()),
                true_rate=float(y.mean()), fpr=float(((p == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)),
                fnr=float(((p == 0) & (y == 1)).sum() / max((y == 1).sum(), 1)))


METRICS = ["macro_f1", "auroc", "pred_pos_rate", "true_rate", "fpr", "fnr"]


# ================================================================================================ label budget (E14, E8b)
# Pre-specified on the study targets in src/pame_supplementary.py (run_e14 and the E8b block of main), copied here; the only
# difference is where the N labelled items come from: the external target's 'pool' split (500 OffensEval training
# items) instead of the study target's DEV set. Settings as in pame_supplementary: N in LABEL_BUDGETS, N_LABEL_DRAWS draws
# per (N, seed) without replacement, the SAME draws for every procedure and method.
LABEL_BUDGETS = [25, 50, 100, 200]
N_LABEL_DRAWS = 20
ANCHOR_GRID = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
LB_METHODS = ["PAME", "NAIVE", "BL+S1"]


def load_pool_labels():
    """Pool labels: read ONLY by the label-budget section (the N-item label budget, by design)."""
    d = pd.read_csv(EXT_FILE, usecols=["id", "label", "lang", "split"], dtype={"id": str})
    d = d[d.split == "pool"]
    return {t: d[d.lang == t].set_index("id")["label"] for t in EXT_TARGETS}


def e8b_cut(us, yl, score_test):
    """E8b (pame_supplementary): top-k cut maximising Macro-F1 on the N labelled items (smallest maximiser), threshold =
    midpoint of the k-th and (k+1)-th largest labelled score, every test item classified by score >= tau."""
    N = len(us)
    o = np.argsort(-us, kind="stable"); ys = yl[o]
    tp = np.concatenate([[0], np.cumsum(ys)])
    kb = int(np.argmax(mf1_counts(tp, np.arange(N + 1), ys.sum(), N)))
    return (score_test >= k_to_tau(us[o], kb)).astype(int)


def lb_scores(store, ext, t, seed, pibar, bl, cal):
    """Label-free scores of the three methods on the target test and pool inputs (no labels):
       PAME   U (Steps 1-2), E14 on U, E8b cut on U;
       NAIVE  E14 on the prior-free naive U_pf = mean_s [logit p_s - logit pi_eff(s)] (= A1), E8b cut on the naive
              ensemble score (mean raw posterior);
       BL+S1  dev-selected best single source + Step 1: u = a z + b; E14 on u, E8b cut on u."""
    S = LANGS
    out = {}
    for sp in ["test", "pool"]:
        z = {s: logit(ext.prob[(s, seed)][(t, sp)]) for s in S}
        U = np.mean([cal[(s, seed)][0] * z[s] + cal[(s, seed)][1] for s in S], axis=0)
        Upf = np.mean([z[s] - float(logit(store.run(s, seed).eff_prior)) for s in S], axis=0)
        pm = np.mean([ext.prob[(s, seed)][(t, sp)] for s in S], axis=0)
        ub = cal[(bl, seed)][0] * z[bl] + cal[(bl, seed)][1]
        out[sp] = {"PAME": (U, U), "NAIVE": (Upf, pm), "BL+S1": (ub, ub)}      # (E14 log-odds, E8b score)
    return out


def add_e14_methods(store, ext, t, M, pibar, bl, cal, pool_y, N):
    """ext2 only (EXT2_PREREG.md): E14 with N labelled pool items as bootstrapped rows of the main table. Per seed one
    run holding its N_LABEL_DRAWS draws (the same draws as the label-budget section); the bootstrap re-runs the plug-in
    rule per draw with the draw's anchor fixed and averages over the draws of a seed."""
    yp = pool_y[t].reindex(ext.ids[(t, "pool")]).to_numpy(int)
    labels = {"PAME": f"PAME E14: anchor from N = {N} labelled pool items (label-light)",
              "NAIVE": f"naive ensemble E14 (prior-free U_pf, anchor from N = {N} labelled pool items)",
              "BL+S1": f"best label-free single source ({bl}) + Step 1, E14 (N = {N})"}
    keys = {"PAME": f"E14N{N}:PAME", "NAIVE": f"E14N{N}:NAIVE", "BL+S1": f"E14N{N}:BL"}
    for sd in SEEDS:
        if any((s, sd) not in ext.prob for s in LANGS):
            continue
        sc = lb_scores(store, ext, t, sd, pibar, bl, cal)
        rng = np.random.default_rng([RNG_SEED, 8, 100 + RNG_IDX[t], N, sd])   # = label-budget section draws
        subs = [rng.choice(len(yp), N, replace=False) for _ in range(N_LABEL_DRAWS)]
        for m in LB_METHODS:
            Lt = sc["test"][m][0]
            draws = []
            for sub in subs:
                c = float(logit(float(yp[sub].mean())))
                q = expit(Lt + c)
                assert len(np.unique(q)) == len(np.unique(Lt)), "q ties not present in L (sort-by-L not exact)"
                pred, k = plugin_decision(q)
                draws.append(dict(pred=pred, k=k, rerun=("plugin_shift", Lt, c), anchor=float(yp[sub].mean())))
            M.setdefault(keys[m], dict(label=labels[m], runs=[]))["runs"].append(
                dict(seed=sd, sources=bl if m == "BL+S1" else "+".join(LANGS), n_sources=1 if m == "BL+S1" else 6,
                     draws=draws, pred=draws[0]["pred"], score=Lt, rerun=None,
                     k=float(np.mean([d["k"] for d in draws]))))


def label_budget_analysis(store, ext, gold, MS, pibar, bl, cal):
    pool_y = load_pool_labels()
    rows = []
    vals_all = {}                   # (proc, method, t, N) -> array over (seed, draw), same order for every target
    for t in EXT_TARGETS:
        y = gold.y[t]; n = len(y)
        yp = pool_y[t].reindex(ext.ids[(t, "pool")]).to_numpy(int)       # aligned to the pool scores
        npool = len(yp)
        sc = {sd: lb_scores(store, ext, t, sd, pibar, bl, cal) for sd in SEEDS}
        for i, sd in enumerate(SEEDS):                                      # consistency with the main analysis
            assert MS[t]["PAME"]["runs"][i]["seed"] == sd
            assert np.allclose(sc[sd]["test"]["PAME"][0], MS[t]["PAME"]["runs"][i]["score"], atol=1e-12)
            assert np.allclose(sc[sd]["test"]["NAIVE"][0], MS[t]["A1"]["runs"][i]["score"], atol=1e-12)
            assert np.allclose(sc[sd]["test"]["BL+S1"][0], MS[t]["best-LF+S13"]["runs"][i]["score"], atol=1e-12)
        # label-free references (0 labels), per seed
        ref = {"PAME": [mf1(y, r["pred"]) for r in MS[t]["PAME"]["runs"]],
               "NAIVE": [mf1(y, r["pred"]) for r in MS[t]["A1"]["runs"]],
               "BL+S1": [mf1(y, r["pred"]) for r in MS[t]["best-LF+S13"]["runs"]]}
        ref_lab = {"PAME": "PAME (pibar anchor)", "NAIVE": "prior-free naive + Step 3 (A1)",
                   "BL+S1": f"{bl} + Steps 1+3 (pibar anchor)"}
        for N in LABEL_BUDGETS:
            assert N < npool
            V = {(p, m): [] for p in ["E14", "E8b"] for m in LB_METHODS}
            R = {m: [] for m in LB_METHODS}; A = []; D = {m: [] for m in LB_METHODS}
            for i, sd in enumerate(SEEDS):
                rng = np.random.default_rng([RNG_SEED, 8, 100 + RNG_IDX[t], N, sd])   # same draws for all
                for _ in range(N_LABEL_DRAWS):
                    sub = rng.choice(npool, N, replace=False)
                    yl = yp[sub]; pih = float(yl.mean()); A.append(pih)
                    for m in LB_METHODS:
                        Lt, St = sc[sd]["test"][m]; _, Sp = sc[sd]["pool"][m]
                        pred, k = plugin_decision(expit(Lt + float(logit(pih))))       # E14
                        f = mf1(y, pred)
                        V[("E14", m)].append(f); R[m].append(k / n); D[m].append(f - ref[m][i])
                        V[("E8b", m)].append(mf1(y, e8b_cut(Sp[sub], yl, St)))           # E8b
            for (p, m), v in V.items():
                v = np.asarray(v); vals_all[(p, m, t, N)] = v
                pv = np.asarray(V[(p, "PAME")])
                row = dict(analysis=p, method=m, target=t, N=N, n_pool=npool, n_values=len(v),
                           mf1_mean=v.mean(), mf1_p2_5=np.percentile(v, 2.5), mf1_p97_5=np.percentile(v, 97.5),
                           pame_minus_method_mean=(pv - v).mean(), pame_minus_method_p2_5=np.percentile(pv - v, 2.5),
                           pame_minus_method_p97_5=np.percentile(pv - v, 97.5),
                           label_free_ref=float(np.mean(ref[m])), label_free_ref_method=ref_lab[m],
                           true_test_rate=float(y.mean()))
                if p == "E14":
                    d = np.asarray(D[m])
                    row.update(anchor_mean=np.mean(A), anchor_p2_5=np.percentile(A, 2.5),
                               anchor_p97_5=np.percentile(A, 97.5), pred_rate_mean=np.mean(R[m]),
                               diff_vs_label_free_mean=d.mean(), diff_vs_label_free_p2_5=np.percentile(d, 2.5),
                               diff_vs_label_free_p97_5=np.percentile(d, 97.5))
                rows.append(row)
        # anchor-sensitivity diagnostic (analysis only): PAME with fixed anchors, plug-in rule unchanged
        for an in ANCHOR_GRID + ["pibar"]:
            pa = pibar if an == "pibar" else an
            f, rt = [], []
            for sd in SEEDS:
                pred, k = plugin_decision(expit(sc[sd]["test"]["PAME"][0] + float(logit(pa))))
                f.append(mf1(y, pred)); rt.append(k / n)
            if an == "pibar":
                assert np.allclose(f, ref["PAME"])
            rows.append(dict(analysis="anchor_grid", method="PAME", target=t, anchor=pa,
                             anchor_label="pibar (label-free PAME)" if an == "pibar" else "fixed",
                             n_values=len(f), mf1_mean=np.mean(f), mf1_sd=np.std(f, ddof=1), pred_rate_mean=np.mean(rt),
                             true_test_rate=float(y.mean()), per_seed_mf1=";".join(f"{s}:{x:.4f}" for s, x in
                                                                                     zip(SEEDS, f))))
    # mean over the three targets: value of draw j (same seed, same draw index) averaged over targets
    LB = pd.DataFrame(rows)
    for p in ["E14", "E8b"]:
        for m in LB_METHODS:
            for N in LABEL_BUDGETS:
                v = np.mean([vals_all[(p, m, t, N)] for t in EXT_TARGETS], axis=0)
                pv = np.mean([vals_all[(p, "PAME", t, N)] for t in EXT_TARGETS], axis=0)
                q = LB[(LB.analysis == p) & (LB.method == m) & (LB.N == N)]
                row = dict(analysis=p, method=m, target=MEANK, N=N, n_values=len(v), mf1_mean=v.mean(),
                           mf1_p2_5=np.percentile(v, 2.5), mf1_p97_5=np.percentile(v, 97.5),
                           pame_minus_method_mean=(pv - v).mean(), pame_minus_method_p2_5=np.percentile(pv - v, 2.5),
                           pame_minus_method_p97_5=np.percentile(pv - v, 97.5),
                           label_free_ref=q.label_free_ref.mean(), label_free_ref_method=q.label_free_ref_method.iloc[0],
                           true_test_rate=q.true_test_rate.mean())
                if p == "E14":
                    row.update(anchor_mean=q.anchor_mean.mean(), pred_rate_mean=q.pred_rate_mean.mean(),
                               diff_vs_label_free_mean=q.diff_vs_label_free_mean.mean())
                LB = pd.concat([LB, pd.DataFrame([row])], ignore_index=True)
    g = LB[LB.analysis == "anchor_grid"].groupby("anchor", sort=False)
    ag = g.agg(mf1_mean=("mf1_mean", "mean"), pred_rate_mean=("pred_rate_mean", "mean"),
               true_test_rate=("true_test_rate", "mean"), anchor_label=("anchor_label", "first")).reset_index()
    ag["analysis"] = "anchor_grid"; ag["method"] = "PAME"; ag["target"] = MEANK
    return pd.concat([LB, ag], ignore_index=True)


def label_budget_report(LB, bl, pibar, pfx):
    mname = {"PAME": "PAME", "NAIVE": "naive ensemble", "BL+S1": f"{bl} + Step 1"}
    L = ["", "---", "", "# Additional section: label-budget procedures and anchor sensitivity (pool labels used by "
         "design)\n",
         f"This section is separate from the label-free analysis above and changes none of its numbers (data: "
         f"{pfx}{CFG['out']}_labels.csv). It applies the two label-budget procedures defined on the study targets in "
         "src/pame_supplementary.py before the external results existed (E14 and E8b; logic copied verbatim), with the N "
         f"labelled target items drawn from the external target's 'pool' split ({CFG['pool_desc']}) "
         "instead of the study target's DEV set. Here, and only here, pool labels are read: they are the label "
         "budget. Test labels are used only for scoring.\n",
         f"- Draws: N in {LABEL_BUDGETS}; {N_LABEL_DRAWS} draws without replacement per (N, seed) x 3 seeds = 60 "
         "values per cell; the SAME draws for every procedure and method (paired).",
         "- **E14** (anchor from N labels): pi_hat = positive rate of the N labelled items (logit clipped at 1e-6), "
         "q = sigmoid(L + logit pi_hat), plug-in top-k* rule on the unlabelled test inputs, otherwise unchanged. "
         "L = U for PAME; for the naive ensemble its prior-free version L = mean_s [logit p_s − logit pi_eff(s)] (as "
         f"A1); for the dev-selected single source ({bl}) + Step 1, L = u = a z + b.",
         "- **E8b** (cut tuned on N labels): the top-k cut of the method's score on the N labelled pool items that "
         "maximises their Macro-F1 (smallest maximiser), tau = midpoint of the k-th and (k+1)-th largest labelled "
         "score, test item positive iff score >= tau. Score = U for PAME, the mean raw posterior for the naive "
         f"ensemble, u for {bl} + Step 1.",
         "- Reported: mean and 2.5/97.5 percentiles over draws x seeds; 'PAME − method' is the paired difference on "
         "the same draw (same procedure, same N); 'Δ vs 0 labels' (E14) is the difference to the same method's "
         "label-free counterpart with the pibar anchor of the same seed (PAME; A1 for the naive ensemble; "
         f"{bl} + Steps 1+3). {MEANK}: for each (seed, draw index) the mean over {CFG['tlist']}, then mean and "
         "percentiles over the 60 values.\n"]
    for p, title in [("E14", "E14: anchor estimated from N labelled pool items"),
                     ("E8b", "E8b: cut on the score tuned on N labelled pool items")]:
        L += [f"## {title}\n"]
        if p == "E14":
            L += ["| target | N | method | anchor pi_hat (2.5–97.5%) | Macro-F1 | 2.5–97.5% | pred.+ rate | true rate | "
                  "0 labels | Δ vs 0 labels (2.5–97.5%) | PAME − method (2.5–97.5%) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        else:
            L += ["| target | N | method | Macro-F1 | 2.5–97.5% | 0 labels (label-free counterpart) | "
                  "PAME − method (2.5–97.5%) |", "|---|---|---|---|---|---|---|"]
        q = LB[LB.analysis == p]
        for t in EXT_TARGETS + [MEANK]:
            for N in LABEL_BUDGETS:
                for m in LB_METHODS:
                    r = q[(q.target == t) & (q.N == N) & (q.method == m)].iloc[0]
                    pm = "" if m == "PAME" else (f"{r.pame_minus_method_mean:+.3f} ([{r.pame_minus_method_p2_5:+.3f}, "
                                                 f"{r.pame_minus_method_p97_5:+.3f}])")
                    if p == "E14":
                        an = f"{r.anchor_mean:.3f}" + ("" if t == MEANK else
                                                       f" ([{r.anchor_p2_5:.3f}, {r.anchor_p97_5:.3f}])")
                        dl = f"{r.diff_vs_label_free_mean:+.3f}" + ("" if t == MEANK else (
                            f" ([{r.diff_vs_label_free_p2_5:+.3f}, {r.diff_vs_label_free_p97_5:+.3f}])"))
                        L.append(f"| {t} | {N} | {mname[m]} | {an} | {r.mf1_mean:.3f} | [{r.mf1_p2_5:.3f}, "
                                 f"{r.mf1_p97_5:.3f}] | {r.pred_rate_mean:.3f} | {r.true_test_rate:.3f} | "
                                 f"{r.label_free_ref:.3f} | {dl} | {pm} |")
                    else:
                        L.append(f"| {t} | {N} | {mname[m]} | {r.mf1_mean:.3f} | [{r.mf1_p2_5:.3f}, "
                                 f"{r.mf1_p97_5:.3f}] | {r.label_free_ref:.3f} | {pm} |")
        L.append("")
    L += ["## Anchor sensitivity of PAME (analysis only)\n",
          f"PAME Macro-F1 (mean over 3 seeds) with the anchor fixed at each value instead of pibar = {pibar:.4f}; Steps "
          "1-2 and the plug-in rule unchanged. Analysis only: no fixed anchor is a method, and the true test rate is "
          "shown for interpretation.\n",
          "| target | true test rate | " + " | ".join(f"anchor {a:g}" for a in ANCHOR_GRID) +
          f" | pibar {pibar:.3f} (PAME) |", "|---|---|" + "---|" * (len(ANCHOR_GRID) + 1)]
    g = LB[LB.analysis == "anchor_grid"]
    for t in EXT_TARGETS + [MEANK]:
        q = g[g.target == t]
        cells = [f"{q[np.isclose(q.anchor, a)].mf1_mean.iloc[0]:.3f} ({q[np.isclose(q.anchor, a)].pred_rate_mean.iloc[0]:.3f})"
                 for a in ANCHOR_GRID + [pibar]]
        L.append(f"| {t} | {q.true_test_rate.iloc[0]:.3f} | " + " | ".join(cells) + " |")
    L.append("\nCells: Macro-F1 (predicted positive rate).")
    return L


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--allow_partial", action="store_true",
                    help="run on the external prediction files that exist (outputs prefixed PARTIAL_)")
    ap.add_argument("--ext", choices=sorted(EXT_SETS), default="ext1",
                    help="ext1 = AR/DA/GR (T19_*, EXTERNAL_REPORT.md); ext2 = sealed DE/PL set (T20_external2*, "
                         "EXTERNAL2_REPORT.md; evaluation fixed in EXT2_PREREG.md)")
    a = ap.parse_args(argv)
    configure(a.ext)
    t0 = time.time()
    store = P2.load_store(False)               # study dev/test predictions, verified dev/test pairing, train rates
    ext, gold, counts = load_ext_inputs()
    bl_study = best_label_free_single(store, EXT_TARGETS[0])       # study dev files only (for the report)
    missing, rejected = load_ext_predictions(store, ext, gold)    # may substitute a re-run model's dev file
    if missing or rejected:
        msg = (f"{18 - len(missing) - len(rejected)} of 18 external prediction files present and verified.\n"
               + (f"Missing ({len(missing)}):\n  " + "\n  ".join(missing) + "\n" if missing else "")
               + (f"Rejected ({len(rejected)}):\n  " + "\n  ".join(rejected) + "\n" if rejected else ""))
        if not a.allow_partial:
            print("PAME external validation not run: not all 18 external prediction files are present.\n" + msg
                  + f"Directory: {EXT_DIR}\nRe-run when they exist, or pass --allow_partial (PARTIAL_ outputs).")
            return 2
        print("PARTIAL run. " + msg)
        if not ext.prob:
            print("No usable external prediction file; nothing to compute.")
            return 2
    partial = bool(missing or rejected)
    pfx = "PARTIAL_" if partial else ""
    for n_ in store.notes:
        print("note (pame.load_store):", n_)

    # ------------------------------------------------ frozen settings (identical to pame)
    pibar = float(np.mean([store.train_prior[l] for l in LANGS]))
    bl, bl_scores = best_label_free_single(store, EXT_TARGETS[0])    # dev-only; identical for every external target
    for t in EXT_TARGETS[1:]:
        assert best_label_free_single(store, t)[0] == bl
    cal = {(s, seed): calib_ext(store, s, seed) for (s, seed) in ext.prob}
    print(f"pibar = {pibar:.4f}; best label-free single source = {bl}; calibrations = {len(cal)} "
          f"({time.time() - t0:.1f}s)", flush=True)

    # ------------------------------------------------ methods (no target labels), then evaluation
    pool_y = load_pool_labels() if CFG["e14_methods"] else None    # ext2: label budget of the E14 rows only
    MS, rows, prow = {}, [], []
    for t in EXT_TARGETS:
        M = run_methods(store, ext, t, pibar, bl, cal)
        if CFG["e14_methods"] and "PAME" in M:                       # ext2: label-light rows (pool labels = budget)
            add_e14_methods(store, ext, t, M, pibar, bl, cal, pool_y, E14_PRIMARY_N)
        y = gold.y[t]                                                # labels from here on (scoring / oracle only)
        if "PAME" in M:
            M["ORACLE"] = dict(label="ORACLE best top-k cut of U on the target TEST labels (analysis only)",
                               runs=[dict(seed=r["seed"], sources=r["sources"], n_sources=r["n_sources"],
                                          pred=oracle_threshold(y, r["score"]), score=r["score"], rerun=None)
                                     for r in M["PAME"]["runs"]])
        bootstrap(t, y, M, a.B)
        MS[t] = M
        def subst(r):
            return ",".join(f"{x} s{r['seed']}" for x in r["sources"].split("+")
                            if ext.evidence.get((x, r["seed"]), {}).get("dev_substituted"))

        for k, m in M.items():
            per = []
            for i, r in enumerate(m["runs"]):
                mt = run_metrics(y, r)
                per.append(mt)
                rows.append(dict(level="seed", target=t, row=k, method=m["label"], seed=r["seed"],
                                 sources=r["sources"], n_sources=r["n_sources"], **mt, k=r.get("k", np.nan), k_pool=r.get("k_pool", np.nan),
                                 tau=r.get("tau", np.nan), n_test=len(y), dev_substituted_source=subst(r)))
            Rv = m["R"]["R"].mean(0)
            lo, hi = ci(Rv)
            rows.append(dict(level="mean_over_seeds", target=t, row=k, method=m["label"],
                             seed=",".join(map(str, m["seeds"])), sources=";".join(sorted({r["sources"] for r in m["runs"]})),
                             n_sources=np.mean([r["n_sources"] for r in m["runs"]]), n_seeds=len(per),
                             **{x: float(np.nanmean([p[x] for p in per])) for x in METRICS},
                             macro_f1_sd=float(np.std([p["macro_f1"] for p in per], ddof=1)) if len(per) > 1 else np.nan,
                             ci_low=lo, ci_high=hi, k=np.mean([r.get("k", np.nan) for r in m["runs"]]),
                             tau=np.mean([r.get("tau", np.nan) for r in m["runs"]]), n_test=len(y),
                             dev_substituted_source=";".join(x for x in (subst(r) for r in m["runs"]) if x)))
        for A_ in ["PAME", "PAME-ind"] + ([f"E14N{E14_PRIMARY_N}:PAME"] if CFG["e14_methods"] else []):
            if A_ not in M:
                continue
            for k in M:
                if k == A_ or (A_ == "PAME-ind" and k == "PAME"):
                    continue
                ps = paired(t, M[A_], M[k])
                if ps:
                    prow.append(dict(target=t, comparison=f"{A_} - {k}", comparator=M[k]["label"],
                                     **{x: v for x, v in ps.items()}))
        print(f"{t}: {len(M)} methods, n_test = {len(y)} ({time.time() - t0:.1f}s)", flush=True)

    # ------------------------------------------------ mean over the three external targets (stratified bootstrap)
    TG = [t for t in EXT_TARGETS if t in MS]
    for k in sorted({k for t in TG for k in MS[t]}, key=lambda x: list(MS[TG[0]]).index(x) if x in MS[TG[0]] else 99):
        if not all(k in MS[t] for t in TG) or len(TG) < len(EXT_TARGETS):
            continue
        Rv = np.mean([MS[t][k]["R"]["R"].mean(0) for t in TG], axis=0)
        lo, hi = ci(Rv)
        sub = [r for r in rows if r["level"] == "mean_over_seeds" and r["row"] == k and r["target"] in TG]
        rows.append(dict(level="mean_over_targets", target=MEANK, row=k, method=MS[TG[0]][k]["label"],
                         **{x: float(np.mean([r[x] for r in sub])) for x in METRICS}, ci_low=lo, ci_high=hi,
                         n_seeds=";".join(f"{r['target']}:{r['n_seeds']}" for r in sub)))
    if len(TG) == len(EXT_TARGETS):
        for comp in sorted({p["comparison"] for p in prow}, key=[p["comparison"] for p in prow].index):
            ps = [p for p in prow if p["comparison"] == comp]
            if len(ps) < len(TG):
                continue
            row = dict(target=MEANK, comparison=comp, comparator=ps[0]["comparator"],
                       diff=float(np.mean([p["diff"] for p in ps])),
                       seeds_common=";".join(f"{p['target']}:{p['seeds_common']}" for p in ps))
            for tag in ["", "_fixed"]:
                d = np.mean([p[f"_d{tag}"] for p in ps], axis=0); d2 = np.mean([p[f"_d2{tag}"] for p in ps], axis=0)
                row.update({f"d_lo{tag}": ci(d)[0], f"d_hi{tag}": ci(d)[1], f"p_item{tag}": pval(d),
                            f"d2_lo{tag}": ci(d2)[0], f"d2_hi{tag}": ci(d2)[1], f"p_two_level{tag}": pval(d2)})
            prow.append(row)
    S = pd.DataFrame(rows)
    PR = pd.DataFrame(prow).drop(columns=[c for c in ["_d", "_d2", "_d_fixed", "_d2_fixed"] if c in
                                          pd.DataFrame(prow).columns])
    # ------------------------------------------------ Holm over the pre-declared primary family (CFG["primary"])
    PR["primary"] = PR.comparison.isin(PRIMARY) & PR.target.isin(EXT_TARGETS)
    fam = [(c, t) for c in PRIMARY for t in EXT_TARGETS]
    for col, out in [("p_item", "p_holm"), ("p_two_level", "p_holm_two_level")]:
        pv = []
        for c, t in fam:
            m = (PR.comparison == c) & (PR.target == t)
            pv.append(float(PR.loc[m, col].iloc[0]) if m.any() else np.nan)
        adj = holm(np.array(pv))                   # missing p counted as 1, family size fixed
        PR[out] = np.nan
        for (c, t), v in zip(fam, adj):
            PR.loc[(PR.comparison == c) & (PR.target == t), out] = v
    PR["holm_family"] = np.where(PR.primary, CFG["holm_desc"], "")
    if partial:
        S.insert(0, "PARTIAL", PARTIAL_TAG); PR.insert(0, "PARTIAL", PARTIAL_TAG)
    TAB.mkdir(parents=True, exist_ok=True)
    S.round(6).to_csv(TAB / f"{pfx}{CFG['out']}.csv", index=False)
    PR.round(6).to_csv(TAB / f"{pfx}{CFG['out']}_paired.csv", index=False)
    write_report(TAB / f"{pfx}{CFG['report']}", store, ext, counts, S, PR, pibar, bl, bl_scores, bl_study, cal,
                 missing, rejected, a.B, time.time() - t0)
    # ------------------------------------------------ separate section: label-budget procedures (E14, E8b) and the
    # anchor-sensitivity diagnostic. Computed after, and independently of, everything above (no number above changes).
    LB = label_budget_analysis(store, ext, gold, MS, pibar, bl, cal)
    if partial:
        LB.insert(0, "PARTIAL", PARTIAL_TAG)
    LB.round(6).to_csv(TAB / f"{pfx}{CFG['out']}_labels.csv", index=False)
    with open(TAB / f"{pfx}{CFG['report']}", "a", encoding="utf-8") as fh:
        fh.write("\n".join(label_budget_report(LB, bl, pibar, pfx)) + "\n")
    print(f"done ({time.time() - t0:.1f}s): " + ", ".join(str(TAB / (pfx + x)) for x in [
        CFG['out'] + '.csv', CFG['out'] + '_paired.csv', CFG['out'] + '_labels.csv', CFG['report']]))
    return 0


# ================================================================================================ report
def _f(x, d=3, sign=False):
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _p(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"


def write_report(path, store, ext, counts, S, PR, pibar, bl, bl_scores, bl_study, cal, missing, rejected, B, secs):
    L = []
    if missing or rejected:
        L += ["# PARTIAL OUTPUT: not the final external-validation tables\n",
              f"**{PARTIAL_TAG}.** Rows below use only the source models whose external predictions exist; PAME rows "
              "then pool fewer than six sources (column 'sources'), and comparators whose model is missing are "
              "absent. These numbers must not be reported.\n"]
        L += [f"- missing: {m}" for m in missing] + [f"- rejected: {r}" for r in rejected] + [""]
    L += ["# External validation of the frozen PAME configuration (auto-generated by src/pame_external.py)\n",
          f"Targets: {', '.join(EXT_TARGETS)} ({CFG['desc']}"
          f"). Sources: all six study languages {', '.join(LANGS)}; seeds {SEEDS}. Bootstrap B = {B}. "
          f"Run time {secs:.0f} s.\n",
          f"## Data (data/external/{EXT_FILE.name})\n",
          "| language | split | n | positives | positive rate | role |", "|---|---|---|---|---|---|"]
    for _, r in counts.iterrows():
        role = "scored (labels read only for evaluation and the ORACLE row)" if r.split == "test" else (
            "unlabelled pool for the inductive variant (labels not read by the label-free analysis; used only as the "
            "label budget in the separate section at the end)")
        L.append(f"| {r.lang} | {r.split} | {int(r.n)} | {int(r.n_pos)} | {r.pos_rate:.3f} | {role} |")
    L += ["", "## Procedure (frozen; no setting changed)\n",
          "PAME is applied exactly as specified in src/pame.py (equations (1)-(8) of the study report) with the "
          "external language as target and S_t = L = {TR, KO, JA, FI, HU, EN}. No hyperparameter, weight, anchor, "
          "calibration set rule, decision rule, clipping constant or bootstrap convention was changed or tuned; the "
          "functions are imported from src/pame.py (fit_bcts, plugin_decision, quantile_decision, "
          "best_label_free_single, oracle_threshold, holm, pval) or copied verbatim from src/pame_supplementary.py "
          "(k_to_tau, the re-run bootstrap engine).\n",
          f"- Step 1 (eq. 2): for each source s and seed k, (a_s, b_s) fitted on the DEV predictions and DEV labels of "
          f"model (s, k) on C_s = L \\ {{s}} (five study languages; the target is not a study language), language- "
          f"and class-balanced weights w_i = 1 / (2 |C_s| n_(l, y_i)).",
          "- Step 2 (eq. 4): U = mean of the six u_s (uniform log-linear pool).",
          f"- Step 3 (eqs. 5-7): pibar = mean training positive rate of the six source languages = {pibar:.4f} ("
          + ", ".join(f"{l} {store.train_prior[l]:.4f}" for l in LANGS) + "); q = sigmoid(U + logit pibar); "
          "plug-in expected-Macro-F1 top-k* rule on the unlabelled target TEST inputs (transductive, as in the "
          "paper).",
          "- Inductive variant: Steps 1-2 on the 500 'pool' inputs of the target (source-model probabilities only), "
          "k* by the plug-in rule on the pool, tau = midpoint of the k*-th and (k*+1)-th largest pool q (as "
          "pame_supplementary E2a), each test item predicted positive iff q >= tau.",
          f"- Best label-free single source: highest mean DEV Macro-F1 (model's own argmax) on L \\ {{s}}, mean over "
          f"seeds = **{bl}** (" + ", ".join(f"{k} {v:.3f}" for k, v in bl_scores.items()) + "). The selection reads no "
          f"target information and is therefore the same for {CFG['tand']}.",
          "- Comparators: TR zero-shot (file argmax = p >= 0.5); best label-free single source at 0.5; naive "
          "ensemble (mean of the six raw posteriors >= 0.5); majority vote (> half of the sources at 0.5, i.e. >= 4 "
          "of 6); prior-free naive ensemble + Step 3 (= ablation A1: U = mean_s [logit p_s − logit pi_eff(s)], "
          "pi_eff = 0.5 for class-weighted sources, else the training rate; same q and plug-in rule); A6 quota (PAME "
          "q, top round(pibar n)); best label-free single source + Steps 1+3 with PAME's anchor pibar; ORACLE (analysis "
          "only): best top-k cut of U chosen on the target TEST labels.",
          "- Statistics: Macro-F1, AUROC (score: U for PAME/A6/ORACLE, prior-free U for A1, u_s for the single source "
          "+ Steps 1+3, p for single models, mean p for the naive ensemble, vote share for majority vote), predicted "
          "and true positive rates, FPR, FNR, per seed and mean ± sd over seeds. Paired item bootstrap with "
          f"B = {B} identical resamples for all methods of a target; inside every replicate Step 3 is re-run (k* "
          "recomputed on the resampled pool for PAME, A1 and the single source + Steps 1+3; quota top-k for A6); "
          "methods without Step 3 and the inductive variant (threshold fixed on the pool) keep their predictions. "
          "Seeds are paired (seed k of every method uses the seed-k source models). Two-level version: the "
          "replicate averages a multiset of common seeds drawn with replacement (same draws for both methods). "
          f"{CFG['primary_text']} (a missing comparison "
          f"counts as p = 1). {MEANK}: mean over the {CFG['nword']} targets; stratified bootstrap = replicate-wise "
          "mean of the "
          "per-target replicates (independent resamples per target). p-values: two-sided bootstrap sign test, "
          "(count + 1)/(B + 1).", ""]
    L += ["## Data read by each step\n", "| step | data read | target labels |", "|---|---|---|",
          "| 1 calibration | DEV predictions + DEV labels of source model (s, k) on the five study languages L \\ {s} "
          "(outputs/predictions_dev/, TR: run_id suffix __devpred; a non-reproduced re-run: its own dev file in "
          f"outputs/{DEV_EXT_DIR.name}/, see below) | never |",
          "| 2 pooling | the six source models' probabilities on the target TEST inputs "
          "(outputs/predictions_external/, split = test) | never |",
          "| 3 anchor | TRAINING positive rates of the six study languages (data/) | never |",
          "| 3 decision (transductive) | q on the target TEST inputs | never |",
          "| inductive threshold | source probabilities on the target 'pool' inputs (split = pool) | never (pool labels "
          "not loaded) |",
          "| A1 | raw test probabilities + training-log effective priors of the sources | never |",
          "| best label-free single source | DEV Macro-F1 of each source on L \\ {s} | never |",
          f"| evaluation, ORACLE | target TEST labels ({EXT_FILE.name}) | scoring only |", ""]
    L += ["## Model identity of the external predictions\n",
          "Every external prediction file was accepted only if its run_id/seed/source columns match the file name, its "
          "training log exists, and the model is the one whose DEV predictions Step 1 uses: TR = inference from the "
          "saved checkpoint outputs/models/xlm-roberta-base__TR__s<seed> (the same checkpoint that produced the "
          "__devpred dev file); KO/JA/FI/HU/EN = deterministic re-run of the original training command whose "
          "best_dev_macro_f1 equals both the study training log and the own-language dev Macro-F1 recomputed from "
          "the dev file (|Δ| ≤ 1e-6), or, if the re-run did not reproduce the study model, whose own dev file "
          "satisfies the substitution rule below. The dev/test pairing of the study files is verified by "
          "pame.load_store.\n",
          "| source | seed | kind | own dev Macro-F1 (dev file) | re-run log | study log | file argmax = p ≥ 0.5 | a_s | b_s |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (s, seed), ev in sorted(ext.evidence.items(), key=lambda x: (SEEDS.index(x[0][1]), LANGS.index(x[0][0]))):
        L.append(f"| {s} | {seed} | {ev['kind']} | {_f(ev.get('own_dev_macro_f1_dev_file'), 5)} | "
                 f"{_f(ev.get('ext_log_best_dev_macro_f1'), 5) if s != 'TR' else 'n/a'} | "
                 f"{_f(ev.get('study_log_best_dev_macro_f1'), 5) if s != 'TR' else 'n/a'} | "
                 f"{'yes' if ev.get('argmax_equals_p_ge_0.5') else 'no'} | {cal[(s, seed)][0]:.4f} | "
                 f"{cal[(s, seed)][1]:+.4f} |")
    subs = [((s, seed), ev) for (s, seed), ev in sorted(ext.evidence.items()) if ev.get("dev_substituted")]
    L += ["", "### Dev-file substitution for re-runs that did not reproduce the study model\n"]
    if not subs:
        L.append("None: every re-trained source reproduced the study model (identical best_dev_macro_f1).")
    else:
        L.append("A re-trained source whose best_dev_macro_f1 differs from the study log (GPU nondeterminism) is "
                 f"accepted only if the re-run also wrote its own DEV predictions (outputs/{DEV_EXT_DIR.name}/"
                 "<run_id>.csv) and the own-language dev Macro-F1 recomputed from that file equals the re-run log "
                 "(|Δ| ≤ 1e-6). That dev file (same model as the external predictions) then replaces the study dev "
                 "file of this source/seed for Step 1 calibration and for the dev-based single-source selection in "
                 "this analysis only (outputs/predictions_dev/ is untouched). Rows that use the model are marked in "
                 f"column `dev_substituted_source` of {CFG['out']}.csv.\n")
        L += ["| source | seed | substitute dev file | own dev Macro-F1, study model (study dev file) | study log | "
              "own dev Macro-F1, re-run model (substitute dev file) | re-run log | effective prior (study → re-run) |",
              "|---|---|---|---|---|---|---|---|"]
        for (s, seed), ev in subs:
            L.append(f"| {s} | {seed} | {ev['substitute_dev_file']} | {_f(ev.get('study_own_dev_macro_f1'), 6)} | "
                     f"{_f(ev.get('study_log_best_dev_macro_f1'), 6)} | {_f(ev.get('own_dev_macro_f1_dev_file'), 6)} | "
                     f"{_f(ev.get('ext_log_best_dev_macro_f1'), 6)} | {ev['study_eff_prior']:.4f} → "
                     f"{ev['eff_prior']:.4f} |")
        L.append("")
        L.append("Best label-free single source with the study dev files: **" + str(bl_study[0]) + "** (" +
                 ", ".join(f"{k} {v:.4f}" for k, v in bl_study[1].items()) + "); with the substitution: **" + str(bl)
                 + "** (" + ", ".join(f"{k} {v:.4f}" for k, v in bl_scores.items()) + ").")
    L += ["", "## Results\n",
          "Macro-F1: mean ± sd over seeds; 95% CI: item bootstrap of the seed-averaged Macro-F1 (Step 3 re-run). "
          "Δ: PAME minus row, paired item bootstrap (Step 3 re-run), common seeds.\n"]
    M_ = S[S.level == "mean_over_seeds"]
    for t in EXT_TARGETS + [MEANK]:
        q = M_[M_.target == t] if t != MEANK else S[S.level == "mean_over_targets"]
        if q.empty:
            continue
        L.append(f"### {t if t != MEANK else 'Mean over ' + CFG['tlist'] + ' (stratified bootstrap)'}\n")
        L.append("| method | sources | seeds | Macro-F1 | 95% CI | AUROC | pred.+ rate | true rate | FPR | FNR | "
                 "Δ PAME−row | 95% CI | p (item) | p (seed×item) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in q.iterrows():
            pr = PR[(PR.target == t) & (PR.comparison == f"PAME - {r['row']}")]
            if pr.empty:
                dd = ci_ = p1 = p2 = ""
            else:
                p0 = pr.iloc[0]
                dd, ci_ = _f(p0["diff"], sign=True), f"[{_f(p0.d_lo, sign=True)}, {_f(p0.d_hi, sign=True)}]"
                p1, p2 = _p(p0.p_item), _p(p0.p_two_level)
            sd = "" if t == MEANK or pd.isna(r.get("macro_f1_sd")) else f" ± {r['macro_f1_sd']:.3f}"
            L.append(f"| {r['method']} | {r.get('sources', '') if t != MEANK else ''} | {r.get('n_seeds', '')} | "
                     f"{r['macro_f1']:.3f}{sd} | [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {_f(r['auroc'])} | "
                     f"{_f(r['pred_pos_rate'])} | {_f(r['true_rate'])} | {_f(r['fpr'])} | {_f(r['fnr'])} | {dd} | "
                     f"{ci_} | {p1} | {p2} |")
        L.append("")
    L += ["### Per seed\n",
          "k: test items predicted positive by a top-k rule (plug-in k* for PAME, A1 and the single source + Steps "
          "1+3; quota for A6). k* (pool) and tau: inductive variant (plug-in k* on the 500 pool inputs, midpoint "
          "threshold on q).\n",
          "| target | method | seed | sources | Macro-F1 | AUROC | pred.+ rate | FPR | FNR | k | k* (pool) | tau |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in S[S.level == "seed"].iterrows():
        L.append(f"| {r.target} | {r.row} | {int(r.seed)} | {r.sources} | {r.macro_f1:.3f} | {_f(r.auroc)} | "
                 f"{r.pred_pos_rate:.3f} | {r.fpr:.3f} | {r.fnr:.3f} | "
                 f"{'' if pd.isna(r.k) else int(r.k)} | {'' if pd.isna(r.k_pool) else int(r.k_pool)} | "
                 f"{_f(r.tau)} |")
    L += ["", f"## Primary contrasts (Holm, m = {len(PRIMARY) * len(EXT_TARGETS)})\n",
          "| target | contrast | Δ Macro-F1 | 95% CI (item) | p (item) | p Holm | 95% CI (seed×item) | p (seed×item) | "
          "p Holm (seed×item) | seeds |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in PR[PR.primary].iterrows():
        L.append(f"| {r.target} | {r.comparison} | {r['diff']:+.3f} | [{r.d_lo:+.3f}, {r.d_hi:+.3f}] | {_p(r.p_item)} | "
                 f"{_p(r.p_holm)} | [{r.d2_lo:+.3f}, {r.d2_hi:+.3f}] | {_p(r.p_two_level)} | "
                 f"{_p(r.p_holm_two_level)} | {r.seeds_common} |")
    miss = [f"{c} on {t}" for c in PRIMARY for t in EXT_TARGETS
            if not ((PR.comparison == c) & (PR.target == t)).any()]
    if miss:
        L.append("\nNot available (entered the Holm family as p = 1): " + "; ".join(miss) + ".")
    L += ["", "## All paired comparisons (Δ = first − second; item bootstrap with Step 3 re-run; fixed-prediction "
          "bootstrap for reference)\n",
          "| target | comparison | Δ | 95% CI | p (item) | p (seed×item) | p (item, fixed k*) | seeds |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in PR.iterrows():
        L.append(f"| {r.target} | {r.comparison} | {r['diff']:+.3f} | [{r.d_lo:+.3f}, {r.d_hi:+.3f}] | "
                 f"{_p(r.p_item)} | {_p(r.p_two_level)} | {_p(r.p_item_fixed)} | {r.seeds_common} |")
    L += ["", "ORACLE rows choose the cut with the target's test labels; they are analysis-only upper references, "
          "not methods. Every other row uses no target label except for scoring."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
