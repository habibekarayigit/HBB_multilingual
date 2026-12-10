"""PAME (Prior-Anchored Multi-source Ensemble): additional analyses E1-E9 (reviewer-oriented checks).

Re-uses src/pame.py (imported, not modified). Steps 1-3 are re-implemented in `run_cfg` only to allow other source
sets, calibration exclusions and pools (nested dev selection, dev pools, single-source PAME); `run_cfg` is asserted to
reproduce pame.run_variant exactly on every (target, seed, variant).

  E1 transduction-aware item bootstrap (Step 3 re-run in every replicate), Holm m = 8, seed x item, stratified agg4
  E2 inductive variants: threshold from the target's unlabelled DEV pool; pool-size curve on test subsets
  E3 same-operating-point comparators (all label-free w.r.t. the target)
  E4 label-shift checks: EM prior, BBSE, KS goodness of fit of the label-shift mixture
  E5 anchor sensitivity and prevalence tracking
  E6 nested dev-only configuration selection
  E7 dev-set diagnosis of the source models
  E8 label budget: few-shot vs PAME; PAME + N labelled target dev items
  E9 TR as a sixth target (outside the Holm family) in every table
  E10 matched-anchor single-source comparators (Steps 1+3 with PAME's anchor pibar_t, and with 0.5); decomposition
      TR zero-shot -> TR + Steps 1+3 (own anchor) -> matched anchor -> PAME (adding the other four sources)
  E11 prior-free Step-3 comparators (raw logit minus logit of the model's training prior, plus logit pibar_t):
      naive ensemble (= A1, checked), LOTO joint; quota versions; naive-ensemble predicted positive rates
  E12 prevalence stress test: label-shifted resamples of each test set (ANALYSIS ONLY: built with test labels)
  E13 equivalence (TOST) of PAME and few-shot fine-tuning, fixed margin EQ_MARGIN = +/-0.03 Macro-F1
      (declared here before the analysis was run): 90% paired stratified-bootstrap CI inside the margin => equivalent
  E14 PAME with the anchor estimated from N labelled target DEV items (budgeted labels)

Data rules: target TEST labels are read only for scoring and ORACLE / analysis-only diagnostics (E4c uses the true
target prior and is labelled so; E12 uses them to build prevalence-shifted resamples); target DEV labels are read
only by E8b and E14 (budgeted labels) and by E6/E7 when that language is a pseudo-target / diagnosis language, never
when it is the target of the PAME run being scored.

The script reads whatever prediction files exist at run time (few-shot cells and LOTO runs may still be arriving);
missing runs are listed in the report and every table is recomputed from the files present.

Usage (from the repository root, CPU only):  python src/pame_supplementary.py [--B 10000] [--bks 1000] [--only E10,E12]
  --only: compute a subset (E3 implies E1); the report is rebuilt from the CSVs on disk for the other sections.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pame as P2  # noqa: E402
from pame import (AGGL, BASE, BETA_A3, LANGS, MAIN_CFG, SEEDS, VARIANTS, auroc, best_label_free_single,  # noqa: E402
                     cfg_of, em_prior_U, file_runs, fit_bcts, holm, logit, logit_raw, mf1, oracle_threshold,
                     plugin_decision, pool_scores, pval, quantile_decision, run_variant)
from common import LOGS, PRED  # noqa: E402

TAB = P2.TAB
TARGETS = ["KO", "JA", "FI", "HU", "EN", "TR"]
FIVE = ["KO", "JA", "FI", "HU", "EN"]
RNG_SEED = 20261209
PIBAR_GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
POOL_SIZES = [50, 100, 200]
N_SUBSETS = 50
LABEL_BUDGETS = [25, 50, 100, 200]
N_LABEL_DRAWS = 20
FS_NS = [50, 100, 200]
EM_LO, EM_HI = 0.01, 0.99
CFG_KEYS_E6 = ["main", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A7b", "A9", "NAIVE_S3"]
CFG_LABEL = {k: VARIANTS[k][1] for k in VARIANTS}
CFG_LABEL["main"] = "PAME (main)"
CFG_LABEL["NAIVE_S3"] = "naive ensemble + Step 3 (U = mean raw logit)"
# ---- E10-E14 (added analyses); all settings fixed before the analyses were run
EQ_MARGIN = 0.03                                   # E13 equivalence margin (Macro-F1), fixed a priori
E12_PREVS = [0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80]
E12_R = 200                                        # resamples per (target, prevalence)
E10_ANCHORS = [("own", None), ("pibar_t", "pibar_t"), ("0.5", 0.5)]
ALL_E = [f"E{i}" for i in range(1, 15)]
NEED_BOOT = ["E1", "E3", "E5", "E8", "E13"]        # analyses that read the bootstrap of `assemble` methods


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ================================================================================================ Steps 1-3 (general)
_CAL = {}


def cal_ab(store, s, seed, C):
    key = (s, seed, tuple(C))
    if key not in _CAL:
        r = store.run(s, seed)
        _CAL[key] = fit_bcts([logit(r.dev_prob[l]) for l in C], [store.dev_y[l] for l in C])
    return _CAL[key]


def cfg_for(key):
    if key == "NAIVE_S3":
        return {**MAIN_CFG, "calib": "naive"}
    return cfg_of(key)


def decide(U, cfg, pi_bar):
    em_hat, em_hit = np.nan, None
    pi_used = 0.5 if cfg["prior"] == "none" else pi_bar
    q = expit(U + float(logit(pi_used)))
    if cfg["prior"] == "em":
        em_hat, em_hit = em_prior_U(U)
        pi_used = em_hat
        q = expit(U + float(logit(em_hat)))
    if cfg["decision"] == "plugin":
        pred, k = plugin_decision(q)
    elif cfg["decision"] == "quantile":
        pred, k = quantile_decision(q, pi_used)
    else:
        pred = (q >= 0.5).astype(int); k = int(pred.sum())
    return dict(U=U, q=q, pred=pred, k=k, pi_bar=pi_bar, pi_used=pi_used, em_hat=em_hat, em_hit=em_hit)


def source_u(store, seed, S, excl, pool, cfg):
    """Step 1 for sources S; calibration languages exclude `excl` (target and, in E6, the pseudo-target).
    pool(s) -> probabilities of source s on the pool inputs (no labels)."""
    excl = set(excl)
    assert not (set(S) & excl)
    us = []
    for s in S:
        r = store.run(s, seed)
        z = logit(pool(s))
        if cfg["calib"] == "none":
            a, b = 1.0, -float(logit(r.eff_prior))
        elif cfg["calib"] == "naive":
            a, b = 1.0, 0.0
        else:
            C = [s] if cfg["calib"] == "inlang" else [l for l in LANGS if l not in excl and l != s]
            assert not (set(C) & excl), "excluded language in a calibration set"
            a, b = cal_ab(store, s, seed, C)
        us.append(a * z + b)
    return np.vstack(us)


def run_cfg(store, seed, S, excl, pool, key, pibar=None):
    cfg = cfg_for(key)
    if any(store.run(s, seed) is None for s in S):
        return None
    u = source_u(store, seed, S, excl, pool, cfg)
    if cfg["weights"] == "auroc":
        sc = np.array([np.nanmean([auroc(store.dev_y[l], store.run(s, seed).dev_prob[l])
                                   for l in LANGS if l not in set(excl) and l != s]) for s in S])
        w = np.exp(BETA_A3 * (sc - sc.max())); w = w / w.sum()
    else:
        w = np.full(len(S), 1.0 / len(S))
    U = pool_scores(u, cfg["pool"], w)
    pb = float(np.mean([store.train_prior[l] for l in S])) if pibar is None else pibar
    return decide(U, cfg, pb)


def test_pool(store, seed, t):
    return lambda s: store.run(s, seed).test_prob[t]


def dev_pool(store, seed, l):
    return lambda s: store.run(s, seed).dev_prob[l]


def srcs(t, extra=()):
    return [l for l in LANGS if l != t and l not in extra]


def k_to_tau(qs_desc, k):
    """Score threshold from a top-k cut: midpoint between the k-th and (k+1)-th largest score."""
    m = len(qs_desc)
    if k <= 0:
        return np.inf
    if k >= m:
        return -np.inf
    return 0.5 * (qs_desc[k - 1] + qs_desc[k])


def em_prior_bounded(U, lo=EM_LO, hi=EM_HI):
    """Copy of pame.em_prior_U with bounds [lo, hi] (Saerens et al. 2002 ML prior on balanced LLRs U)."""
    U = np.asarray(U, float)
    g = lambda th: expit(U + th).mean() - expit(th)  # noqa: E731
    a, b = float(logit(lo)), float(logit(hi))
    if g(a) <= 0:
        return lo, True
    if g(b) >= 0:
        return hi, True
    for _ in range(60):
        m = 0.5 * (a + b)
        if g(m) > 0:
            a = m
        else:
            b = m
    return float(expit(0.5 * (a + b))), False


# ================================================================================================ bootstrap engine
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
       ('fixed', pred)       predictions fixed on the full test set (fixed-k* / fixed threshold)
       ('plugin', q)         Step 3 re-run on the resampled pool: k* recomputed, top-k* by q
       ('quota', q, k)       top-k by q on the resampled pool (k fixed by the quota)"""
    m, n = idx.shape
    Y = y[idx]; P = Y.sum(1)
    out = {}
    groups = {}
    for name, sp in specs.items():
        if sp[0] == "fixed":
            Pr = sp[1][idx].astype(bool)
            out[name] = mf1_counts((Y.astype(bool) & Pr).sum(1), Pr.sum(1), P, n)
        else:
            groups.setdefault(id(sp[1]), []).append(name)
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


class Boot:
    """Item bootstrap for one target; resamples are generated per chunk from a fixed seed, so every call sees the
    same B resamples (paired across methods)."""

    def __init__(self, t, y, B, chunk=1000):
        self.t, self.y, self.n, self.B, self.chunk = t, np.asarray(y, int), len(y), B, chunk

    def chunks(self):
        for c, st in enumerate(range(0, self.B, self.chunk)):
            m = min(self.chunk, self.B - st)
            rng = np.random.default_rng([RNG_SEED, LANGS.index(self.t), c])
            yield st, rng.integers(0, self.n, (m, self.n))

    def run(self, specs):
        out = {k: np.empty(self.B) for k in specs}
        for st, idx in self.chunks():
            r = eval_idx(self.y, idx, specs)
            for k, v in r.items():
                out[k][st:st + len(v)] = v
        return out


def seed_draws(t, B, m):
    return np.random.default_rng([RNG_SEED, 7, LANGS.index(t), m]).integers(0, m, (B, m))


def two_level_vec(R, t):
    m, B = R.shape
    if m == 1:
        return R[0]
    return R[seed_draws(t, B, m).T, np.arange(B)].mean(0)


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def paired_stats(t, A, Bm, ver):
    """A, Bm: method dicts with seeds (list or None = unseeded), obs (per-run MF1), R[ver] (runs x B).
    Item bootstrap on common seeds (seeded methods) and seed x item two-level bootstrap."""
    ia, ib = list(range(len(A["obs"]))), list(range(len(Bm["obs"])))
    if A["seeds"] is not None and Bm["seeds"] is not None:
        common = sorted(set(A["seeds"]) & set(Bm["seeds"]))
        if not common:
            return None
        ia = [A["seeds"].index(s) for s in common]; ib = [Bm["seeds"].index(s) for s in common]
    RA, RB = A["R"][ver][ia], Bm["R"][ver][ib]
    obs = float(np.mean(np.asarray(A["obs"])[ia]) - np.mean(np.asarray(Bm["obs"])[ib]))
    d = RA.mean(0) - RB.mean(0)
    d2 = two_level_vec(RA, t) - two_level_vec(RB, t)
    lo, hi = ci(d); lo2, hi2 = ci(d2)
    return dict(diff=obs, d_lo=lo, d_hi=hi, p_item=pval(d), d2_lo=lo2, d2_hi=hi2, p_two_level=pval(d2),
                seeds_common=",".join(str(A["seeds"][i]) for i in ia) if A["seeds"] is not None else "single run",
                _d=d, _d2=d2)


# ================================================================================================ inputs
def loto_name(t):
    return "+".join(l for l in LANGS if l != t)


def load_fewshot(store):
    """Few-shot runs (xlm-roberta-base TR + N target-pool items): {(t, N): [dict(seed, draw, pred)]} + notes."""
    out, notes = {}, []
    pat = re.compile(r"__TR\+([A-Z]{2})(\d+)__fewshot_N(\d+)__s(\d+)__d(\d+)\.csv$")
    for f in sorted(glob.glob(str(PRED / "*__fewshot_N*.csv"))):
        m = pat.search(os.path.basename(f))
        if not m:
            continue
        t, n1, N, seed, draw = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
        if t not in store.test_ids or seed not in SEEDS:
            continue
        d = pd.read_csv(f, dtype={"id": str})
        d = d[(d.target_lang == t) & (d.split == "test")].drop_duplicates("id").set_index("id").reindex(store.test_ids[t])
        if d["pred"].isna().any():
            notes.append(f"{os.path.basename(f)}: incomplete test predictions for {t}; skipped")
            continue
        if not np.array_equal(d["gold"].to_numpy(int), store.test_y[t]):
            notes.append(f"{os.path.basename(f)}: gold mismatch; skipped")
            continue
        out.setdefault((t, N), []).append(dict(seed=seed, draw=draw, pred=d["pred"].to_numpy(int)))
    return out, notes


def complete_runs(store, t, model, condition, src):
    """file_runs restricted to runs with predictions for every test item of t (incomplete files are marked)."""
    rs = file_runs(store, t, model, condition, src)
    good = [r for r in rs if not np.isnan(r["pred"]).any()]
    return good, len(rs) - len(good)


# ================================================================================================ method assembly
def assemble(store, t, fs):
    """All label-free (w.r.t. target t) methods evaluated on t's test set. Each run: seed, fixed pred, re-run spec."""
    y = store.test_y[t]; n = len(y); S = srcs(t)
    pibar = float(np.mean([store.train_prior[l] for l in S]))
    M, notes = {}, []

    def add(key, label, kind, runs, seeded=True, group=""):
        if not runs:
            notes.append(f"{t}: {key} not available")
            return
        M[key] = dict(key=key, label=label, kind=kind, runs=runs, seeded=seeded, group=group)

    main = {sd: run_cfg(store, sd, S, {t}, test_pool(store, sd, t), "main") for sd in SEEDS}
    main = {sd: r for sd, r in main.items() if r is not None}
    add("PAME", "PAME (main)", "pame",
        [dict(seed=sd, pred=r["pred"], rerun=("plugin", r["q"]), U=r["U"], q=r["q"]) for sd, r in main.items()])
    trz, _ = complete_runs(store, t, BASE, "single_source", "TR")
    add("TR-ZS", "TR zero-shot XLM-R-base (tau = 0.5)" if t != "TR" else "TR in-language XLM-R-base (supervised "
        "reference)", "comparator", [dict(seed=r["seed"], pred=r["pred"].astype(int), rerun=None) for r in trz])
    bl, _ = best_label_free_single(store, t)
    add("best-LF-single", f"best label-free single source at 0.5 ({bl})", "comparator",
        [dict(seed=sd, pred=(store.run(bl, sd).test_prob[t] >= 0.5).astype(int), rerun=None)
         for sd in SEEDS if store.run(bl, sd) is not None])
    # naive ensembles
    nv, mv, ns = [], [], []
    for sd in SEEDS:
        if any(store.run(s, sd) is None for s in S):
            continue
        Pm = np.vstack([store.run(s, sd).test_prob[t] for s in S])
        nv.append(dict(seed=sd, pred=(Pm.mean(0) >= 0.5).astype(int), rerun=None))
        mv.append(dict(seed=sd, pred=((Pm >= 0.5).sum(0) >= 3).astype(int), rerun=None))
        r = run_cfg(store, sd, S, {t}, test_pool(store, sd, t), "NAIVE_S3")
        ns.append(dict(seed=sd, pred=r["pred"], rerun=("plugin", r["q"])))
    add("NAIVE@0.5", "naive ensemble: mean of 5 raw posteriors >= 0.5", "comparator", nv)
    add("MAJ@0.5", "majority vote of the 5 sources at 0.5 (>= 3 of 5)", "comparator", mv)
    add("NAIVE+S3", "naive ensemble + Step 3 (U = mean raw logit, prior anchor, plug-in)", "comparator", ns)
    # single-source PAME (Steps 1 + 3)
    for s in S:
        runs = []
        for sd in SEEDS:
            if store.run(s, sd) is None:
                continue
            r = run_cfg(store, sd, [s], {t}, test_pool(store, sd, t), "main")
            runs.append(dict(seed=sd, pred=r["pred"], rerun=("plugin", r["q"])))
        add(f"SS+S13:{s}", f"single source {s} + Steps 1+3 (calibrated on L\\{{{t},{s}}} dev, pibar = "
            f"pi_train({s}) = {store.train_prior[s]:.3f})", "single-source PAME", runs, group="ss")
    if bl and f"SS+S13:{bl}" in M:
        M["DEVSEL+S13"] = {**M[f"SS+S13:{bl}"], "key": "DEVSEL+S13",
                           "label": f"dev-selected single source ({bl}) + Steps 1+3", "group": ""}
    # TR seed ensemble + Steps 1+3 (single run)
    if t != "TR" and all(store.run("TR", sd) is not None for sd in SEEDS):
        u = np.vstack([source_u(store, sd, ["TR"], {t}, test_pool(store, sd, t), cfg_for("main"))[0] for sd in SEEDS])
        r = decide(u.mean(0), cfg_for("main"), store.train_prior["TR"])
        add("TRENS+S13", "TR seed-ensemble (3 seeds, mean u) + Steps 1+3 (single run)", "comparator",
            [dict(seed=0, pred=r["pred"], rerun=("plugin", r["q"]))], seeded=False)
    # Gemma
    gm, _ = complete_runs(store, t, "gemma-3-12b-it", "llm_zeroshot_prompt", "none")
    if gm and gm[0]["score"] is not None:
        p = gm[0]["score"]
        Ug = logit_raw(np.clip(p, 1e-15, 1 - 1e-15))
        rg = decide(Ug, cfg_for("main"), pibar)
        kq = int(np.floor(pibar * n + 0.5))
        add("GEMMA@0.5", "Gemma 3 12B zero-shot (file prediction, p >= 0.5)", "comparator",
            [dict(seed=0, pred=gm[0]["pred"].astype(int), rerun=None)], seeded=False)
        add("GEMMA+S3", "Gemma + Step 3 (U = logit p, prior anchor pibar_t, plug-in)", "comparator",
            [dict(seed=0, pred=rg["pred"], rerun=("plugin", rg["q"]))], seeded=False)
        add("GEMMA-quota", f"Gemma, quota top round(pibar_t n) = {kq} by p", "comparator",
            [dict(seed=0, pred=quantile_decision(p, pibar)[0], rerun=("quota", p, kq))], seeded=False)
        # Gemma as a sixth source, calibrated on the TEST sets of the other languages (labelled as such)
        G = {}
        for l in LANGS:
            g2, _ = complete_runs(store, l, "gemma-3-12b-it", "llm_zeroshot_prompt", "none")
            if g2 and g2[0]["score"] is not None:
                G[l] = g2[0]["score"]
        CG = [l for l in LANGS if l != t and l in G]
        assert t not in CG
        aG, bG = fit_bcts([logit(G[l]) for l in CG], [store.test_y[l] for l in CG])
        uG = aG * logit(p) + bG
        runs = []
        for sd in SEEDS:
            if any(store.run(s, sd) is None for s in S):
                continue
            u = source_u(store, sd, S, {t}, test_pool(store, sd, t), cfg_for("main"))
            r = decide(np.vstack([u, uG[None]]).mean(0), cfg_for("main"), pibar)
            runs.append(dict(seed=sd, pred=r["pred"], rerun=("plugin", r["q"])))
        add("PAME+GEMMA6", "PAME with Gemma as 6th source (Gemma calibrated on other languages' TEST sets)",
            "comparator", runs)
    else:
        notes.append(f"{t}: Gemma has no probability column; Step 3 not applicable")
    # LOTO joint
    if True:
        lj, ninc = complete_runs(store, t, BASE, "joint", loto_name(t))
        if ninc:
            notes.append(f"{t}: {ninc} incomplete LOTO-joint file(s) skipped")
        have = sorted(r["seed"] for r in lj)
        miss = [sd for sd in SEEDS if sd not in have]
        if miss:
            notes.append(f"{t}: LOTO-joint ({loto_name(t)}) missing seed(s) {miss}")
        if lj:
            add("LOTO@0.5", f"LOTO joint ({loto_name(t)}) at 0.5; seeds {have}", "comparator",
                [dict(seed=r["seed"], pred=r["pred"].astype(int), rerun=None) for r in lj])
            runs = []
            for r in lj:
                if r["score"] is None:
                    continue
                rr = decide(logit(r["score"]), cfg_for("main"), pibar)
                runs.append(dict(seed=r["seed"], pred=rr["pred"], rerun=("plugin", rr["q"])))
            add("LOTO+S3", f"LOTO joint + Step 3 (U = logit p, prior anchor pibar_t, no calibration); seeds {have}",
                "comparator", runs)
    # few-shot (each draw is a run; collapsed per seed later)
    for N in FS_NS:
        runs = fs.get((t, N), [])
        if runs:
            add(f"FS{N}", f"few-shot TR + {N} target items (pool split)", "few-shot",
                [dict(seed=r["seed"], draw=r["draw"], pred=r["pred"], rerun=None) for r in runs])
    # oracle (analysis only)
    add("ORACLE-thr", "ORACLE best top-k cut of U on target test labels", "oracle",
        [dict(seed=r["seed"], pred=oracle_threshold(y, r["U"]), rerun=None) for r in M["PAME"]["runs"]])
    return M, notes, pibar, bl


def bootstrap_methods(t, y, M, B):
    """Runs every method's fixed ('F') and re-run ('R') specs on the same B resamples; collapses runs by seed."""
    specs = {}
    for k, m in M.items():
        if k == "DEVSEL+S13":
            continue
        for i, r in enumerate(m["runs"]):
            specs[f"{k}|{i}|F"] = ("fixed", np.asarray(r["pred"], int))
            if r["rerun"] is not None:
                specs[f"{k}|{i}|R"] = r["rerun"]
    out = Boot(t, y, B).run(specs)
    # identity check of the engine: on the original sample the re-run equals the stored predictions
    ident = eval_idx(np.asarray(y, int), np.arange(len(y))[None, :],
                     {k: v for k, v in specs.items() if k.endswith("|R")})
    for k, v in ident.items():
        kk = k[:-1] + "F"
        assert abs(v[0] - mf1(y, specs[kk][1])) < 1e-12, f"engine mismatch {k}"
    for k, m in M.items():
        if k == "DEVSEL+S13":
            continue
        obs = [mf1(y, np.asarray(r["pred"], int)) for r in m["runs"]]
        RF = np.vstack([out[f"{k}|{i}|F"] for i in range(len(m["runs"]))])
        RR = np.vstack([out.get(f"{k}|{i}|R", out[f"{k}|{i}|F"]) for i in range(len(m["runs"]))])
        rate = [np.mean(r["pred"]) for r in m["runs"]]
        if m["seeded"]:
            seeds = sorted({r["seed"] for r in m["runs"]})
            grp = [[i for i, r in enumerate(m["runs"]) if r["seed"] == s] for s in seeds]
            m["obs"] = [float(np.mean([obs[i] for i in g])) for g in grp]
            m["R"] = {"F": np.vstack([RF[g].mean(0) for g in grp]), "R": np.vstack([RR[g].mean(0) for g in grp])}
            m["rate"] = [float(np.mean([rate[i] for i in g])) for g in grp]
            m["seeds"] = seeds; m["n_runs"] = len(m["runs"])
        else:
            m["obs"], m["R"], m["rate"], m["seeds"], m["n_runs"] = obs, {"F": RF, "R": RR}, rate, None, len(obs)
    if "DEVSEL+S13" in M:
        src = M["DEVSEL+S13"]
        base = M[f"SS+S13:{src['label'].split('(')[1].split(')')[0]}"]
        for f in ["obs", "R", "rate", "seeds", "n_runs"]:
            src[f] = base[f]


# ================================================================================================ md helpers / registry
REG = []          # (line, [(csv, row, col, fmt)])


def fmtv(v, f):
    if v is None or (isinstance(v, float) and np.isnan(v)) or (not isinstance(v, str) and pd.isna(v)):
        return "—"
    if f == "p":
        return f"{float(v):.4f}"
    if f == "d":
        return f"{int(round(float(v)))}"
    return format(float(v), f)


def md(csv, df, cols, heads):
    """cols: list of (col or (col_lo, col_hi), fmt or None). Every formatted number is registered for the check."""
    L = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for i in df.index:
        cells, refs = [], []
        for c, f in cols:
            if isinstance(c, tuple):
                a, b = fmtv(df.at[i, c[0]], f), fmtv(df.at[i, c[1]], f)
                cells.append(f"[{a}, {b}]" if a != "—" else "—")
                refs += [(csv, i, c[0], f), (csv, i, c[1], f)]
            elif f is None:
                cells.append(str(df.at[i, c]) if not pd.isna(df.at[i, c]) else "")
            else:
                cells.append(fmtv(df.at[i, c], f)); refs.append((csv, i, c, f))
        line = "| " + " | ".join(cells) + " |"
        REG.append((line, refs)); L.append(line)
    return "\n".join(L)


PROSE = []


def num(csv, df, i, col, f):
    s = fmtv(df.at[i, col], f)
    PROSE.append((s, (csv, i, col, f)))
    return s


def save(df, name):
    path = TAB / f"T18_{name}.csv"
    # 6 decimals: the report formats numbers (3 decimals) from these CSVs; rounding to 4 first caused double
    # rounding (e.g. 0.72246 -> 0.7225 -> 0.723 instead of 0.722) [fix by verifier B]
    df.round(6).to_csv(path, index=False)
    return pd.read_csv(path)


# ================================================================================================ E10-E14
def parse_only(s):
    if not s:
        return set(ALL_E)
    req = {x.strip().upper() for x in s.split(",") if x.strip()}
    bad = req - set(ALL_E)
    if bad:
        raise SystemExit(f"--only: unknown analyses {sorted(bad)} (valid: {', '.join(ALL_E)})")
    if "E3" in req:
        req.add("E1")                                # E3's agg4 rows come from E1's stratified bootstrap
    return req


def copy_method(m, **kw):
    """Fresh method dict sharing the runs of m (bootstrap results are not copied)."""
    d = {k: m[k] for k in ("key", "label", "kind", "runs", "seeded", "group")}
    d.update(kw)
    return d


def pair_row(Ms, a, b, tg, ver="R"):
    """Δ = a − b, item bootstrap on the shared resamples; stratified (mean of per-target replicate Δ) when tg has
    several targets. Returns None if a row is missing for one target."""
    ds, d2s, obs = [], [], []
    for t in tg:
        if a not in Ms[t] or b not in Ms[t]:
            return None
        ps = paired_stats(t, Ms[t][a], Ms[t][b], ver)
        if ps is None:
            return None
        ds.append(ps["_d"]); d2s.append(ps["_d2"]); obs.append(ps["diff"])
    d, d2 = np.mean(ds, axis=0), np.mean(d2s, axis=0)
    lo, hi = ci(d)
    return dict(diff=float(np.mean(obs)), d_lo=lo, d_hi=hi, p=pval(d), _d=d, _d2=d2)


def mean_of(Ms, k, tg, f):
    return float(np.mean([np.mean(Ms[t][k][f]) for t in tg]))


def loto_prior(store, t):
    """Training prior of the LOTO joint model for target t: positive rate of its five-language training mixture from
    the T4a training counts (cross-checked against data/), and the class_weights entry of each seed's training log
    (a class-weighted run would have effective prior 0.5)."""
    T4 = pd.read_csv(TAB / "T4a_partitions.csv").set_index("lang")
    S = srcs(t)
    for l in S:
        assert abs(T4.at[l, "train_pos"] / T4.at[l, "train_n"] - store.train_prior[l]) < 1e-9, f"T4a vs data/ ({l})"
    pi = float(T4.loc[S, "train_pos"].sum() / T4.loc[S, "train_n"].sum())
    n = int(T4.loc[S, "train_n"].sum())
    eff, logs = {}, []
    for sd in SEEDS:
        lp = LOGS / f"{BASE}__{loto_name(t)}__joint_full__s{sd}.json"
        if not lp.exists():
            continue
        j = json.loads(lp.read_text(encoding="utf-8"))
        w = j.get("class_weights") is not None
        eff[sd] = 0.5 if w else pi
        logs.append(f"s{sd}: n_train {j.get('n_train')}, class_weights {'yes' if w else 'none'}")
    return pi, n, eff, logs


def assemble_x(store, t, M, pibar, bl):
    """E10 and E11 rows for target t (all label-free with respect to t). M: `assemble` output for t."""
    y = store.test_y[t]; n = len(y); S = srcs(t)
    mc = cfg_for("main")
    X = {"PAME": copy_method(M["PAME"])}
    a1chk, lotochk = [], []
    if "TR-ZS" in M:
        X["TR-ZS"] = copy_method(M["TR-ZS"])
    # ---- E10: single source + Steps 1+3 with three anchors
    for an, pv in E10_ANCHORS:
        val = pibar if pv == "pibar_t" else pv
        for s in S:
            runs = []
            for sd in SEEDS:
                if store.run(s, sd) is None:
                    continue
                r = run_cfg(store, sd, [s], {t}, test_pool(store, sd, t), "main", pibar=val)
                runs.append(dict(seed=sd, pred=r["pred"], rerun=("plugin", r["q"])))
            if not runs:
                continue
            if an == "own" and f"SS+S13:{s}" in M:        # own anchor = the E3 row
                assert all(np.array_equal(u["pred"], v["pred"]) for u, v in zip(runs, M[f"SS+S13:{s}"]["runs"]))
            alab = f"pi_train({s}) = {store.train_prior[s]:.3f}" if val is None else \
                (f"pibar_t = {val:.3f}" if pv == "pibar_t" else "0.5")
            X[f"SS:{s}@{an}"] = dict(key=f"SS:{s}@{an}", label=f"single source {s} + Steps 1+3, anchor {alab}",
                                     kind="E10", runs=runs, seeded=True, group=s)
        if t != "TR" and all(store.run("TR", sd) is not None for sd in SEEDS):
            u = np.vstack([source_u(store, sd, ["TR"], {t}, test_pool(store, sd, t), mc)[0] for sd in SEEDS])
            r = decide(u.mean(0), mc, store.train_prior["TR"] if val is None else val)
            if an == "own" and "TRENS+S13" in M:
                assert np.array_equal(r["pred"], M["TRENS+S13"]["runs"][0]["pred"])
            X[f"TRENS@{an}"] = dict(key=f"TRENS@{an}", label=f"TR seed-ensemble + Steps 1+3, anchor {an}",
                                    kind="E10", runs=[dict(seed=0, pred=r["pred"], rerun=("plugin", r["q"]))],
                                    seeded=False, group="TR")
    # ---- E11: prior-free naive ensemble (= A1) and its quota version; A6 for reference
    kq = int(np.floor(pibar * n + 0.5))
    pf, pfq, a6 = [], [], []
    for sd in SEEDS:
        if any(store.run(s, sd) is None for s in S):
            continue
        U = np.mean([logit(store.run(s, sd).test_prob[t]) - float(logit(store.run(s, sd).eff_prior)) for s in S],
                    axis=0)
        r = decide(U, mc, pibar)
        r1 = run_cfg(store, sd, S, {t}, test_pool(store, sd, t), "A1")
        a1chk.append(dict(target=t, seed=sd, max_abs_U_diff=float(np.abs(U - r1["U"]).max()),
                          pred_identical=bool(np.array_equal(r["pred"], r1["pred"])), k_naive_pf=r["k"],
                          k_A1=r1["k"], mf1_naive_pf=mf1(y, r["pred"]), mf1_A1=mf1(y, r1["pred"])))
        pf.append(dict(seed=sd, pred=r["pred"], rerun=("plugin", r["q"])))
        pfq.append(dict(seed=sd, pred=quantile_decision(U, pibar)[0], rerun=("quota", U, kq)))
        r6 = run_cfg(store, sd, S, {t}, test_pool(store, sd, t), "A6")
        a6.append(dict(seed=sd, pred=r6["pred"], rerun=("quota", r6["q"], r6["k"])))
    for key, lab, runs in [("NAIVE-PF+S3", "prior-free naive ensemble + Step 3: U = mean_s [logit p_s − logit "
                                           "pi_train(s)], q = sigma(U + logit pibar_t), plug-in (= A1)", pf),
                           ("NAIVE-PF-quota", f"prior-free naive ensemble, quota top round(pibar_t n) = {kq} by U",
                            pfq),
                           ("A6", f"PAME scores U, quota top round(pibar_t n) = {kq} (ablation A6)", a6)]:
        if runs:
            X[key] = dict(key=key, label=lab, kind="E11", runs=runs, seeded=True, group="")
    # ---- E11: prior-free LOTO joint
    lj, _ = complete_runs(store, t, BASE, "joint", loto_name(t))
    lpi, ln, leff, llogs = loto_prior(store, t)
    lp, lq = [], []
    for r in lj:
        if r["score"] is None:
            continue
        pi_tr = leff.get(r["seed"], lpi)
        U = logit(r["score"]) - float(logit(pi_tr))
        rr = decide(U, mc, pibar)
        lp.append(dict(seed=r["seed"], pred=rr["pred"], rerun=("plugin", rr["q"])))
        lq.append(dict(seed=r["seed"], pred=quantile_decision(U, pibar)[0], rerun=("quota", U, kq)))
    lotochk.append(dict(target=t, loto_sources=loto_name(t), train_n=ln, pi_train_mixture=lpi,
                        seeds_available=",".join(str(r["seed"]) for r in lj) or "none",
                        training_logs="; ".join(llogs) or "no log"))
    if lp:
        X["LOTO-PF+S3"] = dict(key="LOTO-PF+S3", label=f"prior-free LOTO joint + Step 3: U = logit p − logit "
                               f"pi_train (mixture rate {lpi:.3f}), q = sigma(U + logit pibar_t), plug-in", kind="E11",
                               runs=lp, seeded=True, group="")
        X["LOTO-PF-quota"] = dict(key="LOTO-PF-quota", label=f"LOTO joint, quota top round(pibar_t n) = {kq} by p",
                                  kind="E11", runs=lq, seeded=True, group="")
    # reference rows already in E3 (recomputed here on the same resamples)
    for k in ["NAIVE@0.5", "MAJ@0.5", "NAIVE+S3", "LOTO@0.5", "LOTO+S3", "GEMMA-quota"]:
        if k in M:
            X[k] = copy_method(M[k])
    return X, dict(a1=a1chk, loto=lotochk)


def alias_devsel(X, bl):
    """DEVSEL@anchor = the bootstrapped row of the dev-selected source (same runs, same replicates)."""
    for an, _ in E10_ANCHORS:
        k = f"SS:{bl}@{an}"
        if bl and k in X:
            X[f"DEVSEL@{an}"] = {**X[k], "key": f"DEVSEL@{an}",
                                 "label": f"dev-selected single source ({bl}) + Steps 1+3, anchor {an}"}


def e10_keys():
    out = []
    for an, _ in E10_ANCHORS:
        out += [f"SS:{s}@{an}" for s in LANGS] + [f"DEVSEL@{an}", f"TRENS@{an}"]
    return out


def stat_row(Ms, k, tg):
    """Seed-averaged Macro-F1 / predicted positive rate of row k (mean over targets tg) and Δ PAME − row."""
    row = dict(macro_f1=mean_of(Ms, k, tg, "obs"), pred_rate=mean_of(Ms, k, tg, "rate"))
    if len(tg) == 1:
        m = Ms[tg[0]][k]
        row["seeds"] = ",".join(map(str, m["seeds"])) if m["seeds"] else "single run"
    else:
        row["seeds"] = ";".join(f"{t}:{len(Ms[t][k]['obs'])}" for t in tg)
    for ver, tag in [("R", "rerun"), ("F", "fixed")]:
        pr = pair_row(Ms, "PAME", k, tg, ver)
        if pr:
            row.update({f"diff_{tag}": pr["diff"], f"d_lo_{tag}": pr["d_lo"], f"d_hi_{tag}": pr["d_hi"],
                        f"p_{tag}": pr["p"]})
    return row


def run_e10(store, MX, PIBAR, BL):
    rows = []
    for t in TARGETS + ["agg4"]:
        tg = AGGL if t == "agg4" else [t]
        for k in e10_keys():
            if not all(k in MX[x] for x in tg):
                continue
            src, an = k.split("@")
            src = src.replace("SS:", "")
            if src == "DEVSEL":
                src = f"DEVSEL ({BL[t]})" if t != "agg4" else "DEVSEL (" + ",".join(BL[x] for x in AGGL) + ")"
            elif src == "TRENS":
                src = "TR seed-ensemble"
            if t == "agg4":
                av = np.nan
            elif an == "own":
                s0 = BL[t] if k.startswith("DEVSEL") else ("TR" if k.startswith("TRENS") else src)
                av = store.train_prior[s0]
            else:
                av = PIBAR[t] if an == "pibar_t" else 0.5
            rows.append(dict(target=t, row=k, source=src, anchor=an, anchor_value=av, **stat_row(MX, k, tg)))
    E10 = save(pd.DataFrame(rows), "E10_matched_anchor")
    steps = [("TR-ZS", "SS:TR@own", "1 TR zero-shot (0.5) -> TR + Steps 1+3, own anchor pi_train(TR)"),
             ("SS:TR@own", "SS:TR@pibar_t", "2 own anchor -> matched anchor pibar_t"),
             ("SS:TR@pibar_t", "PAME", "3 TR + Steps 1+3 (matched anchor) -> PAME (adding the other four sources)"),
             ("TR-ZS", "PAME", "total TR zero-shot -> PAME (= 1 + 2 + 3)"),
             ("TRENS@pibar_t", "PAME", "alt. TR seed-ensemble + Steps 1+3 (matched anchor) -> PAME"),
             ("DEVSEL@pibar_t", "PAME", "alt. dev-selected single source + Steps 1+3 (matched anchor) -> PAME")]
    rows = []
    for t in [x for x in TARGETS if x != "TR"] + ["agg4"]:
        tg = AGGL if t == "agg4" else [t]
        tot = 0.0
        for a_, b_, lab in steps:
            pr = pair_row(MX, b_, a_, tg, "R")
            if pr is None:
                continue
            if lab[0] in "123":
                tot += pr["diff"]
            if lab.startswith("total"):
                assert abs(tot - pr["diff"]) < 1e-9, (t, tot, pr["diff"])
            rows.append(dict(target=t, step=lab, from_row=a_, to_row=b_, mf1_from=mean_of(MX, a_, tg, "obs"),
                             mf1_to=mean_of(MX, b_, tg, "obs"), diff=pr["diff"], d_lo=pr["d_lo"], d_hi=pr["d_hi"],
                             p=pr["p"]))
    save(pd.DataFrame(rows), "E10_decomposition")
    return E10


def run_e11(store, MX, PIBAR, CHK):
    keys = ["NAIVE@0.5", "MAJ@0.5", "NAIVE+S3", "NAIVE-PF+S3", "NAIVE-PF-quota", "A6", "LOTO@0.5", "LOTO+S3",
            "LOTO-PF+S3", "LOTO-PF-quota", "GEMMA-quota"]
    rows = []
    for t in TARGETS + ["agg4"]:
        tg = AGGL if t == "agg4" else [t]
        for k in keys:
            if not all(k in MX[x] for x in tg):
                continue
            rows.append(dict(target=t, row=k, label=MX[tg[0]][k]["label"] if t != "agg4" else "",
                             step3_rerun="yes" if any(r["rerun"] is not None for r in MX[tg[0]][k]["runs"]) else
                             "no (fixed)", **stat_row(MX, k, tg)))
    save(pd.DataFrame(rows), "E11_priorfree")
    save(pd.DataFrame([c for x in CHK for c in x["a1"]]), "E11_A1check")
    save(pd.DataFrame([c for x in CHK for c in x["loto"]]), "E11_loto_prior")
    # naive ensemble: predicted positive rates (support for the Introduction statement)
    rows, srows = [], []
    for t in TARGETS:
        y = store.test_y[t]; S = srcs(t)
        sr = {s: float(np.mean([(store.run(s, sd).test_prob[t] >= 0.5).mean() for sd in SEEDS
                                if store.run(s, sd) is not None])) for s in S}
        for s in S:
            srows.append(dict(target=t, source=s, train_prior=store.train_prior[s],
                              eff_prior=store.run(s, SEEDS[0]).eff_prior, pred_rate_05=sr[s], true_rate=y.mean()))
        rows.append(dict(target=t, true_rate=y.mean(), pibar_t=PIBAR[t],
                         mean_eff_prior=float(np.mean([store.run(s, SEEDS[0]).eff_prior for s in S])),
                         mean_source_rate_05=float(np.mean(list(sr.values()))),
                         naive05_rate=float(np.mean(MX[t]["NAIVE@0.5"]["rate"])),
                         maj05_rate=float(np.mean(MX[t]["MAJ@0.5"]["rate"])),
                         naive_pf_s3_rate=float(np.mean(MX[t]["NAIVE-PF+S3"]["rate"])),
                         pame_rate=float(np.mean(MX[t]["PAME"]["rate"])),
                         naive05_mf1=float(np.mean(MX[t]["NAIVE@0.5"]["obs"])),
                         pame_mf1=float(np.mean(MX[t]["PAME"]["obs"]))))
        rows[-1]["naive05_minus_true"] = rows[-1]["naive05_rate"] - rows[-1]["true_rate"]
        rows[-1]["pame_minus_true"] = rows[-1]["pame_rate"] - rows[-1]["true_rate"]
    R = pd.DataFrame(rows)
    for nm, tg in [("agg4", AGGL), ("six", TARGETS)]:
        q = R[R.target.isin(tg)]
        R = pd.concat([R, pd.DataFrame([dict(target=nm, naive05_abs_err=q.naive05_minus_true.abs().mean(),
                                             pame_abs_err=q.pame_minus_true.abs().mean(),
                                             naive05_rate_range=q.naive05_rate.max() - q.naive05_rate.min(),
                                             true_rate_range=q.true_rate.max() - q.true_rate.min(),
                                             pame_rate_range=q.pame_rate.max() - q.pame_rate.min())])],
                      ignore_index=True)
    save(R, "E11_naive_rates")
    save(pd.DataFrame(srows), "E11_source_rates")


def eval_rows(y, idx, sp):
    """(Macro-F1, k) on every resample row of idx for one spec: ('fixed', pred), ('plugin', q) with k* recomputed on
    the resampled pool, ('quota', score, k), ('oracle', score): best top-k cut on the resample labels (ANALYSIS ONLY)."""
    m, n = idx.shape
    Y = y[idx]; P = Y.sum(1); rr = np.arange(m)
    if sp[0] == "fixed":
        Pr = sp[1][idx].astype(bool)
        k = Pr.sum(1)
        return mf1_counts((Y.astype(bool) & Pr).sum(1), k, P, n), k
    Qr = sp[1][idx]
    o = np.argsort(-Qr, axis=1, kind="stable")
    cy = np.concatenate([np.zeros((m, 1)), np.cumsum(np.take_along_axis(Y, o, 1), 1)], 1)
    if sp[0] == "plugin":
        k = plugin_k_rows(np.take_along_axis(Qr, o, 1))
    elif sp[0] == "quota":
        k = np.full(m, int(sp[2]))
    else:
        allk = mf1_counts(cy, np.arange(n + 1)[None, :], P[:, None], n)
        k = np.argmax(allk, axis=1)
    return mf1_counts(cy[rr, k], k, P, n), k


E12_LABEL = {"PAME": "PAME", "A6": "A6 quota (top round(pibar_t n) by U)", "PAME_anchor05": "PAME with anchor 0.5",
             "NAIVE_PF_S3": "prior-free naive + Step 3 (= A1)", "GEMMA_quota": "Gemma quota",
             "TRZS_05": "TR zero-shot at 0.5 (TR: in-language reference)",
             "ORACLE_cut": "ORACLE best top-k cut of U (analysis only)"}


def run_e12(store, MM, PIBAR):
    long, AG = [], {}
    for t in TARGETS:
        y = store.test_y[t]; n = len(y); M = MM[t]
        kq = int(np.floor(PIBAR[t] * n + 0.5))
        pr = M["PAME"]["runs"]
        meth = {"PAME": [("plugin", r["q"]) for r in pr],
                "A6": [("quota", r["U"], kq) for r in pr],
                "PAME_anchor05": [("plugin", expit(r["U"])) for r in pr],
                "NAIVE_PF_S3": [("plugin", run_cfg(store, r["seed"], srcs(t), {t}, test_pool(store, r["seed"], t),
                                                   "A1")["q"]) for r in pr]}
        if "GEMMA-quota" in M:
            meth["GEMMA_quota"] = [("quota", M["GEMMA-quota"]["runs"][0]["rerun"][1], kq)]
        if "TR-ZS" in M:
            meth["TRZS_05"] = [("fixed", np.asarray(r["pred"], int)) for r in M["TR-ZS"]["runs"]]
        meth["ORACLE_cut"] = [("oracle", r["U"]) for r in pr]
        # identity check: on the original test set every spec reproduces the stored decision
        ident = np.arange(n)[None, :]
        for r, sp in zip(pr, meth["PAME"]):
            assert abs(eval_rows(y, ident, sp)[0][0] - mf1(y, r["pred"])) < 1e-12
        for r, sp in zip(pr, meth["A6"]):
            assert abs(eval_rows(y, ident, sp)[0][0] - mf1(y, quantile_decision(r["U"], PIBAR[t])[0])) < 1e-12
        for r, sp in zip(pr, meth["ORACLE_cut"]):
            assert abs(eval_rows(y, ident, sp)[0][0] - mf1(y, oracle_threshold(y, r["U"]))) < 1e-12
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        for p in E12_PREVS:
            npos = int(np.floor(p * n + 0.5))
            rng = np.random.default_rng([RNG_SEED, 12, LANGS.index(t), int(round(p * 100))])
            idx = np.concatenate([pos[rng.integers(0, len(pos), (E12_R, npos))],
                                  neg[rng.integers(0, len(neg), (E12_R, n - npos))]], axis=1)
            idx = rng.permuted(idx, axis=1)          # random pool order (ties are broken by position)
            for nm, specs in meth.items():
                F, K = zip(*[eval_rows(y, idx, sp) for sp in specs])
                f, r_ = np.mean(F, axis=0), np.mean(K, axis=0) / n
                long.append(dict(target=t, n=n, prevalence=p, n_pos=npos, method=nm, n_runs=len(specs),
                                 mf1_mean=f.mean(), mf1_p2_5=np.percentile(f, 2.5), mf1_p97_5=np.percentile(f, 97.5),
                                 rate_mean=r_.mean(), rate_p2_5=np.percentile(r_, 2.5),
                                 rate_p97_5=np.percentile(r_, 97.5)))
                if t in AGGL:
                    AG.setdefault((p, nm), []).append((f, r_))
        log(f"E12 {t} done")
    for (p, nm), v in AG.items():
        if len(v) != len(AGGL):
            continue
        f = np.mean([a for a, _ in v], axis=0); r_ = np.mean([b for _, b in v], axis=0)
        long.append(dict(target="agg4", n=np.nan, prevalence=p, n_pos=np.nan, method=nm, n_runs=np.nan,
                         mf1_mean=f.mean(), mf1_p2_5=np.percentile(f, 2.5), mf1_p97_5=np.percentile(f, 97.5),
                         rate_mean=r_.mean(), rate_p2_5=np.percentile(r_, 2.5), rate_p97_5=np.percentile(r_, 97.5)))
    Lg = pd.DataFrame(long)
    save(Lg, "E12_prevalence")
    order = [k for k in E12_LABEL if k in set(Lg.method)]
    for val, name in [("mf1_mean", "E12_mf1_wide"), ("rate_mean", "E12_rate_wide")]:
        W = Lg.pivot_table(index=["target", "prevalence"], columns="method", values=val, sort=False).reset_index()
        W = W[["target", "prevalence"] + [c for c in order if c in W.columns]]
        W["_o"] = W.target.map({t: i for i, t in enumerate(TARGETS + ["agg4"])})
        W = W.sort_values(["_o", "prevalence"], kind="stable").drop(columns="_o")
        W.columns.name = None
        save(W, name)


def run_e13(MM, B):
    rows = []
    for N in FS_NS:
        k = f"FS{N}"
        for t in FIVE + ["agg4"]:
            tg = AGGL if t == "agg4" else [t]
            miss = [x for x in tg if k not in MM[x]]
            if miss:
                rows.append(dict(target=t, N=N, note=f"no few-shot runs for {','.join(miss)}"))
                continue
            pr = pair_row(MM, "PAME", k, tg, "R")
            d, d2 = pr["_d"], pr["_d2"]
            lo, hi = np.percentile(d, [5, 95]); lo2, hi2 = np.percentile(d2, [5, 95])
            p_l = ((d <= -EQ_MARGIN).sum() + 1) / (len(d) + 1)
            p_u = ((d >= EQ_MARGIN).sum() + 1) / (len(d) + 1)
            eq = bool(lo > -EQ_MARGIN and hi < EQ_MARGIN)
            eq2 = bool(lo2 > -EQ_MARGIN and hi2 < EQ_MARGIN)
            rows.append(dict(target=t, N=N, fewshot_runs=";".join(f"{x}:{MM[x][k]['n_runs']}" for x in tg),
                             pame_mf1=mean_of(MM, "PAME", tg, "obs"), fewshot_mf1=mean_of(MM, k, tg, "obs"),
                             diff=pr["diff"], ci90_lo=lo, ci90_hi=hi, ci95_lo=pr["d_lo"], ci95_hi=pr["d_hi"],
                             p_tost=max(p_l, p_u), p_lower=p_l, p_upper=p_u, margin=EQ_MARGIN,
                             decision="equivalent" if eq else "not shown equivalent",
                             ci90_lo_seed_item=lo2, ci90_hi_seed_item=hi2,
                             decision_seed_item="equivalent" if eq2 else "not shown equivalent", B=len(d)))
    save(pd.DataFrame(rows), "E13_tost")


def run_e14(store, MM, UDEV):
    rows = []
    for t in TARGETS:
        y = store.test_y[t]; n = len(y); nd = len(store.dev_y[t])
        pr = MM[t]["PAME"]["runs"]
        lf = float(np.mean([mf1(y, r["pred"]) for r in pr])); lf_rate = float(np.mean([r["pred"].mean() for r in pr]))
        for N in LABEL_BUDGETS:
            if N >= nd:
                rows.append(dict(target=t, N=N, n_dev=nd, note=f"dev set has {nd} items; N not possible"))
                continue
            vals, rates, anchors, diffs, thr = [], [], [], [], []
            for r in pr:
                sd = r["seed"]; Ut = r["U"]; Ud = UDEV[(t, sd)]
                rng = np.random.default_rng([RNG_SEED, 8, LANGS.index(t), N, sd])      # the same draws as E8b
                f0 = mf1(y, r["pred"])
                for _ in range(N_LABEL_DRAWS):
                    sub = rng.choice(nd, N, replace=False)
                    yl = store.dev_y[t][sub]
                    pih = float(yl.mean())
                    pred, k = plugin_decision(expit(Ut + float(logit(pih))))
                    f = mf1(y, pred)
                    vals.append(f); rates.append(k / n); anchors.append(pih); diffs.append(f - f0)
                    us = Ud[sub]; o = np.argsort(-us, kind="stable"); ys = yl[o]
                    tp = np.concatenate([[0], np.cumsum(ys)])
                    kb = int(np.argmax(mf1_counts(tp, np.arange(N + 1), ys.sum(), N)))
                    thr.append(mf1(y, (Ut >= k_to_tau(us[o], kb)).astype(int)))
            fsr = [x for x in MM[t].get(f"FS{N}", {}).get("runs", [])]
            fsm = (float(np.mean([np.mean([mf1(y, x["pred"]) for x in fsr if x["seed"] == s])
                                  for s in sorted({x["seed"] for x in fsr})])) if fsr else np.nan)
            rows.append(dict(target=t, N=N, n_dev=nd, n_values=len(vals), anchor_mean=np.mean(anchors),
                             anchor_p2_5=np.percentile(anchors, 2.5), anchor_p97_5=np.percentile(anchors, 97.5),
                             true_test_rate=y.mean(), mf1_mean=np.mean(vals), mf1_p2_5=np.percentile(vals, 2.5),
                             mf1_p97_5=np.percentile(vals, 97.5), pred_rate_mean=np.mean(rates),
                             pame_label_free=lf, pame_label_free_rate=lf_rate, diff_mean=np.mean(diffs),
                             diff_p2_5=np.percentile(diffs, 2.5), diff_p97_5=np.percentile(diffs, 97.5),
                             e8b_threshold_mean=np.mean(thr), fewshot_mf1=fsm, fewshot_n_runs=len(fsr)))
    E14 = pd.DataFrame(rows)
    ag = []
    for N in LABEL_BUDGETS:
        q = E14[(E14.N == N) & E14.target.isin(AGGL)]
        if "mf1_mean" in q and q.mf1_mean.notna().sum() == len(AGGL):
            ag.append(dict(target="agg4", N=N, mf1_mean=q.mf1_mean.mean(), pame_label_free=q.pame_label_free.mean(),
                           diff_mean=q.diff_mean.mean(), e8b_threshold_mean=q.e8b_threshold_mean.mean(),
                           fewshot_mf1=q.fewshot_mf1.mean() if q.fewshot_mf1.notna().all() else np.nan))
    save(pd.concat([E14, pd.DataFrame(ag)], ignore_index=True), "E14_anchor_labels")


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--bks", type=int, default=1000, help="bootstrap replicates of the KS p-value (E4c)")
    ap.add_argument("--only", default=None,
                    help="comma-separated subset of analyses to (re)compute, e.g. 'E10,E12' (default: all E1-E14). "
                         "The report is always rebuilt; sections not computed are read from their CSVs on disk.")
    a = ap.parse_args(argv)
    only = parse_only(a.only)

    def run(e):
        return e in only

    B = a.B
    t0 = time.time()
    log(f"analyses computed in this invocation: {', '.join(sorted(only, key=lambda e: int(e[1:])))}")
    log("loading predictions (pame.load_store)")
    store = P2.load_store(False)
    for nt in store.notes:
        log("note:", nt)
    fs, fs_notes = load_fewshot(store)
    for nt in fs_notes:
        log("note:", nt)

    # ---------- check: run_cfg reproduces pame.run_variant
    for t in TARGETS:
        for sd in SEEDS:
            for key in VARIANTS:
                r0 = run_variant(store, t, sd, key)
                if r0 is None:
                    continue
                S = ["TR"] if key == "A8" else srcs(t)
                r1 = run_cfg(store, sd, S, {t}, test_pool(store, sd, t), key)
                assert np.array_equal(r0["pred"], r1["pred"]) and np.allclose(r0["U"], r1["U"]), (t, sd, key)
    log("check passed: run_cfg == pame.run_variant for every (target, seed, variant)")

    # ---------- methods + bootstrap per target
    MM, NOTES, PIBAR, BL = {}, [], {}, {}
    for t in TARGETS:
        tt = time.time()
        M, notes, pibar, bl = assemble(store, t, fs)
        if any(run(e) for e in NEED_BOOT):
            bootstrap_methods(t, store.test_y[t], M, B)
        MM[t], PIBAR[t], BL[t] = M, pibar, bl
        NOTES += notes
        log(f"bootstrap {t}: {len(M)} methods, B = {B} ({time.time() - tt:.1f}s)")
    UDEV = {}

    def fill_udev():
        """U of PAME (Steps 1-2) on the target's unlabelled DEV inputs (same computation as E2a)."""
        for t in TARGETS:
            for sd in SEEDS:
                if (t, sd) not in UDEV:
                    UDEV[(t, sd)] = run_cfg(store, sd, srcs(t), {t}, dev_pool(store, sd, t), "main")["U"]

    # ================================================================ E1
    if run("E1"):
        log("E1")
        old_main = pd.read_csv(TAB / "PARTIAL_T17_pame.csv") if (TAB / "PARTIAL_T17_pame.csv").exists() else None
        old_pair = (pd.read_csv(TAB / "PARTIAL_T17_pame_paired.csv")
                    if (TAB / "PARTIAL_T17_pame_paired.csv").exists() else None)
        rows = []
        for t in TARGETS:
            A = MM[t]["PAME"]
            for c in ["TR-ZS", "best-LF-single"]:
                if c not in MM[t]:
                    continue
                row = dict(target=t, contrast=f"PAME - {c}", comparator=MM[t][c]["label"],
                           family="primary (Holm m=8)" if t in AGGL else "outside family (E9)")
                for ver, tag in [("R", "rerun"), ("F", "fixed")]:
                    ps = paired_stats(t, A, MM[t][c], ver)
                    row.update({f"{k}_{tag}": v for k, v in ps.items() if not k.startswith("_") and k != "seeds_common"})
                    row["seeds"] = ps["seeds_common"]
                if old_pair is not None:
                    o = old_pair[(old_pair.target == t) & (old_pair.comparison == f"PAME - {c}")]
                    if len(o):
                        row.update(pamev2_B2000_lo=o.d_lo.iloc[0], pamev2_B2000_hi=o.d_hi.iloc[0],
                                   pamev2_B2000_p=o.p_item.iloc[0])
                rows.append(row)
        E1 = pd.DataFrame(rows)
        fam = E1.family.str.startswith("primary")
        for col, out in [("p_item_rerun", "p_holm_rerun"), ("p_two_level_rerun", "p_holm_two_level_rerun"),
                         ("p_item_fixed", "p_holm_fixed")]:
            E1[out] = np.nan
            E1.loc[fam, out] = holm(E1.loc[fam, col].to_numpy(float))
        E1["width_rerun"] = E1.d_hi_rerun - E1.d_lo_rerun
        E1["width_fixed"] = E1.d_hi_fixed - E1.d_lo_fixed
        E1["width_ratio_rerun_over_fixed"] = E1.width_rerun / E1.width_fixed
        E1 = save(E1, "E1_primary")

        rows = []
        for t in TARGETS:
            A = MM[t]["PAME"]
            v_r, v_f = A["R"]["R"].mean(0), A["R"]["F"].mean(0)
            lo_r, hi_r = ci(v_r); lo_f, hi_f = ci(v_f)
            lo2, hi2 = ci(two_level_vec(A["R"]["R"], t))
            row = dict(target=t, n_items=len(store.test_y[t]), macro_f1=np.mean(A["obs"]), ci_lo_rerun=lo_r,
                       ci_hi_rerun=hi_r, ci_lo_fixed=lo_f, ci_hi_fixed=hi_f, ci2_lo_rerun=lo2, ci2_hi_rerun=hi2,
                       width_rerun=hi_r - lo_r, width_fixed=hi_f - lo_f, boot_sd_rerun=v_r.std(ddof=1),
                       boot_sd_fixed=v_f.std(ddof=1))
            if old_main is not None:
                o = old_main[(old_main.target == t) & (old_main.row == "main")]
                if len(o):
                    row.update(pamev2_B2000_lo=o.ci_low.iloc[0], pamev2_B2000_hi=o.ci_high.iloc[0])
            rows.append(row)
        E1c = save(pd.DataFrame(rows), "E1_pame_ci")

        # stratified agg4 (targets resampled independently: per-target resamples use independent seeds)
        rows = []
        comp_keys = [k for k in MM["KO"] if k not in ("PAME",)]
        for k in ["PAME"] + comp_keys:
            if not all(k in MM[t] for t in AGGL):
                rows.append(dict(method=k, label=MM["KO"].get(k, {}).get("label", k), note="not available for all four"))
                continue
            lab = MM["KO"][k]["label"].split(" (")[0] if k.startswith("SS+S13") else MM["KO"][k]["label"]
            val = np.mean([np.mean(MM[t][k]["obs"]) for t in AGGL])
            row = dict(method=k, label=lab, kind=MM["KO"][k]["kind"], agg4_macro_f1=val,
                       seeds_per_target=";".join(f"{t}:{len(MM[t][k]['obs'])}" for t in AGGL))
            for ver, tag in [("R", "rerun"), ("F", "fixed")]:
                v = np.mean([MM[t][k]["R"][ver].mean(0) for t in AGGL], axis=0)
                row[f"ci_lo_{tag}"], row[f"ci_hi_{tag}"] = ci(v)
                if k != "PAME":
                    ds, obs = [], []
                    for t in AGGL:
                        ps = paired_stats(t, MM[t]["PAME"], MM[t][k], ver)
                        ds.append(ps["_d"]); obs.append(ps["diff"])
                    d = np.mean(ds, axis=0)
                    row[f"diff_{tag}"] = float(np.mean(obs))
                    row[f"d_lo_{tag}"], row[f"d_hi_{tag}"] = ci(d)
                    row[f"p_{tag}"] = pval(d)
            rows.append(row)
        E1a = save(pd.DataFrame(rows), "E1_agg4")

    # ================================================================ E2
    if run("E2"):
        log("E2")
        rows = []
        UDEV = {}
        for t in TARGETS:
            y = store.test_y[t]
            for sd in SEEDS:
                pm = run_cfg(store, sd, srcs(t), {t}, test_pool(store, sd, t), "main")
                rd = run_cfg(store, sd, srcs(t), {t}, dev_pool(store, sd, t), "main")   # target DEV inputs, no labels
                UDEV[(t, sd)] = rd["U"]
                qs = np.sort(rd["q"])[::-1]
                tau = k_to_tau(qs, rd["k"])
                pred = (pm["q"] >= tau).astype(int)
                rows.append(dict(target=t, seed=sd, n_dev=len(rd["q"]), k_dev=rd["k"], dev_pool_rate=rd["k"] / len(rd["q"]),
                                 tau=tau, test_pred_rate=pred.mean(), mf1_devpool=mf1(y, pred),
                                 mf1_transductive=mf1(y, pm["pred"]), test_rate_transductive=pm["pred"].mean(),
                                 true_test_rate=y.mean()))
        E2s = pd.DataFrame(rows)
        E2 = E2s.groupby("target", sort=False).agg(n_dev=("n_dev", "first"), dev_pool_rate=("dev_pool_rate", "mean"),
                                                    test_pred_rate=("test_pred_rate", "mean"),
                                                    mf1_devpool=("mf1_devpool", "mean"),
                                                    mf1_devpool_sd=("mf1_devpool", "std"),
                                                    mf1_transductive=("mf1_transductive", "mean"),
                                                    test_rate_transductive=("test_rate_transductive", "mean"),
                                                    true_test_rate=("true_test_rate", "first")).reset_index()
        E2["diff_devpool_minus_transductive"] = E2.mf1_devpool - E2.mf1_transductive
        E2 = pd.concat([E2, pd.DataFrame([dict(target="agg4", **{c: E2[E2.target.isin(AGGL)][c].mean() for c in
                                                                 ["mf1_devpool", "mf1_transductive",
                                                                  "diff_devpool_minus_transductive"]})])],
                       ignore_index=True)
        E2 = save(E2, "E2_devpool")

        rows = []
        for t in TARGETS:
            y = store.test_y[t]; n = len(y)
            pm = {sd: run_cfg(store, sd, srcs(t), {t}, test_pool(store, sd, t), "main") for sd in SEEDS}
            for m in POOL_SIZES + [n]:
                rng = np.random.default_rng([RNG_SEED, 2, LANGS.index(t), m])
                vc, va = [], []
                for d in range(N_SUBSETS):
                    sub = np.sort(rng.choice(n, m, replace=False)) if m < n else np.arange(n)
                    comp = np.setdiff1d(np.arange(n), sub)
                    fc, fa = [], []
                    for sd in SEEDS:
                        q = pm[sd]["q"]
                        pr, k = plugin_decision(q[sub])
                        tau = k_to_tau(np.sort(q[sub])[::-1], k)
                        pred = (q >= tau).astype(int)
                        fa.append(mf1(y, pred))
                        if len(comp):
                            fc.append(mf1(y[comp], pred[comp]))
                    va.append(np.mean(fa))
                    if fc:
                        vc.append(np.mean(fc))
                rows.append(dict(target=t, pool_size=m if m < n else f"full ({n})", n_subsets=N_SUBSETS if m < n else 1,
                                 mf1_all_mean=np.mean(va), mf1_all_p2_5=np.percentile(va, 2.5),
                                 mf1_all_p97_5=np.percentile(va, 97.5),
                                 mf1_comp_mean=np.mean(vc) if vc else np.nan,
                                 mf1_comp_p2_5=np.percentile(vc, 2.5) if vc else np.nan,
                                 mf1_comp_p97_5=np.percentile(vc, 97.5) if vc else np.nan,
                                 mf1_transductive=np.mean([mf1(y, pm[sd]["pred"]) for sd in SEEDS])))
        E2p = save(pd.DataFrame(rows), "E2_poolsize")

    # ================================================================ E3
    if run("E3"):
        log("E3")
        order = ["PAME", "TR-ZS", "best-LF-single", "NAIVE@0.5", "MAJ@0.5", "NAIVE+S3"]
        rows = []
        for t in TARGETS + ["agg4"]:
            tgts = AGGL if t == "agg4" else [t]
            keys = order + sorted(k for k in MM[tgts[0]] if k.startswith("SS+S13")) + \
                ["DEVSEL+S13", "TRENS+S13", "GEMMA@0.5", "GEMMA+S3", "GEMMA-quota", "PAME+GEMMA6", "LOTO@0.5", "LOTO+S3",
                 "ORACLE-thr"]
            for k in keys:
                if t == "agg4":
                    if not all(k in MM[x] for x in AGGL):
                        continue
                    e = E1a[E1a.method == k]
                    if not len(e):
                        continue
                    e = e.iloc[0]
                    rows.append(dict(target="agg4", row=k, method=e.label, kind=e.kind, macro_f1=e.agg4_macro_f1,
                                     pred_rate=np.mean([np.mean(MM[x][k]["rate"]) for x in AGGL]),
                                     diff_fixed=e.get("diff_fixed"), d_lo_fixed=e.get("d_lo_fixed"),
                                     d_hi_fixed=e.get("d_hi_fixed"), p_fixed=e.get("p_fixed"),
                                     diff_rerun=e.get("diff_rerun"), d_lo_rerun=e.get("d_lo_rerun"),
                                     d_hi_rerun=e.get("d_hi_rerun"), p_rerun=e.get("p_rerun"),
                                     seeds=e.seeds_per_target, step3_rerun=""))
                    continue
                if k not in MM[t]:
                    continue
                m = MM[t][k]
                row = dict(target=t, row=k, method=m["label"], kind=m["kind"], macro_f1=np.mean(m["obs"]),
                           macro_f1_sd=np.std(m["obs"], ddof=1) if len(m["obs"]) > 1 else 0.0,
                           pred_rate=np.mean(m["rate"]), true_rate=store.test_y[t].mean(),
                           seeds=",".join(map(str, m["seeds"])) if m["seeds"] else "single run",
                           step3_rerun="yes" if any(r["rerun"] is not None for r in m["runs"]) else "no (fixed)")
                if k != "PAME":
                    for ver, tag in [("F", "fixed"), ("R", "rerun")]:
                        ps = paired_stats(t, MM[t]["PAME"], m, ver)
                        if ps:
                            row.update({f"diff_{tag}": ps["diff"], f"d_lo_{tag}": ps["d_lo"], f"d_hi_{tag}": ps["d_hi"],
                                        f"p_{tag}": ps["p_item"]})
                            if tag == "rerun":
                                row["p_two_level_rerun"] = ps["p_two_level"]
                rows.append(row)
        E3 = save(pd.DataFrame(rows), "E3_comparators")

    # ================================================================ E4
    if run("E4"):
        log("E4")
        rows = []
        for s in LANGS:
            for sd in SEEDS:
                r = store.run(s, sd)
                if r is None:
                    continue
                a_, b_ = fit_bcts([logit(r.dev_prob[s])], [store.dev_y[s]])          # own-language calibration
                zd, yd = logit(r.dev_prob[s]), store.dev_y[s]
                pdv = (r.dev_prob[s] >= 0.5)
                tpr, fpr = pdv[yd == 1].mean(), pdv[yd == 0].mean()
                x1, x0 = np.sort(zd[yd == 1]), np.sort(zd[yd == 0])
                for t in LANGS:
                    zt = logit(r.test_prob[t]); yt = store.test_y[t]; pit = yt.mean()
                    em, hit = em_prior_bounded(a_ * zt + b_)
                    rate = (r.test_prob[t] >= 0.5).mean()
                    bb = (rate - fpr) / (tpr - fpr) if tpr != fpr else np.nan
                    ks = ks_mix(zt, x1, x0, pit)
                    rng = np.random.default_rng([RNG_SEED, 4, LANGS.index(s), LANGS.index(t), sd])
                    n1, n0, nt = len(x1), len(x0), len(zt)
                    cnt = 0
                    for _ in range(a.bks):
                        lab = rng.random(nt) < pit
                        xt = np.where(lab, x1[rng.integers(0, n1, nt)], x0[rng.integers(0, n0, nt)])
                        cnt += ks_mix(xt, x1[rng.integers(0, n1, n1)], x0[rng.integers(0, n0, n0)], pit) >= ks
                    rows.append(dict(source=s, target=t, seed=sd, control=(s == t), true_rate=pit, a_own=a_, b_own=b_,
                                     em_prior=em, em_hit_bound=hit, em_abs_err=abs(em - pit), own_dev_tpr=tpr,
                                     own_dev_fpr=fpr, pred_rate_05=rate, bbse=bb,
                                     bbse_in_01=bool(0 <= bb <= 1) if not np.isnan(bb) else False,
                                     bbse_abs_err=abs(bb - pit), ks=ks, ks_p=(cnt + 1) / (a.bks + 1)))
            log(f"E4 source {s} done")
        E4s = save(pd.DataFrame(rows), "E4_labelshift_seed")
        E4 = E4s.groupby(["source", "target"], sort=False).agg(
            control=("control", "first"), true_rate=("true_rate", "first"), em_prior=("em_prior", "mean"),
            em_bound_hits=("em_hit_bound", "sum"), em_abs_err=("em_abs_err", "mean"), bbse=("bbse", "mean"),
            bbse_outside_01=("bbse_in_01", lambda v: int((~v.astype(bool)).sum())), bbse_abs_err=("bbse_abs_err", "mean"),
            ks=("ks", "mean"), ks_p_max=("ks_p", "max"), ks_n_p_lt_05=("ks_p", lambda v: int((v < 0.05).sum())),
            n_seeds=("seed", "count")).reset_index()
        E4 = save(E4, "E4_labelshift")
        rows = []
        for s in LANGS:
            for ctl in [False, True]:
                q = E4[(E4.source == s) & (E4.control == ctl)]
                rows.append(dict(source=s, pairs="own test set (control)" if ctl else "cross-lingual (t != s)",
                                 n_pairs=len(q), em_mae=q.em_abs_err.mean(), em_bound_hits=int(q.em_bound_hits.sum()),
                                 bbse_mae=q.bbse_abs_err.mean(), bbse_outside_01=int(q.bbse_outside_01.sum()),
                                 ks_mean=q.ks.mean(), ks_n_p_lt_05=int(q.ks_n_p_lt_05.sum()), n_tests=int(q.n_seeds.sum())))
        E4m = save(pd.DataFrame(rows), "E4_summary")

    # ================================================================ E5
    if run("E5"):
        log("E5")
        rows, rrows = [], []
        for t in TARGETS:
            y = store.test_y[t]; n = len(y)
            for pb in PIBAR_GRID + ["pibar_t"]:
                fP, fA, rP, rA = [], [], [], []
                for sd in SEEDS:
                    U = MM[t]["PAME"]["runs"][SEEDS.index(sd)]["U"]
                    p_ = PIBAR[t] if pb == "pibar_t" else pb
                    pred, k = plugin_decision(expit(U + float(logit(p_))))
                    pq, kq = quantile_decision(U, p_)
                    fP.append(mf1(y, pred)); fA.append(mf1(y, pq)); rP.append(pred.mean()); rA.append(pq.mean())
                rows.append(dict(target=t, pibar=f"{pb:.1f}" if pb != "pibar_t" else "pibar_t", pibar_value=p_,
                                 pame_mf1=np.mean(fP), a6_mf1=np.mean(fA), pame_rate=np.mean(rP), a6_rate=np.mean(rA)))
            orc = [oracle_threshold(y, r["U"]).mean() for r in MM[t]["PAME"]["runs"]]
            rrows.append(dict(target=t, true_rate=y.mean(), pibar_t=PIBAR[t], trzs_rate=np.mean(MM[t]["TR-ZS"]["rate"]),
                              pame_rate=np.mean(MM[t]["PAME"]["rate"]),
                              a6_rate=np.floor(PIBAR[t] * n + 0.5) / n, oracle_rate=np.mean(orc)))
        E5 = pd.DataFrame(rows)
        ag = E5[E5.target.isin(AGGL)].groupby("pibar", sort=False)[["pame_mf1", "a6_mf1"]].mean().reset_index()
        ag["target"] = "agg4"
        E5 = save(pd.concat([E5, ag], ignore_index=True), "E5_anchor")
        E5r = pd.DataFrame(rrows)
        for c in ["trzs", "pame", "a6", "oracle"]:
            E5r[f"{c}_abs_err"] = (E5r[f"{c}_rate"] - E5r.true_rate).abs()
        E5r = save(E5r, "E5_rates")
        rows = []
        for nm, tg in [("agg4 (KO, JA, FI, HU)", AGGL), ("five (KO, JA, FI, HU, EN)", FIVE), ("six (+TR)", TARGETS)]:
            q = E5r[E5r.target.isin(tg)]
            for c in ["trzs", "pame", "a6", "oracle"]:
                rho = float(spearmanr(q[f"{c}_rate"], q.true_rate)[0]) if q[f"{c}_rate"].nunique() > 1 else np.nan
                rows.append(dict(targets=nm, method={"trzs": "TR zero-shot", "pame": "PAME", "a6": "A6 quota",
                                                     "oracle": "ORACLE threshold"}[c], spearman_rho=rho,
                                 mean_abs_rate_error=q[f"{c}_abs_err"].mean()))
        E5c = save(pd.DataFrame(rows), "E5_rate_corr")

    # ================================================================ E6
    if run("E6"):
        log("E6")
        rows = []
        for t in TARGETS:
            for l in srcs(t):
                S = srcs(t, extra=(l,))
                yl = store.dev_y[l]
                for sd in SEEDS:
                    for key in CFG_KEYS_E6:
                        r = run_cfg(store, sd, S, {t, l}, dev_pool(store, sd, l), key)
                        if r is None:
                            continue
                        rows.append(dict(target=t, pseudo_target=l, seed=sd, config=key, n_pool=len(yl),
                                         dev_mf1=mf1(yl, r["pred"])))
        E6l = save(pd.DataFrame(rows), "E6_nested_long")
        rows = []
        for t in TARGETS:
            y = store.test_y[t]
            for key in CFG_KEYS_E6:
                q = E6l[(E6l.target == t) & (E6l.config == key)]
                te = [mf1(y, run_cfg(store, sd, srcs(t), {t}, test_pool(store, sd, t), key)["pred"]) for sd in SEEDS]
                rows.append(dict(target=t, config=key, label=CFG_LABEL[key], dev_score=q.dev_mf1.mean(),
                                 n_pseudo_targets=q.pseudo_target.nunique(), test_mf1=np.mean(te)))
        E6 = pd.DataFrame(rows)
        E6["rank_dev"] = E6.groupby("target").dev_score.rank(ascending=False, method="min").astype(int)
        E6["rank_test"] = E6.groupby("target").test_mf1.rank(ascending=False, method="min").astype(int)
        E6 = save(E6, "E6_nested")
        rows = []
        for t in TARGETS:
            q = E6[E6.target == t].reset_index(drop=True)
            i = int(np.argmax(q.dev_score.to_numpy()))       # ties -> first in CFG_KEYS_E6 order (main first)
            mn = q[q.config == "main"].iloc[0]
            rows.append(dict(target=t, selected=q.config[i], selected_label=q.label[i], dev_score=q.dev_score[i],
                             test_mf1_selected=q.test_mf1[i], test_mf1_main=mn.test_mf1,
                             diff_selected_minus_main=q.test_mf1[i] - mn.test_mf1, main_rank_dev=int(mn.rank_dev),
                             ranking_dev=" > ".join(q.sort_values("dev_score", ascending=False, kind="stable").config)))
        E6s = pd.DataFrame(rows)
        E6s = pd.concat([E6s, pd.DataFrame([dict(target="agg4", test_mf1_selected=E6s[E6s.target.isin(AGGL)]
                                                 .test_mf1_selected.mean(),
                                                 test_mf1_main=E6s[E6s.target.isin(AGGL)].test_mf1_main.mean())])],
                        ignore_index=True)
        E6s.loc[E6s.target == "agg4", "diff_selected_minus_main"] = E6s.test_mf1_selected - E6s.test_mf1_main
        E6s = save(E6s, "E6_selection")

    # ================================================================ E7
    if run("E7"):
        log("E7")
        rows = []
        for s in LANGS:
            for l in LANGS:
                if l == s:
                    continue
                yl = store.dev_y[l]; v = []
                for sd in SEEDS:
                    r = store.run(s, sd)
                    if r is None:
                        continue
                    p = r.dev_prob[l]; pr = (p >= 0.5)
                    v.append(dict(auroc=auroc(yl, p), rate=pr.mean(), fpr=pr[yl == 0].mean(), fnr=(~pr)[yl == 1].mean()))
                v = pd.DataFrame(v).mean()
                disp = v.rate - yl.mean()
                rows.append(dict(source=s, dev_lang=l, n_dev=len(yl), auroc=v.auroc, pred_rate=v.rate, true_rate=yl.mean(),
                                 displacement=disp, fpr=v.fpr, fnr=v.fnr,
                                 direction="under" if disp < -0.05 else ("over" if disp > 0.05 else "within 0.05")))
        E7 = save(pd.DataFrame(rows), "E7_devdiag")
        rows = []
        for s in LANGS:
            q = E7[E7.source == s]
            rows.append(dict(source=s, mean_auroc=q.auroc.mean(), n_under=int((q.direction == "under").sum()),
                             n_over=int((q.direction == "over").sum()), n_within=int((q.direction == "within 0.05").sum()),
                             mean_abs_displacement=q.displacement.abs().mean(),
                             under_langs=",".join(q[q.direction == "under"].dev_lang),
                             over_langs=",".join(q[q.direction == "over"].dev_lang)))
        E7m = save(pd.DataFrame(rows), "E7_summary")

    # ================================================================ E8
    if run("E8"):
        log("E8")
        fill_udev()
        rows = []
        for t in FIVE:
            for N in FS_NS:
                k = f"FS{N}"
                if k not in MM[t]:
                    rows.append(dict(target=t, N=N, n_runs=0, note="no few-shot runs"))
                    continue
                F = MM[t][k]
                row = dict(target=t, N=N, n_runs=F["n_runs"], seeds=",".join(map(str, F["seeds"])),
                           fewshot_mf1=np.mean(F["obs"]), pame_mf1=np.mean(MM[t]["PAME"]["obs"]))
                for ver, tag in [("R", "rerun"), ("F", "fixed")]:
                    ps = paired_stats(t, MM[t]["PAME"], F, ver)
                    row.update({f"diff_{tag}": ps["diff"], f"d_lo_{tag}": ps["d_lo"], f"d_hi_{tag}": ps["d_hi"],
                                f"p_item_{tag}": ps["p_item"], f"p_two_level_{tag}": ps["p_two_level"]})
                rows.append(row)
        E8 = save(pd.DataFrame(rows), "E8_fewshot")
        rows = []
        for t in TARGETS:
            y = store.test_y[t]; nd = len(store.dev_y[t])
            for N in LABEL_BUDGETS:
                if N >= nd:
                    rows.append(dict(target=t, N=N, n_dev=nd, note=f"dev set has {nd} items; N not possible"))
                    continue
                vals = []
                for sd in SEEDS:
                    Ut = MM[t]["PAME"]["runs"][SEEDS.index(sd)]["U"]
                    Ud = UDEV[(t, sd)]
                    rng = np.random.default_rng([RNG_SEED, 8, LANGS.index(t), N, sd])
                    for d in range(N_LABEL_DRAWS):
                        sub = rng.choice(nd, N, replace=False)
                        yl = store.dev_y[t][sub]; us = Ud[sub]
                        o = np.argsort(-us, kind="stable"); ys = yl[o]; kk = np.arange(N + 1)
                        tp = np.concatenate([[0], np.cumsum(ys)]); P_ = ys.sum()
                        kb = int(np.argmax(mf1_counts(tp, kk, P_, N)))
                        tau = k_to_tau(us[o], kb)
                        vals.append(mf1(y, (Ut >= tau).astype(int)))
                fsm = MM[t][f"FS{N}"] if f"FS{N}" in MM.get(t, {}) else None
                rows.append(dict(target=t, N=N, n_dev=nd, n_values=len(vals), pame_N_mean=np.mean(vals),
                                 pame_N_p2_5=np.percentile(vals, 2.5), pame_N_p97_5=np.percentile(vals, 97.5),
                                 pame_label_free=np.mean(MM[t]["PAME"]["obs"]),
                                 fewshot_mf1=np.mean(fsm["obs"]) if fsm else np.nan,
                                 fewshot_n_runs=fsm["n_runs"] if fsm else 0))
        E8b = save(pd.DataFrame(rows), "E8_labels")

    # ================================================================ E10-E14 (added analyses)
    if run("E10") or run("E11"):
        log("E10/E11: assembling and bootstrapping the matched-anchor and prior-free comparators")
        MX, CHK = {}, []
        for t in TARGETS:
            tt = time.time()
            MX[t], chk = assemble_x(store, t, MM[t], PIBAR[t], BL[t])
            CHK.append(chk)
            bootstrap_methods(t, store.test_y[t], MX[t], B)
            alias_devsel(MX[t], BL[t])
            log(f"bootstrap (E10/E11) {t}: {len(MX[t])} methods, B = {B} ({time.time() - tt:.1f}s)")
        if run("E10"):
            log("E10")
            run_e10(store, MX, PIBAR, BL)
        if run("E11"):
            log("E11")
            run_e11(store, MX, PIBAR, CHK)
    if run("E12"):
        log("E12")
        run_e12(store, MM, PIBAR)
    if run("E13"):
        log("E13")
        run_e13(MM, B)
    if run("E14"):
        log("E14")
        fill_udev()
        run_e14(store, MM, UDEV)

    # ================================================================ report
    log("report")
    write_report(store, B, a.bks, NOTES + fs_notes, MM, BL, PIBAR, t0, only)
    ok = verify()
    log(f"report check: {'PASSED' if ok else 'FAILED'} ({len(REG)} table lines, {len(PROSE)} prose numbers)")
    log(f"done ({time.time() - t0:.0f}s)")
    return 0 if ok else 1


def ks_mix(xt, x1, x0, pi):
    """sup_x |F_target(x) - (pi F_1(x) + (1 - pi) F_0(x))| over all jump points (x1, x0 must be sorted)."""
    xs = np.sort(xt)
    g = np.concatenate([xs, x1, x0])
    Ft = np.searchsorted(xs, g, "right") / len(xs)
    F1 = np.searchsorted(x1 if np.all(x1[:-1] <= x1[1:]) else np.sort(x1), g, "right") / len(x1)
    F0 = np.searchsorted(x0 if np.all(x0[:-1] <= x0[1:]) else np.sort(x0), g, "right") / len(x0)
    return float(np.abs(Ft - pi * F1 - (1 - pi) * F0).max())


# ================================================================================================ report writer
def rd(name):
    return pd.read_csv(TAB / f"T18_{name}.csv")


def write_report(store, B, bks, notes, MM, BL, PIBAR, t0, only=None):
    REG.clear(); PROSE.clear()
    only = set(ALL_E) if only is None else only
    old = ["E1_primary", "E1_pame_ci", "E1_agg4", "E2_devpool", "E2_poolsize", "E3_comparators", "E4_labelshift",
           "E4_summary", "E5_anchor", "E5_rates", "E5_rate_corr", "E6_nested", "E6_selection", "E7_devdiag",
           "E7_summary", "E8_fewshot", "E8_labels"]
    miss = [x for x in old if not (TAB / f"T18_{x}.csv").exists()]
    if miss:
        raise SystemExit(f"report: missing {miss}; run the script once without --only")
    E1, E1c, E1a = rd("E1_primary"), rd("E1_pame_ci"), rd("E1_agg4")
    E2, E2p, E3 = rd("E2_devpool"), rd("E2_poolsize"), rd("E3_comparators")
    E4, E4m, E5, E5r, E5c = rd("E4_labelshift"), rd("E4_summary"), rd("E5_anchor"), rd("E5_rates"), rd("E5_rate_corr")
    E6, E6s, E7, E7m, E8, E8b = rd("E6_nested"), rd("E6_selection"), rd("E7_devdiag"), rd("E7_summary"), \
        rd("E8_fewshot"), rd("E8_labels")
    L = ["# PAME: additional analyses E1-E14 (auto-generated by src/pame_supplementary.py)\n",
         "Method: Prior-Anchored Multi-source Ensemble (PAME) = (1) transfer calibration of each source on the DEV sets "
         "of L \\ {t, s} with language/class-balanced weights, (2) uniform log-linear pooling U, (3) prior-anchored "
         "operating point q = sigma(U + logit pibar_t), pibar_t = mean training positive rate of the sources, plug-in "
         "expected-Macro-F1 top-k* rule on the unlabelled target pool. Implementation: src/pame.py (imported, "
         "unchanged); `run_cfg` in this script reproduces `pame.run_variant` exactly for every target, seed and "
         "variant (asserted at run time).\n",
         f"Targets: {', '.join(TARGETS)} (TR = E9, outside the Holm family). agg4 = mean over KO, JA, FI, HU. Seeds "
         f"{SEEDS}. Bootstrap replicates B = {B} (all item bootstraps; resamples identical across methods within a "
         f"target, generated from the fixed seed {RNG_SEED}). Run time {time.time() - t0:.0f} s. CPU only.\n",
         "Label use: target TEST labels are read only for scoring and for rows marked ORACLE / analysis-only (E12 "
         "uses them to build prevalence-shifted resamples). Target DEV labels are read only in E8b and E14 (budgeted "
         "labels). In E6 the pseudo-target's DEV labels are used for selection; the real target is excluded from every "
         "calibration set and pool.\n"]
    if only != set(ALL_E):
        L.append(f"Computed in this invocation: {', '.join(sorted(only, key=lambda e: int(e[1:])))}; the other "
                 "sections were rebuilt from their CSVs on disk (possibly from an earlier run and prediction set).\n")
    if notes:
        L += ["## Availability notes\n"] + [f"- {n}" for n in notes] + [""]

    # ---------------- E1
    L += ["## E1 Transduction-aware uncertainty\n",
          "**Procedure.** For each target t, B item resamples of t's test set (indices drawn with replacement; the "
          "same resamples for every method). In every replicate the resampled inputs are treated as the unlabelled "
          "pool and Step 3 is re-run: q (fixed: it depends only on DEV-calibrated sources and training rates) is "
          "re-sorted on the resampled pool, k* is recomputed with eq. (7), the top-k* resampled items are predicted "
          "positive, and Macro-F1 is computed with the resampled labels ('re-run k*'). The 'fixed-k*' version keeps "
          "the predictions made on the full test pool (as in pame.py). Comparators: TR zero-shot (file predictions, "
          "tau = 0.5) and the best label-free single source (dev-selected by `pame.best_label_free_single`: mean "
          "DEV Macro-F1 on L \\ {t, s}; predictions at 0.5). Δ = PAME − comparator, seed-averaged Macro-F1 on common "
          "seeds; p = two-sided bootstrap sign test (count + 1)/(B + 1). Holm over one family of m = 8 (2 contrasts x "
          "KO, JA, FI, HU). Two-level: in each replicate the three seeds are also drawn with replacement (shared draw "
          "for both methods) on top of the item resample. Data read: test probabilities of the source models, DEV "
          "predictions/labels of non-target languages (calibration, source selection), target test labels for "
          "scoring only.\n",
          "### Primary family (Holm m = 8) and TR (E9)\n",
          md("E1_primary", E1, [("target", None), ("contrast", None), ("diff_rerun", "+.3f"),
                                (("d_lo_rerun", "d_hi_rerun"), "+.3f"), ("p_item_rerun", "p"),
                                ("p_holm_rerun", "p"), (("d2_lo_rerun", "d2_hi_rerun"), "+.3f"),
                                ("p_two_level_rerun", "p"), ("p_holm_two_level_rerun", "p")],
             ["target", "contrast", "Δ", "95% CI (re-run k*)", "p", "p Holm", "95% CI (seed×item)",
              "p (seed×item)", "p Holm (seed×item)"]), "",
          "### Re-run k* versus fixed k* (and pame.py's B = 2000 fixed-k* bootstrap)\n",
          md("E1_primary", E1, [("target", None), ("contrast", None), (("d_lo_rerun", "d_hi_rerun"), "+.3f"),
                                (("d_lo_fixed", "d_hi_fixed"), "+.3f"),
                                (("pamev2_B2000_lo", "pamev2_B2000_hi"), "+.3f"), ("width_rerun", ".3f"),
                                ("width_fixed", ".3f"), ("width_ratio_rerun_over_fixed", ".2f"),
                                ("p_item_fixed", "p"), ("p_holm_fixed", "p")],
             ["target", "contrast", "CI re-run", "CI fixed", "CI pame (B=2000)", "width re-run", "width fixed",
              "ratio", "p fixed", "p Holm fixed"]), "",
          "### PAME Macro-F1 intervals\n",
          md("E1_pame_ci", E1c, [("target", None), ("n_items", "d"), ("macro_f1", ".3f"),
                                 (("ci_lo_rerun", "ci_hi_rerun"), ".3f"), (("ci_lo_fixed", "ci_hi_fixed"), ".3f"),
                                 (("pamev2_B2000_lo", "pamev2_B2000_hi"), ".3f"), (("ci2_lo_rerun", "ci2_hi_rerun"),
                                                                                    ".3f"),
                                 ("width_rerun", ".3f"), ("width_fixed", ".3f")],
             ["target", "n", "Macro-F1", "CI re-run", "CI fixed", "CI pame (B=2000)", "CI seed×item re-run",
              "width re-run", "width fixed"]), "",
          "### Stratified bootstrap of agg4\n",
          "Each target's test set is resampled independently (the per-target resamples above use independent seeds), "
          "the agg4 value of a replicate is the mean of the four per-target seed-averaged Macro-F1 values; Δ = PAME − "
          "row. Rows available for only some targets are omitted.\n",
          md("E1_agg4", E1a[E1a.agg4_macro_f1.notna()],
             [("method", None), ("agg4_macro_f1", ".3f"), (("ci_lo_rerun", "ci_hi_rerun"), ".3f"),
              (("ci_lo_fixed", "ci_hi_fixed"), ".3f"), ("diff_rerun", "+.3f"),
              (("d_lo_rerun", "d_hi_rerun"), "+.3f"), ("p_rerun", "p"), (("d_lo_fixed", "d_hi_fixed"), "+.3f"),
              ("p_fixed", "p"), ("seeds_per_target", None)],
             ["row", "agg4 Macro-F1", "CI re-run", "CI fixed", "Δ PAME−row", "CI Δ re-run", "p re-run",
              "CI Δ fixed", "p fixed", "runs per target"]), ""]
    i_p = E1a.index[E1a.method == "PAME"][0]
    rr = E1.width_ratio_rerun_over_fixed
    L.append(f"Summary: agg4 PAME = {num('E1_agg4', E1a, i_p, 'agg4_macro_f1', '.3f')} with stratified 95% CI "
             f"[{num('E1_agg4', E1a, i_p, 'ci_lo_rerun', '.3f')}, {num('E1_agg4', E1a, i_p, 'ci_hi_rerun', '.3f')}] "
             f"(re-run k*) vs [{num('E1_agg4', E1a, i_p, 'ci_lo_fixed', '.3f')}, "
             f"{num('E1_agg4', E1a, i_p, 'ci_hi_fixed', '.3f')}] (fixed k*). Across the "
             f"{len(E1)} contrasts the re-run/fixed CI-width ratio ranges from {rr.min():.2f} to {rr.max():.2f}; "
             f"{int((E1[E1.family.str.startswith('primary')].p_holm_rerun < 0.05).sum())} of 8 primary contrasts have "
             f"Holm-adjusted p < 0.05 (re-run k*, item bootstrap) and "
             f"{int((E1[E1.family.str.startswith('primary')].p_holm_two_level_rerun < 0.05).sum())} of 8 with the "
             f"seed×item bootstrap.\n")

    # ---------------- E2
    L += ["## E2 Inductive variants (no test-pool adaptation)\n",
          "**(a) DEV pool.** Steps 1-2 as in PAME; q is computed on the target's DEV inputs (source-model DEV "
          "probabilities on t; target DEV labels never read), the plug-in rule gives k* on that pool, tau = midpoint "
          "of the k*-th and (k*+1)-th largest dev q, and every test item is classified independently by q >= tau. "
          "Dev pools: HU 40 and FI 99 items.\n",
          md("E2_devpool", E2, [("target", None), ("n_dev", "d"), ("dev_pool_rate", ".3f"), ("test_pred_rate", ".3f"),
                                ("true_test_rate", ".3f"), ("mf1_devpool", ".3f"), ("mf1_devpool_sd", ".3f"),
                                ("mf1_transductive", ".3f"), ("diff_devpool_minus_transductive", "+.3f")],
             ["target", "n dev", "dev-pool k*/n", "test pred.+ rate", "true test rate", "Macro-F1 dev-pool",
              "sd (seeds)", "Macro-F1 transductive", "Δ"]), "",
          f"**(b) Pool-size curve.** For pool size m in {POOL_SIZES}, {N_SUBSETS} random subsets of m test inputs "
          "(without replacement; the same subsets for the three seeds); tau is computed from the subset exactly as in "
          "(a) and applied item-by-item. Reported for the complementary items (never in the pool; primary) and for "
          "all test items; each value is the seed-averaged Macro-F1 of one subset; mean and 2.5/97.5 percentiles "
          "over subsets. 'full' = the whole test set as pool (= transductive PAME up to ties).\n",
          md("E2_poolsize", E2p, [("target", None), ("pool_size", None), ("mf1_comp_mean", ".3f"),
                                  (("mf1_comp_p2_5", "mf1_comp_p97_5"), ".3f"), ("mf1_all_mean", ".3f"),
                                  (("mf1_all_p2_5", "mf1_all_p97_5"), ".3f"), ("mf1_transductive", ".3f")],
             ["target", "pool", "Macro-F1 complement", "2.5-97.5%", "Macro-F1 all items", "2.5-97.5%",
              "transductive PAME"]), ""]
    ia = E2.index[E2.target == "agg4"][0]
    L.append(f"Summary: agg4 Macro-F1 dev-pool {num('E2_devpool', E2, ia, 'mf1_devpool', '.3f')} vs transductive "
             f"{num('E2_devpool', E2, ia, 'mf1_transductive', '.3f')} "
             f"(Δ {num('E2_devpool', E2, ia, 'diff_devpool_minus_transductive', '+.3f')}).\n")

    # ---------------- E3
    L += ["## E3 Same-operating-point comparators (label-free with respect to the target)\n",
          "**Procedure.** All rows use the same five source models (or the stated model). naive ensemble: mean of the "
          "five raw posteriors >= 0.5; majority vote: >= 3 of 5 sources with p >= 0.5; naive + Step 3: U = mean raw "
          "logit (no calibration), q = sigma(U + logit pibar_t), plug-in rule; single source s + Steps 1+3: s "
          "calibrated on DEV of L \\ {t, s}, pibar = training rate of s, plug-in rule (s = TR is ablation A8); "
          "dev-selected single source: the source chosen by `best_label_free_single`; TR seed-ensemble: mean of the "
          "three TR models' calibrated u, pibar = pi_train(TR), plug-in (one run); Gemma (file `prob_pos` = p(1|x)): "
          "at 0.5, + Step 3 with U = logit p (clipped to [1e-15, 1-1e-15], ties broken by item order) and pibar_t, "
          "and a quota of round(pibar_t n) items by p; PAME + Gemma as a sixth source: Gemma has no DEV predictions, "
          "so its BCTS map is fitted on the TEST sets of the other five languages (labelled: calibrated on other "
          "languages' test sets; target excluded); LOTO joint (one model trained on the five other languages; "
          "missing seeds listed in the notes): at 0.5 and + Step 3 with U = logit p and pibar_t, no calibration. Δ = "
          "PAME − row on common seeds (single-run rows vs every PAME seed); 'fixed' keeps all predictions fixed, "
          "'re-run' re-runs Step 3 inside each replicate for PAME and for every row that has a Step 3 (rows at 0.5 "
          "are fixed). agg4 rows: stratified bootstrap.\n",
          md("E3_comparators", E3, [("target", None), ("row", None), ("macro_f1", ".3f"), ("pred_rate", ".3f"),
                                    ("diff_fixed", "+.3f"), (("d_lo_fixed", "d_hi_fixed"), "+.3f"),
                                    ("p_fixed", "p"), ("diff_rerun", "+.3f"), (("d_lo_rerun", "d_hi_rerun"), "+.3f"),
                                    ("p_rerun", "p"), ("seeds", None)],
             ["target", "row", "Macro-F1", "pred.+ rate", "Δ fixed", "CI fixed", "p fixed", "Δ re-run",
              "CI re-run", "p re-run", "seeds"]), "",
          "Row keys: " + "; ".join(f"{k} = {v}" for k, v in
                                   E3[E3.target == "KO"][["row", "method"]].itertuples(index=False)) + ".\n"]

    # ---------------- E4
    L += ["## E4 Label-shift checks\n",
          "**Procedure** (per source model s, seed, and test set t; t = s rows are the in-language control). "
          "(a) EM prior (Saerens et al., 2002): s is calibrated by BCTS with balanced weights on its OWN dev set "
          "(u = a z + b, reference prior 1/2), and the maximum-likelihood prior of t's test scores is found by "
          f"bisection on the EM fixed point within [{EM_LO}, {EM_HI}] ('bound hit' = estimate at a bound). "
          "(b) BBSE (Lipton et al., 2018): TPR and FPR of s at p >= 0.5 on its own dev set; pi_hat = "
          "(rate_pred − FPR)/(TPR − FPR) with rate_pred the predicted positive rate on t's test set. "
          "(c) ANALYSIS-ONLY goodness of fit (uses the TRUE target test prior): two-sample KS statistic between the "
          "distribution of s's scores on t's test set and the label-shift mixture pi_t F_1 + (1 − pi_t) F_0 of s's "
          f"own-dev class-conditional score distributions; p-value from {bks} bootstrap replicates (pseudo-target "
          "of size n_t drawn from the mixture; class-conditional dev samples resampled). Under pure label shift the "
          "EM/BBSE estimates should match the true target rate and KS should be small.\n",
          "### Summary per source\n",
          md("E4_summary", E4m, [("source", None), ("pairs", None), ("n_pairs", "d"), ("em_mae", ".3f"),
                                 ("em_bound_hits", "d"), ("bbse_mae", ".3f"), ("bbse_outside_01", "d"),
                                 ("ks_mean", ".3f"), ("ks_n_p_lt_05", "d"), ("n_tests", "d")],
             ["source", "test sets", "pairs", "EM mean abs. error", "EM bound hits", "BBSE mean abs. error",
              "BBSE outside [0,1]", "KS mean", "KS p<0.05", "tests (pairs x seeds)"]), "",
          "### Per (source, target), seed-averaged\n",
          md("E4_labelshift", E4, [("source", None), ("target", None), ("true_rate", ".3f"), ("em_prior", ".3f"),
                                   ("em_bound_hits", "d"), ("bbse", ".3f"), ("bbse_outside_01", "d"), ("ks", ".3f"),
                                   ("ks_p_max", "p"), ("ks_n_p_lt_05", "d")],
             ["source", "test set", "true rate", "EM prior", "EM bound hits", "BBSE", "BBSE outside [0,1]", "KS",
              "max p (seeds)", "seeds p<0.05"]), ""]
    cr = E4m[E4m.pairs.str.startswith("cross")]
    L.append(f"Summary: cross-lingual pairs: {int(cr.em_bound_hits.sum())} EM bound hits and "
             f"{int(cr.bbse_outside_01.sum())} BBSE estimates outside [0, 1] out of {int(cr.n_tests.sum())} "
             f"(pair x seed) tests; KS p < 0.05 in {int(cr.ks_n_p_lt_05.sum())} of {int(cr.n_tests.sum())}. "
             f"Own-test controls: {int(E4m[~E4m.pairs.str.startswith('cross')].ks_n_p_lt_05.sum())} of "
             f"{int(E4m[~E4m.pairs.str.startswith('cross')].n_tests.sum())} with KS p < 0.05.\n")

    # ---------------- E5
    L += ["## E5 Anchor sensitivity and prevalence tracking\n",
          "**Procedure.** U as in PAME; pibar_t replaced by a fixed value pibar in the prior anchor (PAME, plug-in "
          "rule) and in the quota (A6, top round(pibar n) items). Seed-averaged test Macro-F1.\n",
          md("E5_anchor", E5, [("target", None), ("pibar", None), ("pame_mf1", ".3f"), ("a6_mf1", ".3f"),
                               ("pame_rate", ".3f"), ("a6_rate", ".3f")],
             ["target", "pibar", "PAME Macro-F1", "A6 Macro-F1", "PAME pred.+ rate", "A6 pred.+ rate"]), "",
          "### Predicted positive rate vs true rate\n",
          md("E5_rates", E5r, [("target", None), ("true_rate", ".3f"), ("pibar_t", ".3f"), ("trzs_rate", ".3f"),
                               ("pame_rate", ".3f"), ("a6_rate", ".3f"), ("oracle_rate", ".3f")],
             ["target", "true rate", "pibar_t", "TR zero-shot", "PAME", "A6", "ORACLE threshold"]), "",
          md("E5_rate_corr", E5c, [("targets", None), ("method", None), ("spearman_rho", ".2f"),
                                   ("mean_abs_rate_error", ".3f")],
             ["targets", "method", "Spearman rho (pred. rate vs true rate)", "mean abs. rate error"]), "",
          "With four (five) targets Spearman rho takes few distinct values; it is descriptive only.\n"]

    # ---------------- E6
    L += ["## E6 Nested dev-only configuration selection ('PAME-dev-selected')\n",
          "**Procedure.** For target t and each candidate configuration C, for each pseudo-target l in L \\ {t}: "
          "sources L \\ {t, l}, transfer-calibration sets L \\ {t, l, s} (A2: {s}; A3 weights: dev AUROC on L \\ {t, l, "
          "s}), pibar = mean training rate of the four sources, pool = l's unlabelled DEV inputs, scored with l's DEV "
          "labels (Macro-F1); dev score = mean over the five pseudo-targets and three seeds. The configuration with "
          "the highest dev score (ties: first in the list, main first) is applied to t with the five sources and "
          "scored on t's test set. Target t's labels and t's dev data are never used. Dev pools are small for HU (40) "
          "and FI (99).\n",
          md("E6_selection", E6s, [("target", None), ("selected", None), ("dev_score", ".3f"),
                                   ("test_mf1_selected", ".3f"), ("test_mf1_main", ".3f"),
                                   ("diff_selected_minus_main", "+.3f"), ("main_rank_dev", "d"),
                                   ("ranking_dev", None)],
             ["target", "selected", "dev score", "test Macro-F1 (selected)", "test Macro-F1 (PAME main)", "Δ",
              "rank of main (dev)", "dev ranking"]), "",
          "### Dev score and test Macro-F1 of every configuration\n",
          md("E6_nested", E6, [("target", None), ("config", None), ("dev_score", ".3f"), ("rank_dev", "d"),
                               ("test_mf1", ".3f"), ("rank_test", "d")],
             ["target", "config", "dev score", "dev rank", "test Macro-F1", "test rank"]), ""]

    # ---------------- E7
    L += ["## E7 Dev-set diagnosis of the source models\n",
          "**Procedure.** For every source model s (mean over the three seeds) and every other language l: AUROC on "
          "l's DEV set, predicted positive rate at p >= 0.5 vs the true dev rate (displacement = predicted − true; "
          "'under' < −0.05, 'over' > +0.05), FPR and FNR. Only DEV data are used.\n",
          md("E7_summary", E7m, [("source", None), ("mean_auroc", ".3f"), ("n_under", "d"), ("n_over", "d"),
                                 ("n_within", "d"), ("mean_abs_displacement", ".3f"), ("under_langs", None),
                                 ("over_langs", None)],
             ["source", "mean AUROC", "# under", "# over", "# within", "mean abs. displacement", "under on",
              "over on"]), "",
          md("E7_devdiag", E7, [("source", None), ("dev_lang", None), ("n_dev", "d"), ("auroc", ".3f"),
                                ("pred_rate", ".3f"), ("true_rate", ".3f"), ("displacement", "+.3f"), ("fpr", ".3f"),
                                ("fnr", ".3f"), ("direction", None)],
             ["source", "dev language", "n", "AUROC", "pred.+ rate", "true rate", "displacement", "FPR", "FNR",
              "direction"]), ""]

    # ---------------- E8
    # which few-shot N lack an agg4 row (derived from the files present; was hard-coded text) [fix by verifier C]
    _fsm = []
    for _N in FS_NS:
        _ts = [t for t in AGGL if not ((E8.target == t) & (E8.N == _N) & (E8.n_runs.fillna(0) > 0)).any()]
        if _ts:
            _fsm.append(f"N = {_N} is missing for {', '.join(_ts)}")
    _fsm_txt = f"; {'; '.join(_fsm)}, so no agg4 row" if _fsm else ""
    L += ["## E8 Label budget\n",
          "**(a) Few-shot vs PAME.** Few-shot runs: XLM-R-base trained on TR + N labelled target items from the "
          "target's pool split (3 seeds x up to 3 draws; incomplete files skipped). Pairing choice: for each seed k "
          "the few-shot value is the mean Macro-F1 over that seed's available draws, paired with PAME seed k. Item "
          "bootstrap on the same resamples (PAME re-run k* and fixed k*); seed×item: seeds drawn with replacement "
          "(shared draw). Δ = PAME − few-shot.\n",
          md("E8_fewshot", E8[E8.n_runs > 0], [("target", None), ("N", "d"), ("n_runs", "d"), ("fewshot_mf1", ".3f"),
                                               ("pame_mf1", ".3f"), ("diff_rerun", "+.3f"),
                                               (("d_lo_rerun", "d_hi_rerun"), "+.3f"), ("p_item_rerun", "p"),
                                               ("p_two_level_rerun", "p"), ("p_item_fixed", "p"),
                                               ("p_two_level_fixed", "p")],
             ["target", "N", "few-shot runs", "few-shot Macro-F1", "PAME Macro-F1", "Δ PAME−FS", "CI (re-run)",
              "p item (re-run)", "p seed×item (re-run)", "p item (fixed)", "p seed×item (fixed)"]), "",
          f"agg4 (stratified item bootstrap, from T18_E1_agg4.csv{_fsm_txt}):\n",
          md("E1_agg4", E1a[E1a.method.astype(str).str.startswith("FS") & E1a.agg4_macro_f1.notna()],
             [("method", None), ("agg4_macro_f1", ".3f"), ("diff_rerun", "+.3f"),
              (("d_lo_rerun", "d_hi_rerun"), "+.3f"), ("p_rerun", "p"), ("p_fixed", "p")],
             ["few-shot", "agg4 Macro-F1", "Δ PAME−FS", "CI (re-run)", "p (re-run)", "p (fixed)"]), "",
          f"**(b) PAME + N labels.** N labelled items drawn without replacement from the target's DEV set "
          f"({N_LABEL_DRAWS} draws per N and seed; N < dev size); U (PAME Steps 1-2) on those items; the top-k cut "
          "maximising Macro-F1 on the N labels (smallest maximiser) gives tau = midpoint of the k-th and (k+1)-th "
          "largest U; test items are classified by U >= tau. Mean and 2.5/97.5 percentiles over the 3 x 20 values. "
          "The few-shot column uses the same N (labels from the pool split, not dev).\n",
          md("E8_labels", E8b[E8b.n_values.notna()],
             [("target", None), ("N", "d"), ("n_dev", "d"), ("pame_N_mean", ".3f"),
              (("pame_N_p2_5", "pame_N_p97_5"), ".3f"), ("pame_label_free", ".3f"), ("fewshot_mf1", ".3f"),
              ("fewshot_n_runs", "d")],
             ["target", "N", "dev size", "PAME + N labels", "2.5-97.5%", "PAME (0 labels)", "few-shot (same N)",
              "few-shot runs"]), ""]

    # ---------------- E9
    L += ["## E9 TR as target\n",
          "TR is included as a sixth target in E1 (outside the Holm family), E2, E3, E5, E6 and E8b; its 'TR-ZS' row "
          "is the supervised in-language TR model (reference, not zero-shot). Few-shot runs do not exist for TR.\n"]
    report_new(L, store, PIBAR, BL)
    (TAB / "EXTRA_REPORT.md").write_text("\n".join(L), encoding="utf-8")


def have(*names):
    return all((TAB / f"T18_{x}.csv").exists() for x in names)


def naive_summary(NR):
    T = NR[NR.target.isin(TARGETS)]
    c = "E11_naive_rates"
    s = []
    for col, lab in [("naive05_rate", "the naive ensemble's predicted positive rate"), ("true_rate", "the true rate"),
                     ("mean_eff_prior", "the mean effective training prior of the five sources")]:
        i0, i1 = T[col].idxmin(), T[col].idxmax()
        s.append(f"{lab} ranges from {num(c, NR, i0, col, '.3f')} ({NR.at[i0, 'target']}) to {num(c, NR, i1, col, '.3f')} "
                 f"({NR.at[i1, 'target']})")
    out = "Summary: across the six targets, " + "; ".join(s) + "."
    w = NR.index[NR.target == "agg4"]
    if len(w):
        out += (f" agg4 mean absolute rate error: naive {num(c, NR, w[0], 'naive05_abs_err', '.3f')}, PAME "
                f"{num(c, NR, w[0], 'pame_abs_err', '.3f')}.")
    return out + "\n"


def report_new(L, store, PIBAR, BL):
    """Sections E10-E14 (each from its CSVs on disk; skipped with a note if not computed yet)."""
    # ---------------- E10
    L.append("## E10 Matched-anchor single-source comparators\n")
    if not have("E10_matched_anchor", "E10_decomposition"):
        L.append("Not computed yet (run `python src/pame_supplementary.py --only E10`).\n")
    else:
        E10, D = rd("E10_matched_anchor"), rd("E10_decomposition")
        L += ["**Procedure.** Every single-source Steps 1+3 row of E3 is re-run with three anchors in q = sigma(u_s + "
              "logit anchor): 'own' = the source's own training rate pi_train(s) (as in E3; s = TR is ablation A8), "
              "'pibar_t' = PAME's anchor (mean training rate of the five sources of t) and the fixed value 0.5. Step 1 "
              "(BCTS on the DEV sets of L \\ {t, s}) and the plug-in rule are unchanged. Rows: each source s; the "
              "dev-selected single source (`best_label_free_single`); TR (= SS:TR); the TR seed-ensemble (mean of the "
              "three TR models' calibrated u, one run). Δ = PAME − row, seed-averaged Macro-F1 on common seeds; item "
              "bootstrap with B replicates shared with every other row of the target, Step 3 re-run inside each "
              "replicate for PAME and for the row ('re-run'); agg4 = stratified bootstrap (mean of the per-target "
              "replicate Δ). Only target test inputs (no labels) enter Steps 1-3.\n",
              "### Decomposition: TR zero-shot -> PAME (re-run k*)\n",
              "Step 3 isolates the contribution of adding the other four sources at an identical operating-point rule "
              "and anchor (TR + Steps 1+3 with anchor pibar_t vs PAME). Steps 1 + 2 + 3 add up to the total (checked "
              "at run time).\n",
              md("E10_decomposition", D, [("target", None), ("step", None), ("mf1_from", ".3f"), ("mf1_to", ".3f"),
                                          ("diff", "+.3f"), (("d_lo", "d_hi"), "+.3f"), ("p", "p")],
                 ["target", "step", "Macro-F1 from", "Macro-F1 to", "Δ (to − from)", "95% CI", "p"]), ""]
        i3 = D.index[(D.target == "agg4") & D.step.str.startswith("3")]
        if len(i3):
            i3 = i3[0]
            L.append(f"Summary: agg4, adding the other four sources to TR + Steps 1+3 at the matched anchor changes "
                     f"Macro-F1 from {num('E10_decomposition', D, i3, 'mf1_from', '.3f')} to "
                     f"{num('E10_decomposition', D, i3, 'mf1_to', '.3f')} (Δ "
                     f"{num('E10_decomposition', D, i3, 'diff', '+.3f')}, 95% CI "
                     f"[{num('E10_decomposition', D, i3, 'd_lo', '+.3f')}, "
                     f"{num('E10_decomposition', D, i3, 'd_hi', '+.3f')}], p = "
                     f"{num('E10_decomposition', D, i3, 'p', 'p')}).\n")
        L += ["### All single-source rows\n",
              md("E10_matched_anchor", E10,
                 [("target", None), ("row", None), ("source", None), ("anchor", None), ("anchor_value", ".3f"),
                  ("macro_f1", ".3f"), ("pred_rate", ".3f"), ("diff_rerun", "+.3f"),
                  (("d_lo_rerun", "d_hi_rerun"), "+.3f"), ("p_rerun", "p"), ("diff_fixed", "+.3f"),
                  ("p_fixed", "p"), ("seeds", None)],
                 ["target", "row", "source", "anchor", "anchor value", "Macro-F1", "pred.+ rate", "Δ PAME−row (re-run)",
                  "95% CI", "p", "Δ (fixed)", "p (fixed)", "seeds"]), ""]

    # ---------------- E11
    L.append("## E11 Prior-free Step-3 comparators\n")
    if not have("E11_priorfree", "E11_A1check", "E11_loto_prior", "E11_naive_rates", "E11_source_rates"):
        L.append("Not computed yet (run `python src/pame_supplementary.py --only E11`).\n")
    else:
        E11, C, LP = rd("E11_priorfree"), rd("E11_A1check"), rd("E11_loto_prior")
        NR, SR = rd("E11_naive_rates"), rd("E11_source_rates")
        L += ["**Procedure.** A raw posterior p of a model trained with positive rate pi_train carries that prior in "
              "its log-odds. The prior-free rows remove it before Step 3: U = logit p − logit pi_train, q = sigma(U + "
              "logit pibar_t), plug-in rule; 'quota' rows predict the top round(pibar_t n) items by U. Naive ensemble: "
              "U = mean over the five sources of [logit p_s − logit pi_train(s)], with pi_train(s) the model's "
              "effective training prior (the source's training positive rate; 0.5 for the class-weighted runs, as "
              "recorded in their training logs: "
              + (", ".join(sorted({s for (s, _), r in store.src.items() if r.eff_prior == 0.5})) or "none")
              + "). This is ablation A1 of pame.py; the check table compares the two computations. LOTO joint "
              "(one XLM-R-base model trained on the five other languages): pi_train = positive rate of its training "
              "mixture, from the training counts of T4a; a run whose training log shows class weights would be given "
              "pi_train = 0.5 (see the training-log column). E3 rows (naive at 0.5, majority vote, naive + Step 3 without prior "
              "removal, LOTO at 0.5 and + Step 3 without prior removal, Gemma quota) and A6 (quota on PAME's U) are "
              "recomputed on the same resamples for reference. Δ = PAME − row as in E10.\n",
              "### Check: prior-free naive ensemble + Step 3 = A1\n",
              md("E11_A1check", C, [("target", None), ("seed", "d"), ("max_abs_U_diff", ".1e"),
                                    ("pred_identical", None), ("k_naive_pf", "d"), ("k_A1", "d"),
                                    ("mf1_naive_pf", ".4f"), ("mf1_A1", ".4f")],
                 ["target", "seed", "max |U − U_A1|", "identical predictions", "k* (prior-free naive)", "k* (A1)",
                  "Macro-F1 (prior-free naive)", "Macro-F1 (A1)"]), "",
              f"Identical predictions in {int(C.pred_identical.astype(str).eq('True').sum())} of {len(C)} "
              f"(target, seed) runs.\n",
              "### LOTO joint training prior\n",
              md("E11_loto_prior", LP, [("target", None), ("loto_sources", None), ("train_n", "d"),
                                        ("pi_train_mixture", ".4f"), ("seeds_available", None),
                                        ("training_logs", None)],
                 ["target", "LOTO sources", "training n", "pi_train (mixture)", "seeds with predictions",
                  "training logs"]), "",
              "### Rows (Δ = PAME − row)\n",
              md("E11_priorfree", E11, [("target", None), ("row", None), ("macro_f1", ".3f"), ("pred_rate", ".3f"),
                                        ("diff_rerun", "+.3f"), (("d_lo_rerun", "d_hi_rerun"), "+.3f"),
                                        ("p_rerun", "p"), ("diff_fixed", "+.3f"), ("p_fixed", "p"),
                                        ("step3_rerun", None), ("seeds", None)],
                 ["target", "row", "Macro-F1", "pred.+ rate", "Δ (re-run)", "95% CI", "p", "Δ (fixed)", "p (fixed)",
                  "Step 3 re-run", "seeds"]), "",
              "Row keys (labels as generated for KO; the quota size round(pibar_t n), the LOTO source set, its "
              "mixture rate and the available seeds are target-specific, see the LOTO table above) [verifier C]: "
              + "; ".join(f"{k} = {v}" for k, v in
                          E11[E11.target == "KO"][["row", "label"]].itertuples(index=False)) + ".\n",
              "### Naive ensemble: where the uncalibrated average cuts\n",
              "Predicted positive rate of the naive ensemble (mean of the five raw posteriors >= 0.5) and of the "
              "majority vote on each target's test set, against the true rate (analysis only), PAME's anchor pibar_t, "
              "the mean effective training prior of the five sources and the mean rate of the five single sources at "
              "0.5. Seed-averaged.\n",
              md("E11_naive_rates", NR[NR.target.isin(TARGETS)],
                 [("target", None), ("true_rate", ".3f"), ("pibar_t", ".3f"), ("mean_eff_prior", ".3f"),
                  ("mean_source_rate_05", ".3f"), ("naive05_rate", ".3f"), ("maj05_rate", ".3f"),
                  ("naive05_minus_true", "+.3f"), ("naive_pf_s3_rate", ".3f"), ("pame_rate", ".3f"),
                  ("pame_minus_true", "+.3f"), ("naive05_mf1", ".3f"), ("pame_mf1", ".3f")],
                 ["target", "true rate", "pibar_t", "mean eff. prior", "mean single-source rate", "naive rate",
                  "majority rate", "naive − true", "prior-free naive + S3 rate", "PAME rate", "PAME − true",
                  "naive Macro-F1", "PAME Macro-F1"]), "",
              md("E11_naive_rates", NR[~NR.target.isin(TARGETS)],
                 [("target", None), ("naive05_abs_err", ".3f"), ("pame_abs_err", ".3f"), ("naive05_rate_range", ".3f"),
                  ("pame_rate_range", ".3f"), ("true_rate_range", ".3f")],
                 ["targets", "naive mean abs. rate error", "PAME mean abs. rate error", "naive rate range",
                  "PAME rate range", "true rate range"]), "",
              naive_summary(NR),
              "Per source (rate of p >= 0.5 on the target's test set; seed-averaged):\n",
              md("E11_source_rates", SR, [("target", None), ("source", None), ("train_prior", ".3f"),
                                          ("eff_prior", ".3f"), ("pred_rate_05", ".3f"), ("true_rate", ".3f")],
                 ["target", "source", "training rate", "effective prior", "pred.+ rate at 0.5", "true rate"]), ""]

    # ---------------- E12
    L.append("## E12 Prevalence stress test (analysis only)\n")
    if not have("E12_prevalence", "E12_mf1_wide", "E12_rate_wide"):
        L.append("Not computed yet (run `python src/pame_supplementary.py --only E12`).\n")
    else:
        E12, W, WR = rd("E12_prevalence"), rd("E12_mf1_wide"), rd("E12_rate_wide")
        cols = [c for c in E12_LABEL if c in W.columns]
        L += [f"**Procedure.** For each target t and prevalence p in {E12_PREVS}, {E12_R} resamples of fixed size "
              "n_t (the test-set size): round(p n_t) items drawn with replacement from t's test positives and the rest "
              "from its test negatives, in random order (the test labels are used to build the resamples: ANALYSIS "
              "ONLY). The same resamples are used for every method. Each resample is the unlabelled pool: PAME's "
              "plug-in k* (anchor pibar_t, and anchor 0.5), the prior-free naive ensemble + Step 3 (= A1) and the quota "
              "rules are recomputed on it; source scores, calibration maps and anchors do not depend on the pool. TR "
              "zero-shot at 0.5 is fixed per item; ORACLE = best top-k cut of PAME's U chosen on the resample's "
              "labels. Seeded methods: per-resample mean over the three seeds. Mean over resamples, with 2.5/97.5 "
              "percentiles in T18_E12_prevalence.csv; agg4 = per-resample mean over KO, JA, FI, HU. Methods: "
              + "; ".join(f"{k} = {E12_LABEL[k]}" for k in cols) + ".\n",
              "### Mean Macro-F1\n",
              md("E12_mf1_wide", W, [("target", None), ("prevalence", ".2f")] + [(c, ".3f") for c in cols],
                 ["target", "p"] + cols), "",
              "### Mean predicted positive rate\n",
              md("E12_rate_wide", WR, [("target", None), ("prevalence", ".2f")] + [(c, ".3f") for c in cols],
                 ["target", "p"] + cols), "",
              "### agg4 with 2.5-97.5 percentiles over resamples\n",
              md("E12_prevalence", E12[E12.target == "agg4"],
                 [("prevalence", ".2f"), ("method", None), ("mf1_mean", ".3f"), (("mf1_p2_5", "mf1_p97_5"), ".3f"),
                  ("rate_mean", ".3f"), (("rate_p2_5", "rate_p97_5"), ".3f")],
                 ["p", "method", "Macro-F1", "2.5-97.5%", "pred.+ rate", "2.5-97.5%"]), ""]
        ag = E12[E12.target == "agg4"]
        p0, p1 = E12_PREVS[0], E12_PREVS[-1]

        def ix(p, m):
            w = ag.index[np.isclose(ag.prevalence, p) & (ag.method == m)]
            return w[0] if len(w) else None
        parts = []
        for m in ["PAME", "NAIVE_PF_S3", "ORACLE_cut"]:
            a_, b_ = ix(p0, m), ix(p1, m)
            if a_ is not None and b_ is not None:
                parts.append(f"{m} {num('E12_prevalence', E12, a_, 'rate_mean', '.3f')} -> "
                             f"{num('E12_prevalence', E12, b_, 'rate_mean', '.3f')} (Macro-F1 "
                             f"{num('E12_prevalence', E12, a_, 'mf1_mean', '.3f')} -> "
                             f"{num('E12_prevalence', E12, b_, 'mf1_mean', '.3f')})")
        if parts:
            L.append(f"Summary (agg4): mean predicted positive rate from p = {p0:.2f} to p = {p1:.2f}: "
                     + "; ".join(parts) + ".\n")

    # ---------------- E13
    L.append("## E13 Equivalence of PAME and few-shot fine-tuning (TOST)\n")
    if not have("E13_tost"):
        L.append("Not computed yet (run `python src/pame_supplementary.py --only E13`).\n")
    else:
        E13 = rd("E13_tost")
        L += [f"**Procedure.** Equivalence margin ±{EQ_MARGIN:.2f} Macro-F1, fixed in the script header before the "
              "analysis. Δ = PAME − few-shot (few-shot: XLM-R-base on TR + N labelled target items, mean over each "
              "seed's draws, paired with PAME seed k as in E8a). Paired item bootstrap with Step 3 re-run (the E1 "
              "resamples); agg4 = stratified bootstrap over KO, JA, FI, HU. Two one-sided tests: equivalence is "
              f"declared when the 90% bootstrap CI of Δ lies inside [−{EQ_MARGIN:.2f}, +{EQ_MARGIN:.2f}]; p_TOST = "
              "max of the two one-sided bootstrap p-values ((count + 1)/(B + 1) of Δ <= −margin and of Δ >= +margin). "
              "The seed×item columns repeat the decision with the seeds also resampled.\n",
              md("E13_tost", E13[E13["diff"].notna()] if "diff" in E13 else E13,
                 [("target", None), ("N", "d"), ("fewshot_runs", None), ("pame_mf1", ".3f"), ("fewshot_mf1", ".3f"),
                  ("diff", "+.3f"), (("ci90_lo", "ci90_hi"), "+.3f"), (("ci95_lo", "ci95_hi"), "+.3f"),
                  ("p_tost", "p"), ("decision", None), (("ci90_lo_seed_item", "ci90_hi_seed_item"), "+.3f"),
                  ("decision_seed_item", None)],
                 ["target", "N", "few-shot runs", "PAME", "few-shot", "Δ PAME−FS", "90% CI", "95% CI", "p TOST",
                  "decision (item)", "90% CI seed×item", "decision (seed×item)"]), ""]
        if "note" in E13:
            for _, r in E13[E13.note.notna()].iterrows():
                L.append(f"- {r.target}, N = {int(r.N)}: {r.note}")
            L.append("")
        parts = []
        for i in E13.index[(E13.target == "agg4") & E13["diff"].notna()] if "diff" in E13 else []:
            parts.append(f"N = {int(E13.at[i, 'N'])}: Δ {num('E13_tost', E13, i, 'diff', '+.3f')}, 90% CI "
                         f"[{num('E13_tost', E13, i, 'ci90_lo', '+.3f')}, {num('E13_tost', E13, i, 'ci90_hi', '+.3f')}]"
                         f", p_TOST = {num('E13_tost', E13, i, 'p_tost', 'p')}, {E13.at[i, 'decision']}")
        if parts:
            L.append("Summary (agg4, margin ±" + f"{EQ_MARGIN:.2f}): " + "; ".join(parts) + ".\n")

    # ---------------- E14
    L.append("## E14 PAME with the anchor estimated from N labelled target DEV items\n")
    if not have("E14_anchor_labels"):
        L.append("Not computed yet (run `python src/pame_supplementary.py --only E14`).\n")
    else:
        E14 = rd("E14_anchor_labels")
        L += [f"**Procedure.** N labelled items are drawn without replacement from the target's DEV set (the same "
              f"{N_LABEL_DRAWS} draws per N and seed as E8b; N < dev size). The anchor is their positive rate pi_hat "
              "(logit clipped at 1e-6); Steps 1-3 are otherwise unchanged: q = sigma(U + logit pi_hat), plug-in top-k* "
              "on the unlabelled test pool. Mean and 2.5/97.5 percentiles over the 3 seeds x 20 draws; Δ = this "
              "variant − label-free PAME of the same seed. Shown for reference: E8b (threshold tuned on the same N "
              "labels) and few-shot fine-tuning with the same N (labels from the pool split; descriptive, not paired). "
              "True test rate: analysis only.\n",
              md("E14_anchor_labels", E14[E14.n_values.notna()],
                 [("target", None), ("N", "d"), ("n_dev", "d"), ("anchor_mean", ".3f"),
                  (("anchor_p2_5", "anchor_p97_5"), ".3f"), ("true_test_rate", ".3f"), ("mf1_mean", ".3f"),
                  (("mf1_p2_5", "mf1_p97_5"), ".3f"), ("pred_rate_mean", ".3f"), ("pame_label_free", ".3f"),
                  ("diff_mean", "+.3f"), (("diff_p2_5", "diff_p97_5"), "+.3f"), ("e8b_threshold_mean", ".3f"),
                  ("fewshot_mf1", ".3f"), ("fewshot_n_runs", "d")],
                 ["target", "N", "dev size", "anchor pi_hat", "2.5-97.5%", "true test rate", "Macro-F1",
                  "2.5-97.5%", "pred.+ rate", "PAME (0 labels)", "Δ vs PAME", "2.5-97.5%", "E8b threshold (same N)",
                  "few-shot (same N)", "few-shot runs"]), "",
              md("E14_anchor_labels", E14[E14.target == "agg4"],
                 [("target", None), ("N", "d"), ("mf1_mean", ".3f"), ("pame_label_free", ".3f"), ("diff_mean", "+.3f"),
                  ("e8b_threshold_mean", ".3f"), ("fewshot_mf1", ".3f")],
                 ["targets", "N", "Macro-F1 (anchor from N labels)", "PAME (0 labels)", "Δ", "E8b threshold",
                  "few-shot"]), "",
              "agg4 needs all of KO, JA, FI, HU (dev sizes: " + ", ".join(f"{t} {len(store.dev_y[t])}" for t in AGGL)
              + "); agg4 rows exist for N = " + ", ".join(str(int(x)) for x in E14[E14.target == "agg4"].N) + ".\n"]


def verify():
    """Re-reads the CSVs from disk and checks that every number printed in EXTRA_REPORT.md equals the formatted CSV
    cell it was taken from (tables and prose)."""
    rep = (TAB / "EXTRA_REPORT.md").read_text(encoding="utf-8")
    cache, bad = {}, []
    for line, refs in REG:
        if line not in rep:
            bad.append(f"table line missing: {line[:80]}")
        for csv, i, c, f in refs:
            df = cache.setdefault(csv, rd(csv))
            s = fmtv(df.at[i, c], f)
            if s not in line:
                bad.append(f"{csv}[{i},{c}] = {s} not in line {line[:80]}")
    for s, (csv, i, c, f) in PROSE:
        df = cache.setdefault(csv, rd(csv))
        if fmtv(df.at[i, c], f) != s or s not in rep:
            bad.append(f"prose {csv}[{i},{c}] {s}")
    for b in bad[:20]:
        print("CHECK FAILED:", b)
    return not bad


if __name__ == "__main__":
    sys.exit(main())
