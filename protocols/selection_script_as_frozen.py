"""PAME v3: pre-registered, development-data-only selection of a prevalence-robust Step 3 (operating point).

Pre-registration: outputs/pame_v3/PREREG.md (written before this script was run). Steps 1-2 of PAME v2 are unchanged
(helpers imported from src/pame_v2.py, which is not modified). Only the operating-point step is selected.

Data read (allowlist enforced by `_guard_path`):
  outputs/predictions_dev/xlm-roberta-base__<L>__single_source__s<seed>[__devpred].csv   (rows with split == dev)
  data/splits/<L>.csv, data/processed/<L>.csv  (columns id/split and id/label; only split == train rows are kept, to
                                                obtain the training positive rates)
  outputs/logs/xlm-roberta-base__<L>__single_source__s<seed>.json  (class_weights -> effective training prior, C8)
Never read: study test labels/predictions, external data/predictions/tables/reports (denylist + allowlist).

Outputs: outputs/pame_v3/{SELECTION_REPORT.md, FROZEN_CONFIG.json, cells_long.csv, check_v2.csv, run.log}

Usage (from rerun/pipeline, CPU only):  python src/pame_v3_select.py [--R 50] [--n_pool 200]
Library use:  from pame_v3_select import load_dev_store, apply_config
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pame_v2 as P2  # noqa: E402  (unchanged PAME v2 helpers)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "data"
DEV_DIR = OUT / "predictions_dev"
LOG_DIR = OUT / "logs"
V3_DIR = OUT / "pame_v3"
SELF = Path(__file__).resolve()

LANGS = ["TR", "KO", "JA", "FI", "HU", "EN"]
SEEDS = [42, 123, 456]
BASE = "xlm-roberta-base"
PREVS = [0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80]
CLIP = (0.02, 0.98)
MIN_GAP = 0.05                       # ACC / PACC degenerate-denominator fallback
HDY_BINS = list(range(10, 111, 10))
HDY_GRID = np.round(np.linspace(0.0, 1.0, 1001), 3)
MS_THETAS = np.round(np.arange(-40, 41) / 10.0, 1)
MS_MIN_GAP = 0.25
SHRINK_W = 0.5
TIE_TOL = 0.005
RNG_BASE = 20261209

# --- GUARD BEGIN (the only place where forbidden path fragments are spelled out)
_DENY = ("predictions_external", "predictions_dev_external", "/data/external", "/T19_", "EXTERNAL_REPORT",
         "/outputs/predictions/", "predictions_v1_singlesource", "__ext", "/outputs/tables/", "/outputs/metrics/",
         "/outputs/pame_v2/", "/outputs/pame/")
_ALLOW_READ = [
    re.compile(r"/outputs/predictions_dev/xlm-roberta-base__(TR|KO|JA|FI|HU|EN)__single_source__s(42|123|456)"
               r"(__devpred)?\.csv$"),
    re.compile(r"/data/splits/(TR|KO|JA|FI|HU|EN)\.csv$"),
    re.compile(r"/data/processed/(TR|KO|JA|FI|HU|EN)\.csv$"),
    re.compile(r"/outputs/logs/xlm-roberta-base__(TR|KO|JA|FI|HU|EN)__single_source__s(42|123|456)\.json$"),
    re.compile(r"/src/pame_v3_select\.py$"),
]
_ALLOW_WRITE = re.compile(r"/outputs/pame_v3/[^/]+$")
OPENED = []                           # audit trail of every file this module opened


def _norm(p):
    return str(Path(p).resolve()).replace("\\", "/")


def _guard_path(p, mode="r"):
    s = _norm(p)
    for frag in _DENY:
        assert frag not in s, f"FORBIDDEN path blocked by guard: {s} (fragment {frag!r})"
    if mode == "r":
        assert any(rx.search(s) for rx in _ALLOW_READ), f"path not on the read allowlist: {s}"
    else:
        assert _ALLOW_WRITE.search(s), f"path not on the write allowlist: {s}"
    OPENED.append((mode, s))
    return p
# --- GUARD END


def self_grep_check():
    """No forbidden fragment may occur in this file outside the guard block."""
    src = Path(_guard_path(SELF)).read_text(encoding="utf-8").splitlines()
    inside, bad = False, []
    frags = [f.lstrip("/") for f in _DENY]
    for i, line in enumerate(src, 1):
        if line.startswith("# --- GUARD BEGIN"):
            inside = True
        elif line.startswith("# --- GUARD END"):
            inside = False
        elif not inside and any(f in line for f in frags):
            bad.append((i, line.strip()))
    assert not bad, f"forbidden fragments outside the guard: {bad}"
    return len(src)


def sha256_self():
    return hashlib.sha256(Path(_guard_path(SELF)).read_bytes()).hexdigest()


# ================================================================================================ data
class DevStore:
    """DEV-only store: dev ids/labels of the six study languages, training positive rates, and the DEV probabilities of
    every single-source model (s, seed) on every study language's DEV set."""

    def __init__(self, dev_ids, dev_y, train_prior, prob, eff_prior, run_ids):
        self.dev_ids, self.dev_y, self.train_prior = dev_ids, dev_y, train_prior
        self.prob, self.eff_prior, self.run_ids = prob, eff_prior, run_ids
        self._cal = {}

    def langs(self):
        return list(self.dev_y)


def _train_prior(lang):
    sp = pd.read_csv(_guard_path(DATA / "splits" / f"{lang}.csv"), dtype={"id": str})
    train_ids = set(sp.loc[sp["split"] == "train", "id"])
    kept = []
    for ch in pd.read_csv(_guard_path(DATA / "processed" / f"{lang}.csv"), usecols=["id", "label"], dtype={"id": str},
                          chunksize=5000):
        kept.append(ch[ch["id"].isin(train_ids)])          # non-train rows are discarded at read time
    tr = pd.concat(kept, ignore_index=True)
    assert len(tr) == len(train_ids), lang
    return float(tr["label"].astype(int).mean())


def _eff_prior(lang, seed, train_prior):
    lp = LOG_DIR / f"{BASE}__{lang}__single_source__s{seed}.json"
    j = json.loads(Path(_guard_path(lp)).read_text(encoding="utf-8"))
    assert "class_weights" in j, lp
    return 0.5 if j["class_weights"] is not None else train_prior


def load_dev_store():
    train_prior = {l: _train_prior(l) for l in LANGS}
    dev_ids, dev_y, prob, eff, rids = {}, {}, {}, {}, {}
    for s in LANGS:
        for seed in SEEDS:
            name = f"{BASE}__{s}__single_source__s{seed}" + ("__devpred" if s == "TR" else "")
            f = DEV_DIR / f"{name}.csv"
            d = pd.read_csv(_guard_path(f), dtype={"id": str})
            assert set(d["split"].unique()) == {"dev"}, f"{f.name}: non-dev rows"
            assert set(d["run_id"].unique()) == {name}, f.name
            assert (d["model"] == BASE).all() and (d["condition"] == "single_source").all()
            assert (d["train_sources"] == s).all()
            prob[(s, seed)] = {}
            for l, g in d.groupby("target_lang"):
                g = g.drop_duplicates("id")
                if l not in dev_ids:
                    g = g.sort_values("id", key=lambda x: x.str.extract(r"(\d+)$")[0].astype(int))
                    dev_ids[l] = g["id"].to_numpy()
                    dev_y[l] = g["gold"].astype(int).to_numpy()
                h = g.set_index("id").reindex(dev_ids[l])
                assert not h["prob_pos"].isna().any(), (f.name, l)
                assert np.array_equal(h["gold"].astype(int).to_numpy(), dev_y[l]), (f.name, l, "gold mismatch")
                prob[(s, seed)][l] = h["prob_pos"].to_numpy(float)
            assert set(prob[(s, seed)]) == set(LANGS), (f.name, sorted(prob[(s, seed)]))
            eff[(s, seed)] = _eff_prior(s, seed, train_prior[s])
            rids[(s, seed)] = name
    dev_y = {l: dev_y[l] for l in LANGS}
    return DevStore({l: dev_ids[l] for l in LANGS}, dev_y, train_prior, prob, eff, rids)


# ================================================================================================ Steps 1-2
def _order(langs):
    return [l for l in LANGS if l in set(langs)] + sorted(l for l in langs if l not in LANGS)


def calib(ds, s, seed, C):
    """Step 1 (BCTS, balanced weights) of source s on the DEV sets of C (pame_v2.fit_bcts, languages in LANGS order)."""
    C = tuple(_order(C))
    key = (s, seed, C)
    if key not in ds._cal:
        assert s not in C and len(C) >= 1
        ds._cal[key] = P2.fit_bcts([P2.logit(ds.prob[(s, seed)][m]) for m in C], [ds.dev_y[m] for m in C])
    return ds._cal[key]


def pooled_U(ds, A, seed, z_by_source):
    """Step 2: U = uniform mean over s in A of a_s z_s + b_s, calibration sets A \\ {s}. z_by_source: {s: logit p_s}."""
    A = _order(A)
    u = np.vstack([calib(ds, s, seed, [c for c in A if c != s])[0] * z_by_source[s]
                   + calib(ds, s, seed, [c for c in A if c != s])[1] for s in A])
    w = np.full(len(A), 1.0 / len(A))
    return w @ u


def pooled_U_A1(ds, A, seed, z_by_source):
    """A1 (prior-free, no calibration): U = mean_s [z_s - logit pi_eff(s)]."""
    A = _order(A)
    u = np.vstack([z_by_source[s] - float(P2.logit(ds.eff_prior[(s, seed)])) for s in A])
    return np.full(len(A), 1.0 / len(A)) @ u


def _hist(v, b):
    idx = np.minimum((np.clip(v, 0, 1) * b).astype(int), b - 1)
    return np.bincount(idx, minlength=b) / max(len(v), 1)


def references(ds, A, seed):
    """Transfer reference statistics, language-balanced over m in A: U^(-m) = pool of A \\ {m} (calibration sets
    A \\ {m, s}) on m's DEV inputs, split by m's DEV labels."""
    A = _order(A)
    tpr, fpr, m1, m0, F1, F0, T1, T0 = [], [], [], [], [], [], [], []
    for m in A:
        Am = [c for c in A if c != m]
        Um = pooled_U(ds, Am, seed, {s: P2.logit(ds.prob[(s, seed)][m]) for s in Am})
        y = ds.dev_y[m].astype(bool)
        pos, neg = Um[y], Um[~y]
        tpr.append(np.mean(pos >= 0)); fpr.append(np.mean(neg >= 0))
        m1.append(expit(pos).mean()); m0.append(expit(neg).mean())
        F1.append({b: _hist(expit(pos), b) for b in HDY_BINS}); F0.append({b: _hist(expit(neg), b) for b in HDY_BINS})
        T1.append((pos[:, None] >= MS_THETAS[None, :]).mean(0)); T0.append((neg[:, None] >= MS_THETAS[None, :]).mean(0))
    return dict(langs=A, tpr=float(np.mean(tpr)), fpr=float(np.mean(fpr)), m1=float(np.mean(m1)),
                m0=float(np.mean(m0)),
                F1={b: np.mean([f[b] for f in F1], 0) for b in HDY_BINS},
                F0={b: np.mean([f[b] for f in F0], 0) for b in HDY_BINS},
                T1=np.mean(T1, 0), T0=np.mean(T0, 0))


# ================================================================================================ estimators
def _clip(x):
    return float(min(max(x, CLIP[0]), CLIP[1]))


def est_acc(U, ref):
    rate = float(np.mean(U >= 0)); d = ref["tpr"] - ref["fpr"]
    return _clip((rate - ref["fpr"]) / d) if d >= MIN_GAP else _clip(rate)


def est_pacc(U, ref):
    mu = float(expit(U).mean()); d = ref["m1"] - ref["m0"]
    return _clip((mu - ref["m0"]) / d) if d >= MIN_GAP else _clip(mu)


def est_hdy(U, ref):
    s = expit(U); out = []
    for b in HDY_BINS:
        h = np.sqrt(_hist(s, b))
        M = HDY_GRID[:, None] * ref["F1"][b][None, :] + (1 - HDY_GRID[:, None]) * ref["F0"][b][None, :]
        hd = np.sqrt(np.maximum(((h[None, :] - np.sqrt(M)) ** 2).sum(1), 0))
        out.append(HDY_GRID[int(np.argmin(hd))])
    return _clip(float(np.median(out)))


def est_ms(U, ref, pibar):
    rate = (U[:, None] >= MS_THETAS[None, :]).mean(0)
    d = ref["T1"] - ref["T0"]
    keep = d >= MS_MIN_GAP
    if not keep.any():
        keep = d > 0
    if not keep.any():
        return _clip(pibar)
    return _clip(float(np.median((rate[keep] - ref["T0"][keep]) / d[keep])))


def est_em(U):
    return float(P2.em_prior_U(U)[0])


ESTIMATORS = ["ACC", "PACC", "MS", "HDy"]
CANDIDATES = (["C0", "C1_0.2", "C1_0.3", "C1_0.5", "C8", "C2", "C3", "C5", "C4"]
              + [f"C6_{e}" for e in ESTIMATORS] + ["C7_PIBAR"] + [f"C7_{e}" for e in ESTIMATORS] + ["C9_EM"])
SIMPLICITY = ["C0", "C1_0.2", "C1_0.3", "C1_0.5", "C8", "C2", "C3", "C5", "C4", "C6_ACC", "C6_PACC", "C6_MS",
              "C6_HDy", "C7_PIBAR", "C7_ACC", "C7_PACC", "C7_MS", "C7_HDy", "C9_EM"]
assert sorted(SIMPLICITY) == sorted(CANDIDATES)
FAMILY_EST = {"C2": "ACC", "C3": "PACC", "C5": "MS", "C4": "HDy"}

CANDIDATE_SPEC = {
    "C0": dict(scores="pame_v2", anchor="pibar", decision="plugin"),
    "C1_0.2": dict(scores="pame_v2", anchor="fixed", anchor_value=0.2, decision="plugin"),
    "C1_0.3": dict(scores="pame_v2", anchor="fixed", anchor_value=0.3, decision="plugin"),
    "C1_0.5": dict(scores="pame_v2", anchor="fixed", anchor_value=0.5, decision="plugin"),
    "C8": dict(scores="A1_prior_free", anchor="pibar", decision="plugin"),
    "C2": dict(scores="pame_v2", anchor="estimate", estimator="ACC", decision="plugin"),
    "C3": dict(scores="pame_v2", anchor="estimate", estimator="PACC", decision="plugin"),
    "C5": dict(scores="pame_v2", anchor="estimate", estimator="MS", decision="plugin"),
    "C4": dict(scores="pame_v2", anchor="estimate", estimator="HDy", decision="plugin"),
    **{f"C6_{e}": dict(scores="pame_v2", anchor="shrink", estimator=e, shrink_weight=SHRINK_W, decision="plugin")
       for e in ESTIMATORS},
    "C7_PIBAR": dict(scores="pame_v2", anchor="pibar", decision="quota"),
    **{f"C7_{e}": dict(scores="pame_v2", anchor="estimate", estimator=e, decision="quota") for e in ESTIMATORS},
    "C9_EM": dict(scores="pame_v2", anchor="estimate", estimator="EM", decision="plugin"),
}


def estimate(e, U, ref, pibar):
    if e == "ACC":
        return est_acc(U, ref)
    if e == "PACC":
        return est_pacc(U, ref)
    if e == "HDy":
        return est_hdy(U, ref)
    if e == "MS":
        return est_ms(U, ref, pibar)
    if e == "EM":
        return est_em(U)
    raise KeyError(e)


def step3(spec, U, U_A1, ref, pibar, est_cache=None):
    """Apply one Step-3 candidate to a pool. Returns (pred, anchor, k)."""
    est_cache = {} if est_cache is None else est_cache
    Us = U_A1 if spec["scores"] == "A1_prior_free" else U
    a = spec["anchor"]
    if a == "pibar":
        anc = pibar
    elif a == "fixed":
        anc = spec["anchor_value"]
    else:
        e = spec["estimator"]
        if e not in est_cache:
            est_cache[e] = estimate(e, U, ref, pibar)
        anc = est_cache[e]
        if a == "shrink":
            w = spec["shrink_weight"]
            anc = float(expit((1 - w) * P2.logit(pibar) + w * P2.logit(anc)))
    if spec["decision"] == "plugin":
        pred, k = P2.plugin_decision(expit(Us + float(P2.logit(anc))))
    else:
        pred, k = P2.quantile_decision(Us, anc)
    return pred, float(anc), k


# ================================================================================================ public API
def apply_config(config, source_test_scores, dev_store, seed, target=None):
    """Apply a frozen Step-3 configuration (FROZEN_CONFIG.json dict, or a candidate id) to a new target pool.

    source_test_scores: {source language: positive-class probabilities of that source's seed-`seed` model on the
    unlabelled target pool (same item order for all sources)}. The source set A = keys; Step 1 calibrates each source
    on the DEV sets of A \\ {s}; references use A as in the selection protocol. dev_store: DevStore (load_dev_store()).
    Target labels are not an input. Returns dict(pred, U, q, anchor, k, pibar, sources)."""
    cid = config if isinstance(config, str) else config["candidate_id"]
    spec = CANDIDATE_SPEC[cid]
    A = _order(source_test_scores)
    if target is not None:
        assert target not in A, "target language among the sources"
    for s in A:
        assert (s, seed) in dev_store.prob, f"no DEV predictions for source {s}, seed {seed}"
    z = {s: P2.logit(np.asarray(source_test_scores[s], float)) for s in A}
    U = pooled_U(dev_store, A, seed, z)
    U_A1 = pooled_U_A1(dev_store, A, seed, z) if spec["scores"] == "A1_prior_free" else None
    pibar = float(np.mean([dev_store.train_prior[l] for l in A]))
    ref = references(dev_store, A, seed) if spec["anchor"] in ("estimate", "shrink") else None
    pred, anc, k = step3(spec, U, U_A1, ref, pibar)
    Us = U_A1 if U_A1 is not None else U
    return dict(candidate_id=cid, pred=pred, U=Us, q=expit(Us + float(P2.logit(anc))), anchor=anc, k=k, pibar=pibar,
                sources=A, seed=seed)


# ================================================================================================ protocol
def pool_indices(ds, l, n, R):
    y = ds.dev_y[l]; pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
    out = {}
    for pi_, p in enumerate(PREVS):
        rng = np.random.default_rng(RNG_BASE + 1000 * LANGS.index(l) + 100 * pi_)
        k = int(np.floor(p * n + 0.5)); lst = []
        for _ in range(R):
            idx = np.concatenate([rng.choice(pos, k, replace=True), rng.choice(neg, n - k, replace=True)])
            lst.append(idx[rng.permutation(n)])
        out[p] = (lst, k / n)
    return out


def evaluate_pseudo_target(ds, A, l, seed, pools):
    """All candidates on all resampled pools of pseudo-target l with sources A (l not in A)."""
    assert l not in A
    z = {s: P2.logit(ds.prob[(s, seed)][l]) for s in A}
    U_full = pooled_U(ds, A, seed, z); U1_full = pooled_U_A1(ds, A, seed, z)
    pibar = float(np.mean([ds.train_prior[m] for m in A]))
    ref = references(ds, A, seed)
    y_full = ds.dev_y[l]
    rows = []
    for p, (lst, ptrue) in pools.items():
        acc = {c: [] for c in CANDIDATES}
        for idx in lst:
            U, U1, y = U_full[idx], U1_full[idx], y_full[idx]
            cache = {}
            for c in CANDIDATES:
                pred, anc, k = step3(CANDIDATE_SPEC[c], U, U1, ref, pibar, cache)
                acc[c].append((P2.mf1(y, pred), abs(anc - ptrue), abs(pred.mean() - ptrue), anc))
        for c in CANDIDATES:
            a = np.array(acc[c])
            rows.append(dict(l=l, seed=seed, p=p, cand=c, mf1=a[:, 0].mean(), mf1_sd=a[:, 0].std(),
                             prev_abs_err=a[:, 1].mean(), rate_abs_err=a[:, 2].mean(), anchor_mean=a[:, 3].mean(),
                             pibar=pibar))
    return rows, ref


def check_against_v2(ds):
    """C0 and C8 with Steps 1-2 on the full DEV set of each pseudo-target vs pame_v2.run_variant (main / A1), using a
    pame_v2.Store whose 'test' slots hold DEV data only."""
    src = {(s, sd): P2.SourceRun(s, sd, ds.prob[(s, sd)], ds.prob[(s, sd)], None, ds.eff_prior[(s, sd)])
           for s in LANGS for sd in SEEDS}
    st = P2.Store(ds.dev_ids, ds.dev_y, ds.dev_ids, ds.dev_y, ds.train_prior, src)
    rows = []
    for l in LANGS:
        A = [m for m in LANGS if m != l]
        for sd in SEEDS:
            z = {s: P2.logit(ds.prob[(s, sd)][l]) for s in A}
            pibar = float(np.mean([ds.train_prior[m] for m in A]))
            U = pooled_U(ds, A, sd, z); U1 = pooled_U_A1(ds, A, sd, z)
            for cid, key, Uc in (("C0", "main", U), ("C8", "A1", U1)):
                rv = P2.run_variant(st, l, sd, key)
                pred, _, _ = step3(CANDIDATE_SPEC[cid], U, U1, None, pibar)
                d = float(np.max(np.abs(rv["U"] - Uc)))
                same = bool(np.array_equal(rv["pred"], pred))
                rows.append(dict(l=l, seed=sd, cand=cid, variant=key, max_abs_dU=d, identical_pred=same,
                                 pibar_v2=rv["pi_bar"], pibar_v3=pibar))
                assert d < 1e-9 and same and abs(rv["pi_bar"] - pibar) < 1e-12, rows[-1]
    return pd.DataFrame(rows)


def select(df):
    """Pre-registered criterion: uniform mean over p x pseudo-targets x seeds; tie rule within TIE_TOL by SIMPLICITY."""
    crit = df.groupby("cand")["mf1"].mean()
    best = crit.max()
    tied = [c for c in SIMPLICITY if crit[c] >= best - TIE_TOL]
    return tied[0], crit.sort_values(ascending=False), tied


# ================================================================================================ report
def _f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def md_table(df, index_name, fmt=3):
    cols = list(df.columns)
    out = ["| " + index_name + " | " + " | ".join(str(c) for c in cols) + " |",
           "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        out.append(f"| {i} | " + " | ".join(_f(float(v), fmt) if isinstance(v, (int, float, np.floating)) else str(v)
                                            for v in r.values) + " |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=50)
    ap.add_argument("--n_pool", type=int, default=200)
    args = ap.parse_args(argv)
    t0 = time.time()
    V3_DIR.mkdir(parents=True, exist_ok=True)
    nlines = self_grep_check()
    ds = load_dev_store()
    chk = check_against_v2(ds)
    chk.to_csv(_guard_path(V3_DIR / "check_v2.csv", "w"), index=False)
    print(f"[check] C0/C8 reproduce pame_v2 main/A1 on 18 (pseudo-target, seed) dev pools: max |dU| = "
          f"{chk.max_abs_dU.max():.1e}", flush=True)

    pools = {l: pool_indices(ds, l, args.n_pool, args.R) for l in LANGS}
    rows, refs = [], []
    # global scheme
    for l in LANGS:
        A = [m for m in LANGS if m != l]
        for sd in SEEDS:
            r, ref = evaluate_pseudo_target(ds, A, l, sd, pools[l])
            rows += [dict(scheme="global", t="—", **x) for x in r]
            refs.append(dict(scheme="global", t="—", l=l, seed=sd, tpr=ref["tpr"], fpr=ref["fpr"], m1=ref["m1"],
                             m0=ref["m0"]))
        print(f"[global] {l} done ({time.time() - t0:.0f} s)", flush=True)
    # per-target nested scheme
    for t in LANGS:
        for l in LANGS:
            if l == t:
                continue
            A = [m for m in LANGS if m not in (t, l)]
            for sd in SEEDS:
                r, ref = evaluate_pseudo_target(ds, A, l, sd, pools[l])
                rows += [dict(scheme="per_target", t=t, **x) for x in r]
                refs.append(dict(scheme="per_target", t=t, l=l, seed=sd, tpr=ref["tpr"], fpr=ref["fpr"],
                                 m1=ref["m1"], m0=ref["m0"]))
        print(f"[per-target] {t} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(_guard_path(V3_DIR / "cells_long.csv", "w"), index=False)
    refdf = pd.DataFrame(refs)
    refdf.to_csv(_guard_path(V3_DIR / "references.csv", "w"), index=False)

    G = df[df.scheme == "global"]
    sel, crit, tied = select(G)
    per_t = {}
    for t in LANGS:
        D = df[(df.scheme == "per_target") & (df.t == t)]
        s_t, c_t, tied_t = select(D)
        per_t[t] = dict(selected=s_t, criterion=float(c_t[s_t]), best=c_t.index[0], best_value=float(c_t.iloc[0]),
                        tied=tied_t, C0=float(c_t["C0"]), rank_C0=int(list(c_t.index).index("C0") + 1),
                        top5=list(c_t.index[:5]))
    secs = time.time() - t0

    ts = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    sha = sha256_self()
    spec = CANDIDATE_SPEC[sel]
    frozen = dict(
        candidate_id=sel, spec=spec,
        description="PAME Steps 1-2 unchanged (BCTS transfer calibration on DEV of A \\ {s}; uniform log-linear pool "
                    "over sources A); Step 3 = the candidate below",
        parameters=dict(clip=list(CLIP), acc_pacc_min_gap=MIN_GAP, hdy_bins=HDY_BINS, hdy_grid_step=0.001,
                        ms_thetas=[float(MS_THETAS[0]), float(MS_THETAS[-1]), 0.1], ms_min_gap=MS_MIN_GAP,
                        shrink_weight=SHRINK_W, threshold_rule_acc="U >= 0",
                        reference="language-balanced transfer references: for m in A, pool of A \\ {m} calibrated "
                                  "on A \\ {m, s}, evaluated on m's DEV set",
                        plugin_rule="pame_v2.plugin_decision", quota_rule="pame_v2.quantile_decision"),
        criterion=dict(name="mean Macro-F1 over 7 prevalences x 6 pseudo-targets x 3 seeds (global, nested, DEV only)",
                       value=float(crit[sel]), best_candidate=crit.index[0], best_value=float(crit.iloc[0]),
                       tie_tolerance=TIE_TOL, tied_candidates=tied, simplicity_order=SIMPLICITY),
        protocol=dict(prevalences=PREVS, n_pool=args.n_pool, R=args.R, seeds=SEEDS, pseudo_targets=LANGS,
                      rng_base=RNG_BASE),
        per_target_nested={t: dict(selected=v["selected"], criterion=v["criterion"]) for t, v in per_t.items()},
        timestamp=ts, script="src/pame_v3_select.py", script_sha256=sha, prereg="outputs/pame_v3/PREREG.md",
    )
    Path(_guard_path(V3_DIR / "FROZEN_CONFIG.json", "w")).write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    write_report(df, G, sel, crit, tied, per_t, chk, refdf, frozen, secs, nlines)
    audit = sorted(set(OPENED))
    Path(_guard_path(V3_DIR / "opened_files.txt", "w")).write_text(
        "\n".join(f"{m}\t{p}" for m, p in audit), encoding="utf-8")
    print(f"[done] selected {sel} (criterion {crit[sel]:.4f}); {secs:.0f} s", flush=True)
    return frozen


def write_report(df, G, sel, crit, tied, per_t, chk, refdf, frozen, secs, nlines):
    L = []
    w = L.append
    w("# PAME v3: development-only selection of the Step-3 operating point (auto-generated by src/pame_v3_select.py)")
    w("")
    w(f"Pre-registration: `outputs/pame_v3/PREREG.md`. Run {frozen['timestamp']}, {secs:.0f} s, CPU only. "
      f"Script SHA-256 `{frozen['script_sha256']}`.")
    w("")
    w("**Protocol.** For every pseudo-target l in L = {TR, KO, JA, FI, HU, EN}: sources A = L \\ {l} with PAME Steps 1-2 "
      "unchanged (BCTS on the DEV sets of L \\ {l, s}; uniform log-linear pool U). Pools: l's DEV items resampled with "
      f"replacement to n = {frozen['protocol']['n_pool']} at p in {PREVS} (round(p n) positives), R = "
      f"{frozen['protocol']['R']} resamples per p, identical across candidates and seeds; seeds 42/123/456 (that seed's "
      "models). Estimators use only the unlabelled pool and transfer references from the DEV sets of A (for m in A: pool "
      "of A \\ {m}, calibrated on A \\ {m, s}, on m's DEV inputs; language-balanced). Macro-F1 is transductive "
      "(on the resampled pool). Criterion: uniform mean over 7 p x 6 pseudo-targets x 3 seeds; ties within "
      f"{TIE_TOL} -> simplest (C0 < C1 < C8 < C2 < C3 < C5 < C4 < C6 < C7 < C9). No study TEST data and no external "
      "data are read (path guard + allowlist; `opened_files.txt` lists every opened file).")
    w("")
    w("## Selected configuration (global)")
    w("")
    w(f"**{sel}** ({json.dumps(CANDIDATE_SPEC[sel])}), criterion = {crit[sel]:.4f}. Best raw value: {crit.index[0]} "
      f"= {crit.iloc[0]:.4f}. Candidates within {TIE_TOL} of the best: {', '.join(tied)}. "
      f"PAME v2 (C0): {crit['C0']:.4f}.")
    w("")
    w("## Ranking (global criterion)")
    w("")
    rk = pd.DataFrame({"criterion (mean Macro-F1)": crit,
                       "Δ vs C0": crit - crit["C0"],
                       "prev. MAE": G.groupby("cand")["prev_abs_err"].mean().reindex(crit.index),
                       "pred.+ rate MAE": G.groupby("cand")["rate_abs_err"].mean().reindex(crit.index),
                       "worst p (mean over l, seeds)": G.groupby(["cand", "p"])["mf1"].mean().groupby("cand").min()
                       .reindex(crit.index),
                       "worst (l, p) cell": G.groupby(["cand", "l", "p"])["mf1"].mean().groupby("cand").min()
                       .reindex(crit.index)})
    rk.insert(0, "rank", range(1, len(rk) + 1))
    w(md_table(rk, "candidate", 4))
    w("")
    w("## Mean Macro-F1 by candidate x prevalence (global; mean over 6 pseudo-targets x 3 seeds)")
    w("")
    t1 = G.groupby(["cand", "p"])["mf1"].mean().unstack().reindex(crit.index)
    t1["mean"] = t1.mean(1)
    w(md_table(t1, "candidate"))
    w("")
    w("## Prevalence estimation: mean |anchor − true p| by candidate x prevalence (global)")
    w("")
    w("For C0/C1/C7_PIBAR/C8 the anchor is fixed (pibar or the constant); for the estimator candidates it is pi_hat "
      "(C6: the shrunk anchor).")
    w("")
    t2 = G.groupby(["cand", "p"])["prev_abs_err"].mean().unstack().reindex(crit.index)
    t2["mean"] = t2.mean(1)
    w(md_table(t2, "candidate"))
    w("")
    w("### Mean anchor value by prevalence (global)")
    w("")
    t2b = G.groupby(["cand", "p"])["anchor_mean"].mean().unstack().reindex(crit.index)
    w(md_table(t2b, "candidate"))
    w("")
    w("## Predicted positive rate: mean |rate − true p| (global)")
    w("")
    t3 = G.groupby(["cand", "p"])["rate_abs_err"].mean().unstack().reindex(crit.index)
    t3["mean"] = t3.mean(1)
    w(md_table(t3, "candidate"))
    w("")
    w("## Worst case per prevalence: minimum over pseudo-targets of the seed-averaged mean Macro-F1 (global)")
    w("")
    t4 = G.groupby(["cand", "p", "l"])["mf1"].mean().groupby(["cand", "p"]).min().unstack().reindex(crit.index)
    t4["min"] = t4.min(1)
    w(md_table(t4, "candidate"))
    w("")
    w("## Mean Macro-F1 by candidate x pseudo-target (global; mean over 7 p x 3 seeds)")
    w("")
    t5 = G.groupby(["cand", "l"])["mf1"].mean().unstack()[LANGS].reindex(crit.index)
    w(md_table(t5, "candidate"))
    w("")
    w("## Criterion by seed (global)")
    w("")
    t6 = G.groupby(["cand", "seed"])["mf1"].mean().unstack().reindex(crit.index)
    w(md_table(t6, "candidate", 4))
    w("")
    w("## Per-target nested selection (for study-target reporting)")
    w("")
    w("For study target t: pseudo-targets L \\ {t}, sources L \\ {t, l}, references from L \\ {t, l}; same pools; "
      "criterion over 7 p x 5 pseudo-targets x 3 seeds; same tie rule. t's DEV data are not used for t's selection.")
    w("")
    w("| target t | selected | criterion | best raw | best value | C0 value | rank of C0 | tied (within 0.005) | top 5 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for t, v in per_t.items():
        w(f"| {t} | {v['selected']} | {v['criterion']:.4f} | {v['best']} | {v['best_value']:.4f} | {v['C0']:.4f} | "
          f"{v['rank_C0']} | {', '.join(v['tied'])} | {' > '.join(v['top5'])} |")
    w("")
    w("### Per-target criterion of every candidate")
    w("")
    P = df[df.scheme == "per_target"].groupby(["cand", "t"])["mf1"].mean().unstack()[LANGS].reindex(crit.index)
    w(md_table(P, "candidate", 4))
    w("")
    w("## Transfer reference statistics (language-balanced; mean over seeds)")
    w("")
    rr = refdf[refdf.scheme == "global"].groupby("l")[["tpr", "fpr", "m1", "m0"]].mean().reindex(LANGS)
    rr.index = [f"pseudo-target {i}" for i in rr.index]
    w(md_table(rr, "references for"))
    w("")
    w("## Checks")
    w("")
    w(f"* Steps 1-2 + C0/C8 on the full DEV set of each pseudo-target reproduce `pame_v2.run_variant` main/A1: "
      f"{int(chk.identical_pred.sum())}/{len(chk)} identical prediction vectors, max |ΔU| = {chk.max_abs_dU.max():.1e} "
      "(`check_v2.csv`).")
    w(f"* Path guard: every open goes through `_guard_path` (denylist + allowlist); self-grep of the {nlines}-line "
      "script found no forbidden path fragment outside the guard block. Opened files: `opened_files.txt`.")
    w("* Long-format cell means (scheme, t, l, seed, p, candidate): `cells_long.csv`.")
    w("")
    Path(_guard_path(V3_DIR / "SELECTION_REPORT.md", "w")).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
