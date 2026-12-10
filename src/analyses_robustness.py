"""Robustness analyses R4-A1 ... R4-A7 (the analysis plan). CPU only, saved predictions only.

Nothing in src/pame.py, src/pame_supplementary.py or src/pame_external.py is modified; their functions are imported
(PAME Steps 1-3, calibration, decision rules, data loading, external-model verification). No method setting is
changed: every row below is either an existing row recomputed on the same inputs (asserted where a stored value
exists) or a new comparator / new aggregation requested by the brief.

  A1  model identity: probability-level comparison of the DEV predictions of the re-trained replicas
      (outputs/predictions_dev_external2/, outputs/predictions_dev_external/) with the study DEV predictions
      (outputs/predictions_dev/).
  A2  five-language (AR, DA, GR, DE, PL) and nine-target (+ KO, JA, FI, HU) means with a stratified item bootstrap
      (independent resamples per target, Step 3 re-run, replicate-wise mean), paired differences.
  A3  regret = (best label-free method of a fixed family on the target) - method, on the nine targets.
  A4  label-budget comparators at N = 50 (same draws as PAME-L) on the five external languages, secondary family, Holm.
  A5  unconditional view of PAME-L: single-draw win shares; joint bootstrap over label draws and items.
  A6  PAME-L (N = 50 labels drawn from the stressed pool) in the prevalence stress test (E12 protocol).
  A7  calibration-weight sensitivity of Step 1 (size-proportional and sqrt(n) language weights).

Outputs  outputs/tables/T21_*.csv, outputs/tables/ROBUSTNESS_REPORT.md (no existing table is touched).
Usage    (from the repository root)  python src/analyses_robustness.py [--B 10000]
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import copy  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pame as P2  # noqa: E402  (imported, not modified)
import pame_supplementary as PX  # noqa: E402  (imported, not modified)
import pame_external as PE  # noqa: E402  (imported, not modified)
from pame import (AGGL, BASE, LANGS, SEEDS, auroc, best_label_free_single, fit_bcts, fit_cal, holm,  # noqa: E402
                     logit, mf1, oracle_threshold, plugin_decision, pval, quantile_decision)
from common import OUT  # noqa: E402

TAB = OUT / "tables"
RNG_SEED = 20261209
N_L = 50                              # label budget of PAME-L (the pre-specified primary setting)
N_DRAWS = 20                          # label draws per (target, seed), as E14 / EXT2_PREREG
EXT1, EXT2 = ["AR", "DA", "GR"], ["DE", "PL"]
EXT = EXT1 + EXT2
STUDY = ["KO", "JA", "FI", "HU", "EN", "TR"]
NINE = AGGL + EXT
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ================================================================================================ bootstrap engine
def mf1_counts(tp, k, P, n):
    return PE.mf1_counts(tp, k, P, n)


def eval_idx(y, idx, specs):
    """Macro-F1 of every spec on every resample (rows of idx). Specs (pame_external.eval_idx + quota):
       ('fixed', pred) | ('plugin', q) | ('quota', score, k) | ('plugin_shift', L, c): plug-in rule on sigmoid(L + c)."""
    return PE.eval_idx(y, idx, specs)


class Tgt:
    """One target: test labels (scoring only), sources, per-seed source probabilities and Step-1 maps, the anchor
    pibar, the dev-selected single source, the PAME-L label draws, and the item-resample stream of the existing
    analysis of that target (so recomputed rows reproduce the stored CIs)."""

    def __init__(self, name, kind, y, S, pibar, bl, train_prior):
        self.name, self.kind, self.y, self.n = name, kind, np.asarray(y, int), len(y)
        self.S, self.pibar, self.bl, self.train_prior = list(S), float(pibar), bl, train_prior
        self.seed = {}                    # sd -> dict(p={s: prob}, ab={s: (a, b)}, eff={s: eff prior}, C={s: [...]})
        self.anchors = {}                 # sd -> list of N_DRAWS label-draw positive rates (None if impossible)
        self.dev = {}                     # sd -> {s: (list of dev logits, list of dev labels)} for A7

    def item_rng(self, c):
        if self.kind == "study":          # pame_supplementary.Boot
            return np.random.default_rng([RNG_SEED, LANGS.index(self.name), c])
        return np.random.default_rng([RNG_SEED, 31, PE.RNG_IDX[self.name], c])   # pame_external.rng_for

    def draw_rng(self, c):                # A5: label-draw choice per replicate (new stream)
        code = LANGS.index(self.name) if self.kind == "study" else 100 + PE.RNG_IDX[self.name]
        return np.random.default_rng([RNG_SEED, 45, code, c])


def run_boot(T, specs, B, chunk=1000):
    """All specs on the same B item resamples of target T (the target's existing resample stream)."""
    y = T.y
    ident = eval_idx(y, np.arange(T.n)[None, :], {k: v for k, v in specs.items() if v[0] != "fixed"})
    out = {k: np.empty(B) for k in specs}
    for c, st in enumerate(range(0, B, chunk)):
        mm = min(chunk, B - st)
        idx = T.item_rng(c).integers(0, T.n, (mm, T.n))
        for k, v in eval_idx(y, idx, specs).items():
            out[k][st:st + mm] = v
    return out, ident


# ================================================================================================ targets
def study_targets(store):
    out = {}
    for t in STUDY:
        S = [l for l in LANGS if l != t]
        pibar = float(np.mean([store.train_prior[l] for l in S]))
        bl, _ = best_label_free_single(store, t)
        T = Tgt(t, "study", store.test_y[t], S, pibar, bl, store.train_prior)
        nd = len(store.dev_y[t])
        for sd in SEEDS:
            p, ab, eff, C = {}, {}, {}, {}
            for s in S:
                r = store.run(s, sd)
                p[s] = r.test_prob[t]
                C[s] = [l for l in LANGS if l not in (t, s)]
                ab[s] = PX.cal_ab(store, s, sd, C[s])
                eff[s] = r.eff_prior
            T.seed[sd] = dict(p=p, ab=ab, eff=eff, C=C)
            T.dev[sd] = {s: ([logit(store.run(s, sd).dev_prob[l]) for l in C[s]], [store.dev_y[l] for l in C[s]])
                         for s in S}
            if N_L < nd:                  # E14 draws (pame_supplementary.run_e14): same stream, same order
                rng = np.random.default_rng([RNG_SEED, 8, LANGS.index(t), N_L, sd])
                T.anchors[sd] = [float(store.dev_y[t][rng.choice(nd, N_L, replace=False)].mean())
                                 for _ in range(N_DRAWS)]
            else:
                T.anchors[sd] = None
            # Steps 1-3 reproduce pame.run_variant
            rv = P2.run_variant(store, t, sd, "main")
            U = np.mean([ab[s][0] * logit(p[s]) + ab[s][1] for s in S], axis=0)
            assert np.allclose(U, rv["U"], atol=1e-12) and abs(rv["pi_bar"] - pibar) < 1e-15
        # TR zero-shot file prediction = p >= 0.5
        if t != "TR":
            for r in PX.complete_runs(store, t, BASE, "single_source", "TR")[0]:
                assert np.array_equal(r["pred"].astype(int), (T.seed[r["seed"]]["p"]["TR"] >= 0.5).astype(int))
        out[t] = T
    return out


def external_targets(store, name):
    """pame_external data path for one external set (model-identity checks and dev substitution included)."""
    PE.configure(name)
    st = copy.copy(store)
    st.src = dict(store.src)              # load_ext_predictions may substitute a re-run model's dev file
    ext, gold, _ = PE.load_ext_inputs()
    missing, rejected = PE.load_ext_predictions(st, ext, gold)
    assert not missing and not rejected, (missing, rejected)
    pibar = float(np.mean([st.train_prior[l] for l in LANGS]))
    bl, _ = best_label_free_single(st, PE.EXT_TARGETS[0])
    cal = {(s, sd): PE.calib_ext(st, s, sd) for (s, sd) in ext.prob}
    pool_y = PE.load_pool_labels()
    subst = sorted(f"{s} s{sd}" for (s, sd), ev in ext.evidence.items() if ev.get("dev_substituted"))
    out = {}
    for t in PE.EXT_TARGETS:
        y = gold.y[t]
        T = Tgt(t, "ext", y, LANGS, pibar, bl, st.train_prior)
        T.subst = subst
        yp = pool_y[t].reindex(ext.ids[(t, "pool")]).to_numpy(int)
        M = PE.run_methods(st, ext, t, pibar, bl, cal)          # reference rows of T19/T20 (checked below)
        for i, sd in enumerate(SEEDS):
            p = {s: ext.prob[(s, sd)][(t, "test")] for s in LANGS}
            ab = {s: cal[(s, sd)][:2] for s in LANGS}
            eff = {s: st.run(s, sd).eff_prior for s in LANGS}
            C = {s: cal[(s, sd)][2] for s in LANGS}
            T.seed[sd] = dict(p=p, ab=ab, eff=eff, C=C)
            T.dev[sd] = {s: ([logit(st.run(s, sd).dev_prob[l]) for l in C[s]], [st.dev_y[l] for l in C[s]])
                         for s in LANGS}
            rng = np.random.default_rng([RNG_SEED, 8, 100 + PE.RNG_IDX[t], N_L, sd])   # label-budget draws
            T.anchors[sd] = [float(yp[rng.choice(len(yp), N_L, replace=False)].mean()) for _ in range(N_DRAWS)]
            assert np.array_equal(ext.pred[("TR", sd)][(t, "test")], (p["TR"] >= 0.5).astype(int))
            T.ref = M
        out[t] = T
    return out, st


# ================================================================================================ methods
def method_runs(T, weights=None):
    """Every method of the R4 analyses on target T. Returns {key: dict(label, kind, runs)}; a run is
    dict(seed, pred, rerun) or, for label-light rows, dict(seed, draws=[dict(pred, rerun, anchor)]).
    weights: Step-1 weighting for A7 (None = the PAME maps of T, i.e. balanced weights)."""
    M = {}

    def add(key, label, kind, run):
        M.setdefault(key, dict(label=label, kind=kind, runs=[]))["runs"].append(run)

    n, pb = T.n, T.pibar
    cpb = float(logit(pb))
    for sd in SEEDS:
        R = T.seed[sd]
        z = {s: logit(R["p"][s]) for s in T.S}
        ab = R["ab"] if weights is None else {s: fit_weighted(*T.dev[sd][s], weights) for s in T.S}
        u = {s: ab[s][0] * z[s] + ab[s][1] for s in T.S}
        U = np.mean([u[s] for s in T.S], axis=0)
        q = expit(U + cpb)
        pred, k = plugin_decision(q)
        add("PAME", "PAME (label-free)", "label-free", dict(seed=sd, pred=pred, rerun=("plugin", q), score=U))
        if weights is not None:
            continue
        p6, k6 = quantile_decision(q, pb)
        add("A6", "PAME score, quota top round(pibar n) (A6)", "label-free",
            dict(seed=sd, pred=p6, rerun=("quota", q, k6), score=U))
        Upf = np.mean([z[s] - float(logit(R["eff"][s])) for s in T.S], axis=0)
        qpf = expit(Upf + cpb)
        add("A1", "prior-free naive ensemble + Step 3 (A1)", "label-free",
            dict(seed=sd, pred=plugin_decision(qpf)[0], rerun=("plugin", qpf), score=Upf))
        Pm = np.vstack([R["p"][s] for s in T.S])
        pm = Pm.mean(0)
        add("NAIVE@0.5", "naive ensemble (mean raw posterior >= 0.5)", "label-free",
            dict(seed=sd, pred=(pm >= 0.5).astype(int), rerun=None, score=pm))
        votes = (Pm >= 0.5).sum(0)
        add("MAJ@0.5", "majority vote at 0.5", "label-free",
            dict(seed=sd, pred=(2 * votes > len(T.S)).astype(int), rerun=None, score=votes / len(T.S)))
        for s in T.S:
            add(f"SS:{s}@0.5", f"single source {s} at 0.5", "label-free",
                dict(seed=sd, pred=(R["p"][s] >= 0.5).astype(int), rerun=None, score=R["p"][s]))
            qs = expit(u[s] + cpb)
            add(f"SS:{s}@pibar", f"single source {s} + Steps 1,3 at the matched anchor pibar", "label-free",
                dict(seed=sd, pred=plugin_decision(qs)[0], rerun=("plugin", qs), score=u[s]))
            qo = expit(u[s] + float(logit(T.train_prior[s])))
            add(f"SS:{s}@own", f"single source {s} + Steps 1,3 at its own training rate", "label-free",
                dict(seed=sd, pred=plugin_decision(qo)[0], rerun=("plugin", qo), score=u[s]))
        # ---- label-light rows (N = 50 labelled target items; same draws for every row)
        if T.anchors.get(sd) is None:
            continue
        ub = u.get("EN")                                                  # English is not a source on the EN target
        dl = {k: [] for k in ["PAME-L", "EN+S1-L", "A6-L", "NAIVEQ-L", "A1Q-L"] if not (k == "EN+S1-L" and ub is None)}
        for pih in T.anchors[sd]:
            c = float(logit(pih))                                         # E14 rule (logit clipped at 1e-6)
            kq = int(np.floor(pih * n + 0.5))
            for key, L in [("PAME-L", U), ("EN+S1-L", ub)][:len(dl) - 3]:
                qq = expit(L + c)
                assert len(np.unique(qq)) == len(np.unique(L)), "ties created by the sigmoid; plugin_shift inexact"
                pr, kk = plugin_decision(qq)
                dl[key].append(dict(pred=pr, rerun=("plugin_shift", L, c), anchor=pih, k=kk))
            for key, sc in [("A6-L", U), ("NAIVEQ-L", pm), ("A1Q-L", Upf)]:
                pr, kk = quantile_decision(sc, pih)
                assert kk == kq
                dl[key].append(dict(pred=pr, rerun=("quota", sc, kq), anchor=pih, k=kk))
        labs = {"PAME-L": "PAME-L (anchor from N = 50 labelled target items)",
                "EN+S1-L": "English source + Step 1, anchor from the same N = 50 labels",
                "A6-L": "PAME score, quota top round(pi_hat n) (same labels)",
                "NAIVEQ-L": "naive ensemble (mean raw posterior), quota top round(pi_hat n) (same labels)",
                "A1Q-L": "prior-free naive score (A1), quota top round(pi_hat n) (same labels)"}
        for key, d in dl.items():
            add(key, labs[key], "label-light", dict(seed=sd, draws=d, pred=d[0]["pred"], rerun=None,
                                                     score=U if key in ("PAME-L", "A6-L") else None))
    return M


def fit_weighted(z_list, y_list, scheme):
    """Step 1 (eq. 2) with language weights W_l: balanced 1/|C| (PAME), size-proportional n_l / sum n, or
    sqrt(n_l) / sum sqrt(n); within a language the weight is split equally between the classes, as in eq. (2)."""
    n = np.array([len(y) for y in y_list], float)
    W = {"balanced": np.full(len(n), 1.0 / len(n)), "size": n / n.sum(), "sqrt": np.sqrt(n) / np.sqrt(n).sum()}[scheme]
    w = []
    for Wl, y in zip(W, y_list):
        y = np.asarray(y, float)
        n1, n0 = (y == 1).sum(), (y == 0).sum()
        w.append(np.where(y == 1, Wl / (2 * max(n1, 1)), Wl / (2 * max(n0, 1))))
    return fit_cal(np.concatenate(z_list), np.concatenate([np.asarray(y, float) for y in y_list]), np.concatenate(w))


def evaluate(T, M, B):
    """Bootstrap every run (label-light: every draw) on the same B resamples; per method: obs (per seed), R (seeds x B,
    Step 3 re-run; label-light rows averaged over the draws of a seed = conditional on the drawn label sets),
    and for label-light rows D (seeds x draws x B) and obs_draw (seeds x draws)."""
    specs = {}
    for k, m in M.items():
        for i, r in enumerate(m["runs"]):
            if "draws" in r:
                for j, d in enumerate(r["draws"]):
                    specs[f"{k}|{i}|{j}"] = d["rerun"]
            else:
                specs[f"{k}|{i}"] = r["rerun"] if r["rerun"] is not None else ("fixed", np.asarray(r["pred"], int))
    out, ident = run_boot(T, specs, B)
    for k, m in M.items():                      # engine identity: re-run on the original sample = stored prediction
        for i, r in enumerate(m["runs"]):
            if "draws" in r:
                for j, d in enumerate(r["draws"]):
                    assert abs(ident[f"{k}|{i}|{j}"][0] - mf1(T.y, d["pred"])) < 1e-12, (T.name, k)
            elif r["rerun"] is not None:
                assert abs(ident[f"{k}|{i}"][0] - mf1(T.y, r["pred"])) < 1e-12, (T.name, k)
    for k, m in M.items():
        m["seeds"] = [r["seed"] for r in m["runs"]]
        if "draws" in m["runs"][0]:
            m["obs_draw"] = np.array([[mf1(T.y, d["pred"]) for d in r["draws"]] for r in m["runs"]])
            m["rate_draw"] = np.array([[d["pred"].mean() for d in r["draws"]] for r in m["runs"]])
            m["D"] = np.stack([np.vstack([out[f"{k}|{i}|{j}"] for j in range(len(r["draws"]))])
                               for i, r in enumerate(m["runs"])])
            m["obs"] = m["obs_draw"].mean(1)
            m["rate"] = m["rate_draw"].mean(1)
            m["R"] = m["D"].mean(1)
            m["anchor"] = np.array([[d["anchor"] for d in r["draws"]] for r in m["runs"]])
        else:
            m["obs"] = np.array([mf1(T.y, r["pred"]) for r in m["runs"]])
            m["rate"] = np.array([np.mean(r["pred"]) for r in m["runs"]])
            m["R"] = np.vstack([out[f"{k}|{i}"] for i in range(len(m["runs"]))])
        sc = [r.get("score") for r in m["runs"]]
        m["auroc"] = float(np.mean([auroc(T.y, s) for s in sc])) if all(s is not None for s in sc) else np.nan
    return M


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def _boot_target(T, B):
    """Worker: all methods of one target, bootstrapped (targets are independent; results are identical to a serial
    run because every target uses its own fixed random streams)."""
    M = method_runs(T)
    return evaluate(T, M, B)


def _a7_target(T, base_preds, B):
    """Worker for A7: PAME with the three Step-1 weightings on one target."""
    rows, rep = [], {}
    for sch in ["balanced", "size", "sqrt"]:
        if sch == "balanced":
            for sd in SEEDS:                        # balanced weights = PAME's eq. (2) maps
                for s in T.S:
                    a_, b_ = fit_weighted(*T.dev[sd][s], "balanced")
                    A_, B_ = T.seed[sd]["ab"][s]
                    assert abs(a_ - A_) < 1e-6 and abs(b_ - B_) < 1e-6, (T.name, sd, s, a_, A_, b_, B_)
        M = method_runs(T, weights=sch)
        if sch == "balanced":
            assert all(np.array_equal(r["pred"], p0) for r, p0 in zip(M["PAME"]["runs"], base_preds)), T.name
        evaluate(T, M, B)
        rep[sch] = M["PAME"]
        ab = [fit_weighted(*T.dev[sd][s], sch) for sd in SEEDS for s in T.S]
        R = M["PAME"]["R"].mean(0)
        rows.append(dict(target=T.name, weights=sch, macro_f1=float(M["PAME"]["obs"].mean()), ci_lo=ci(R)[0],
                         ci_hi=ci(R)[1], pred_pos_rate=float(M["PAME"]["rate"].mean()), auroc=M["PAME"]["auroc"],
                         true_rate=float(T.y.mean()), mean_a=float(np.mean([x[0] for x in ab])),
                         mean_b=float(np.mean([x[1] for x in ab])),
                         per_seed=";".join(f"{sd}:{x:.4f}" for sd, x in zip(SEEDS, M["PAME"]["obs"]))))
    return rows, rep


# ================================================================================================ R4-A1
def a1_identity():
    rows = []
    pairs = [(f, "predictions_dev_external2") for f in sorted((OUT / "predictions_dev_external2").glob("*.csv"))] + \
            [(f, "predictions_dev_external") for f in sorted((OUT / "predictions_dev_external").glob("*.csv"))]
    for f, folder in pairs:
        r = pd.read_csv(f, dtype={"id": str})
        s, sd = r.train_sources.iloc[0], int(r.seed.iloc[0])
        sf = OUT / "predictions_dev" / f"{BASE}__{s}__single_source__s{sd}.csv"
        o = pd.read_csv(sf, dtype={"id": str})
        m = o.merge(r, on=["target_lang", "id"], suffixes=("_study", "_rep"), validate="one_to_one")
        assert len(m) == len(o) == len(r), f.name
        assert (m.gold_study == m.gold_rep).all()
        d = (m.prob_pos_study - m.prob_pos_rep).abs()
        own = m[m.target_lang == s]
        rows.append(dict(replica_file=f"{folder}/{f.name}", study_file=f"predictions_dev/{sf.name}", source=s, seed=sd,
                         external_set="DE/PL (ext2)" if folder.endswith("2") else "AR/DA/GR (ext1)",
                         n_dev_items=len(m), max_abs_dprob=float(d.max()), mean_abs_dprob=float(d.mean()),
                         share_dprob_le_1e6=float((d <= 1e-6 + 1e-12).mean()),
                         pred_agreement=float((m.pred_study == m.pred_rep).mean()),
                         n_pred_disagree=int((m.pred_study != m.pred_rep).sum()),
                         own_dev_mf1_study=float(f1_score(own.gold_study, own.pred_study, average="macro")),
                         own_dev_mf1_replica=float(f1_score(own.gold_rep, own.pred_rep, average="macro")),
                         files_byte_identical_probs=bool(np.array_equal(m.prob_pos_study.to_numpy(),
                                                                         m.prob_pos_rep.to_numpy()))))
    A = pd.DataFrame(rows)
    for lab, q in [("all 15 ext2 replicas", A[A.external_set.str.startswith("DE")]),
                   ("14 ext2 replicas without EN s123", A[A.external_set.str.startswith("DE") &
                                                          ~((A.source == "EN") & (A.seed == 123))])]:
        rows.append(dict(replica_file=f"SUMMARY: {lab}", n_dev_items=int(q.n_dev_items.sum()),
                         max_abs_dprob=q.max_abs_dprob.max(), mean_abs_dprob=float(np.average(
                             q.mean_abs_dprob, weights=q.n_dev_items)),
                         pred_agreement=float(np.average(q.pred_agreement, weights=q.n_dev_items)),
                         n_pred_disagree=int(q.n_pred_disagree.sum())))
    return pd.DataFrame(rows)


# ================================================================================================ R4-A2
A2_METHODS = [("PAME", "PAME (label-free)"), ("PAME-L", "PAME-L, N = 50"),
              ("SS:EN@pibar", "English + Steps 1,3 (matched anchor)"), ("A1", "A1 (prior-free naive + Step 3)"),
              ("NAIVE@0.5", "naive ensemble at 0.5"), ("SS:EN@0.5", "English at 0.5"),
              ("SS:TR@0.5", "TR zero-shot (TR at 0.5)")]


def mean_block(MS, tg, k):
    if not all(k in MS[t] for t in tg):
        return None
    Rv = np.mean([MS[t][k]["R"].mean(0) for t in tg], axis=0)
    return dict(macro_f1=float(np.mean([MS[t][k]["obs"].mean() for t in tg])), ci=ci(Rv), rv=Rv,
                rate=float(np.mean([MS[t][k]["rate"].mean() for t in tg])))


def paired_mean(MS, tg, a, b):
    if not all(a in MS[t] and b in MS[t] for t in tg):
        return None
    d = np.mean([MS[t][a]["R"].mean(0) - MS[t][b]["R"].mean(0) for t in tg], axis=0)
    obs = float(np.mean([MS[t][a]["obs"].mean() - MS[t][b]["obs"].mean() for t in tg]))
    return dict(diff=obs, ci=ci(d), p=pval(d), d=d)


SCOPES = [("MEAN5", EXT, "five external languages AR, DA, GR, DE, PL"),
          ("MEAN9", NINE, "nine non-source targets KO, JA, FI, HU + AR, DA, GR, DE, PL"),
          ("MEAN4", AGGL, "four study targets KO, JA, FI, HU"),
          ("MEAN8", ["KO", "JA", "FI"] + EXT, "eight targets (HU excluded: 40 dev items < N = 50)"),
          ("MEAN11", STUDY + EXT, "all eleven targets (methods defined on every target only)")]


def a2(MS):
    rows, prow = [], []
    for t in NINE + ["EN", "TR"]:
        for k, lab in A2_METHODS:
            if k not in MS[t]:
                continue
            m = MS[t][k]
            lo, hi = ci(m["R"].mean(0))
            rows.append(dict(scope=t, targets=t, method_key=k, method=lab, macro_f1=float(m["obs"].mean()),
                             ci_lo=lo, ci_hi=hi, pred_pos_rate=float(m["rate"].mean()),
                             true_rate=float(MS[t]["_T"].y.mean()), auroc=m["auroc"], n_seeds=len(m["obs"])))
    for sc, tg, desc in SCOPES:
        for k, lab in A2_METHODS:
            if sc == "MEAN8" and k != "PAME-L":
                continue
            if sc != "MEAN8" and k == "PAME-L" and sc not in ("MEAN5",):
                continue
            mb = mean_block(MS, tg, k)
            if mb is None:
                continue
            rows.append(dict(scope=sc, targets=",".join(tg), method_key=k, method=lab, macro_f1=mb["macro_f1"],
                             ci_lo=mb["ci"][0], ci_hi=mb["ci"][1], pred_pos_rate=mb["rate"],
                             true_rate=float(np.mean([MS[t]["_T"].y.mean() for t in tg])), n_seeds=3))
        keys = [k for k, _ in A2_METHODS]
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if sc == "MEAN8" and "PAME-L" not in (a, b):
                    continue
                if sc not in ("MEAN5", "MEAN8") and "PAME-L" in (a, b):
                    continue
                pr = paired_mean(MS, tg, a, b)
                if pr is None:
                    continue
                prow.append(dict(scope=sc, targets=",".join(tg), method_a=a, method_b=b, diff=pr["diff"],
                                 ci_lo=pr["ci"][0], ci_hi=pr["ci"][1], p_item=pr["p"],
                                 note="PAME-L: conditional on the drawn label sets" if "PAME-L" in (a, b) else ""))
    # per-target paired PAME - comparator and PAME-L - comparator
    for t in NINE:
        for a in ["PAME", "PAME-L"]:
            for b, _ in A2_METHODS:
                if b == a or a not in MS[t] or b not in MS[t] or (a == "PAME-L" and b == "PAME" and False):
                    continue
                pr = paired_mean(MS, [t], a, b)
                prow.append(dict(scope=t, targets=t, method_a=a, method_b=b, diff=pr["diff"], ci_lo=pr["ci"][0],
                                 ci_hi=pr["ci"][1], p_item=pr["p"],
                                 note="PAME-L: conditional on the drawn label sets" if "PAME-L" in (a, b) else ""))
    return pd.DataFrame(rows), pd.DataFrame(prow)


# ================================================================================================ R4-A3
def family(T, extended=False):
    F = ["PAME", "A1", "A6", "NAIVE@0.5"] + [f"SS:{s}@0.5" for s in T.S] + [f"SS:{s}@pibar" for s in T.S]
    if extended:
        F += [f"SS:{s}@own" for s in T.S] + ["MAJ@0.5"]
    return F


def a3(MS, B):
    rows, srows = [], []
    for ext_flag, fam_name in [(False, "main"), (True, "extended")]:
        REG = {}                                    # (target, method label) -> regret replicate vector
        for t in NINE:
            T = MS[t]["_T"]
            F = family(T, ext_flag)
            obs = {k: MS[t][k]["obs"].mean() for k in F}
            best = max(F, key=lambda k: obs[k])
            Rm = np.vstack([MS[t][k]["R"].mean(0) for k in F])
            best_b = Rm.max(0)
            order = sorted(F, key=lambda k: -obs[k])
            alias = {f"SS:{T.bl}@pibar": "DEVSEL+S13"}
            for i, k in enumerate(F):
                rg = obs[best] - obs[k]
                REG[(t, k)] = best_b - Rm[i]
                pr = paired_mean(MS, [t], best, k) if k != best else None
                rows.append(dict(family=fam_name, target=t, method_key=k, macro_f1=obs[k], best_method=best,
                                 best_macro_f1=obs[best], regret=rg, rank=order.index(k) + 1, n_family=len(F),
                                 p_best_minus_method=pr["p"] if pr else np.nan,
                                 dev_selected_source=T.bl, is_dev_selected_S13=k == f"SS:{T.bl}@pibar"))
                if k in alias:
                    REG[(t, alias[k])] = REG[(t, k)]
                    rows.append({**rows[-1], "method_key": "DEVSEL+S13"})
        R = pd.DataFrame([r for r in rows if r["family"] == fam_name])
        summ_keys = ["PAME", "A1", "A6", "NAIVE@0.5", "DEVSEL+S13"] + \
                    [f"SS:{s}@pibar" for s in LANGS] + [f"SS:{s}@0.5" for s in LANGS] + \
                    ([f"SS:{s}@own" for s in LANGS] + ["MAJ@0.5"] if ext_flag else [])
        for k in summ_keys:
            q = R[R.method_key == k]
            if not len(q):
                continue
            tg = list(q.target)
            out = dict(family=fam_name, method_key=k, n_targets=len(q), targets=",".join(tg),
                       mean_regret=q.regret.mean(), worst_regret=q.regret.max(),
                       worst_target=q.loc[q.regret.idxmax(), "target"], median_regret=q.regret.median(),
                       n_best=int((q.regret == 0).sum()), n_regret_le_0_01=int((q.regret <= 0.01).sum()),
                       n_regret_le_0_02=int((q.regret <= 0.02).sum()),
                       n_not_sig_below_best=int(((q.regret == 0) | (q.p_best_minus_method >= 0.05)).sum()),
                       mean_rank=q["rank"].mean())
            for nm, sub in [("study4", AGGL), ("ext5", EXT)]:
                qq = q[q.target.isin(sub)]
                out[f"mean_regret_{nm}"] = qq.regret.mean() if len(qq) == len(sub) else np.nan
                out[f"worst_regret_{nm}"] = qq.regret.max() if len(qq) == len(sub) else np.nan
            if len(q) == len(NINE):
                v = np.mean([REG[(t, k)] for t in NINE], axis=0)
                out["mean_regret_boot_ci_lo"], out["mean_regret_boot_ci_hi"] = ci(v)
            srows.append(out)
    return pd.DataFrame(rows), pd.DataFrame(srows)


# ================================================================================================ R4-A4
A4_COMP = [("EN+S1-L", "English + Step 1, anchor from the same 50 labels"),
           ("A6-L", "PAME score, quota at pi_hat (same labels)"),
           ("NAIVEQ-L", "naive ensemble, quota at pi_hat (same labels)")]


def a4(MS):
    mrows, crows = [], []
    for t in EXT + ["MEAN5"]:
        tg = EXT if t == "MEAN5" else [t]
        for k in ["PAME-L", "EN+S1-L", "A6-L", "NAIVEQ-L", "A1Q-L", "PAME"]:
            mb = mean_block(MS, tg, k)
            ex = dict(anchor_mean=float(np.mean([MS[x][k]["anchor"].mean() for x in tg]))) if "anchor" in MS[tg[0]][k] \
                else {}
            mrows.append(dict(target=t, method_key=k, method=MS[tg[0]][k]["label"], macro_f1=mb["macro_f1"],
                              ci_lo=mb["ci"][0], ci_hi=mb["ci"][1], pred_pos_rate=mb["rate"],
                              true_rate=float(np.mean([MS[x]["_T"].y.mean() for x in tg])), **ex))
        for b, lab in A4_COMP + [("A1Q-L", "prior-free naive score, quota at pi_hat (descriptive)")]:
            pr = paired_mean(MS, tg, "PAME-L", b)
            crows.append(dict(target=t, contrast=f"PAME-L - {b}", comparator=lab, diff=pr["diff"], ci_lo=pr["ci"][0],
                              ci_hi=pr["ci"][1], p_item=pr["p"],
                              in_holm_family=bool(t != "MEAN5" and b != "A1Q-L")))
    C = pd.DataFrame(crows)
    fam = C.in_holm_family
    C["p_holm"] = np.nan
    C.loc[fam, "p_holm"] = holm(C.loc[fam, "p_item"].to_numpy())
    C["holm_family"] = np.where(fam, "secondary: PAME-L - {EN+S1-L, A6-L, NAIVEQ-L} x {AR, DA, GR, DE, PL}, m = 15", "")
    C["decision"] = np.where(~fam, "",
                             np.where(C.p_holm < 0.05, np.where(C["diff"] > 0, "PAME-L higher", "PAME-L lower"), "tie"))
    C["inference"] = "conditional on the drawn label sets (20 draws x 3 seeds; draw anchors held fixed)"
    return pd.DataFrame(mrows), C


# ================================================================================================ R4-A5
A5_COMP = [("PAME", "label-free"), ("SS:EN@pibar", "label-free"), ("A1", "label-free"), ("NAIVE@0.5", "label-free"),
           ("SS:EN@0.5", "label-free"), ("SS:TR@0.5", "label-free"), ("EN+S1-L", "same labels"),
           ("A6-L", "same labels"), ("NAIVEQ-L", "same labels")]


def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def joint_rep(MS, t, keys, B, chunk=1000):
    """Unconditional replicates: the item resample of the main bootstrap plus, per replicate and seed, ONE label draw
    chosen at random (the same draw for every label-using row). Returns {key: B-vector of the seed mean}."""
    T = MS[t]["_T"]
    J = np.concatenate([T.draw_rng(c).integers(0, N_DRAWS, (min(chunk, B - st), len(SEEDS)))
                        for c, st in enumerate(range(0, B, chunk))])
    out = {}
    for k in keys:
        m = MS[t][k]
        if "D" in m:
            out[k] = np.mean([m["D"][i, J[:, i], np.arange(B)] for i in range(len(SEEDS))], axis=0)
        else:
            out[k] = m["R"].mean(0)
    return out


def a5(MS, B):
    rows = []
    keys = ["PAME-L"] + [k for k, _ in A5_COMP]
    JR = {t: joint_rep(MS, t, keys, B) for t in EXT}
    for t in EXT + ["MEAN5"]:
        tg = EXT if t == "MEAN5" else [t]
        L = np.mean([MS[x]["PAME-L"]["obs_draw"] for x in tg], axis=0)            # seeds x draws (single draws)
        for b, kind in A5_COMP:
            if "obs_draw" in MS[tg[0]][b]:
                C = np.mean([MS[x][b]["obs_draw"] for x in tg], axis=0)
            else:
                C = np.mean([np.repeat(MS[x][b]["obs"][:, None], N_DRAWS, 1) for x in tg], axis=0)
            d = (L - C).ravel()
            nw, nt = int((d > 0).sum()), int((d == 0).sum())
            lo, hi = wilson(nw, len(d))
            dj = np.mean([JR[x]["PAME-L"] - JR[x][b] for x in tg], axis=0)
            dc = np.mean([MS[x]["PAME-L"]["R"].mean(0) - MS[x][b]["R"].mean(0) for x in tg], axis=0)
            rows.append(dict(target=t, comparator=b, comparator_kind=kind, n_single_draws=len(d),
                             share_PAME_L_wins=nw / len(d), share_ties=nt / len(d), wilson95_lo=lo, wilson95_hi=hi,
                             single_draw_diff_mean=d.mean(), single_draw_diff_p2_5=np.percentile(d, 2.5),
                             single_draw_diff_p97_5=np.percentile(d, 97.5),
                             joint_diff_ci_lo=ci(dj)[0], joint_diff_ci_hi=ci(dj)[1], joint_p=pval(dj),
                             joint_prob_PAME_L_higher=float((dj > 0).mean()),
                             conditional_diff=float(d.mean()), conditional_ci_lo=ci(dc)[0],
                             conditional_ci_hi=ci(dc)[1], conditional_p=pval(dc)))
    return pd.DataFrame(rows)


# ================================================================================================ R4-A6
def a6(MS_study, store):
    """E12 protocol (pame_supplementary.run_e12): same resamples (same stream), PAME / A6 / A1 / TR-ZS / ORACLE recomputed,
    plus PAME-L: per resample N = 50 positions drawn without replacement from the stressed pool, anchor = their
    positive rate (zero positives: 0.5 / (N + 1); all positive: 1 - 0.5 / (N + 1)), plug-in rule on the whole
    stressed pool; the same 50 positions for the three seed models; scored on the whole stressed pool."""
    long, AG, trig = [], {}, []
    for t in STUDY:
        T = MS_study[t]["_T"]; M = MS_study[t]
        y = T.y; n = T.n
        kq = int(np.floor(T.pibar * n + 0.5))
        U = [r["score"] for r in M["PAME"]["runs"]]
        meth = {"PAME": [r["rerun"] for r in M["PAME"]["runs"]],
                "A6": [("quota", u, kq) for u in U],
                "NAIVE_PF_S3": [r["rerun"] for r in M["A1"]["runs"]],
                "ORACLE_cut": [("oracle", u) for u in U]}
        if t != "TR":
            meth["TRZS_05"] = [("fixed", r["pred"]) for r in M["SS:TR@0.5"]["runs"]]
        else:
            meth["TRZS_05"] = [("fixed", r["pred"]) for r in PX.complete_runs(store, "TR", BASE, "single_source",
                                                                             "TR")[0]]
            meth["TRZS_05"] = [("fixed", np.asarray(sp[1], int)) for sp in meth["TRZS_05"]]
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        for p in PX.E12_PREVS:
            npos = int(np.floor(p * n + 0.5))
            rng = np.random.default_rng([RNG_SEED, 12, LANGS.index(t), int(round(p * 100))])
            idx = np.concatenate([pos[rng.integers(0, len(pos), (PX.E12_R, npos))],
                                  neg[rng.integers(0, len(neg), (PX.E12_R, n - npos))]], axis=1)
            idx = rng.permuted(idx, axis=1)
            Y = y[idx]
            rl = np.random.default_rng([RNG_SEED, 46, LANGS.index(t), int(round(p * 100))])
            lab = np.vstack([rl.choice(n, N_L, replace=False) for _ in range(PX.E12_R)])
            npl = np.take_along_axis(Y, lab, 1).sum(1)
            pih = npl / N_L
            pih = np.where(npl == 0, 0.5 / (N_L + 1), np.where(npl == N_L, 1 - 0.5 / (N_L + 1), pih))
            trig.append(dict(target=t, prevalence=p, n_resamples=PX.E12_R, n_zero_pos=int((npl == 0).sum()),
                             n_all_pos=int((npl == N_L).sum()), anchor_mean=float(pih.mean()),
                             anchor_p2_5=float(np.percentile(pih, 2.5)), anchor_p97_5=float(np.percentile(pih, 97.5))))
            cvec = logit(pih)
            res = {}
            for nm, specs in meth.items():
                F, K = zip(*[PX.eval_rows(y, idx, sp) for sp in specs])
                res[nm] = (np.mean(F, axis=0), np.mean(K, axis=0) / n)
            FL, KL = [], []
            m_, rr = idx.shape[0], np.arange(idx.shape[0])
            P = Y.sum(1)
            for u in U:
                Lr = u[idx]
                o = np.argsort(-Lr, axis=1, kind="stable")
                Ls = np.take_along_axis(Lr, o, 1)
                cy = np.concatenate([np.zeros((m_, 1)), np.cumsum(np.take_along_axis(Y, o, 1), 1)], 1)
                k = PX.plugin_k_rows(expit(Ls + cvec[:, None]))
                FL.append(mf1_counts(cy[rr, k], k, P, n)); KL.append(k / n)
            res["PAME_L"] = (np.mean(FL, axis=0), np.mean(KL, axis=0))
            for nm, (f, r_) in res.items():
                long.append(dict(target=t, n=n, prevalence=p, n_pos=npos, method=nm, mf1_mean=f.mean(),
                                 mf1_p2_5=np.percentile(f, 2.5), mf1_p97_5=np.percentile(f, 97.5),
                                 rate_mean=r_.mean()))
                if t in AGGL:
                    AG.setdefault((p, nm), []).append((f, r_))
            for b in ["PAME", "NAIVE_PF_S3", "TRZS_05", "A6"]:
                d = res["PAME_L"][0] - res[b][0]
                long.append(dict(target=t, n=n, prevalence=p, n_pos=npos, method=f"PAME_L - {b}", mf1_mean=d.mean(),
                                 mf1_p2_5=np.percentile(d, 2.5), mf1_p97_5=np.percentile(d, 97.5),
                                 share_positive=float((d > 0).mean())))
                if t in AGGL:
                    AG.setdefault((p, f"PAME_L - {b}"), []).append((d, None))
        log(f"A6 stress test {t} done")
    for (p, nm), v in AG.items():
        f = np.mean([a for a, _ in v], axis=0)
        row = dict(target="agg4", prevalence=p, method=nm, mf1_mean=f.mean(), mf1_p2_5=np.percentile(f, 2.5),
                   mf1_p97_5=np.percentile(f, 97.5))
        if v[0][1] is not None:
            row["rate_mean"] = float(np.mean([b for _, b in v], axis=0).mean())
        else:
            row["share_positive"] = float((f > 0).mean())
        long.append(row)
    return pd.DataFrame(long), pd.DataFrame(trig)


# ================================================================================================ R4-A7
def a7(MSa, B):
    rows, REP = [], {}
    with ProcessPoolExecutor(max_workers=min(len(MSa), os.cpu_count() or 1)) as ex:
        futs = {t: ex.submit(_a7_target, T, [r["pred"] for r in MB["PAME"]["runs"]], B) for t, (T, MB) in MSa.items()}
        for t in MSa:
            r_, rep = futs[t].result()
            rows += r_
            for sch, m in rep.items():
                REP[(t, sch)] = m
            log(f"A7 {t} done")
    out = pd.DataFrame(rows)
    prow = []
    for scope, tg in [(t, [t]) for t in MSa] + [("agg4", AGGL), ("MEAN5", EXT)]:
        if not all(t in MSa for t in tg):
            continue
        for sch in ["size", "sqrt"]:
            d = np.mean([REP[(t, sch)]["R"].mean(0) - REP[(t, "balanced")]["R"].mean(0) for t in tg], axis=0)
            obs = float(np.mean([REP[(t, sch)]["obs"].mean() - REP[(t, "balanced")]["obs"].mean() for t in tg]))
            mv = np.mean([REP[(t, sch)]["R"].mean(0) for t in tg], axis=0)
            prow.append(dict(target=scope, weights=sch,
                             macro_f1=float(np.mean([REP[(t, sch)]["obs"].mean() for t in tg])),
                             ci_lo=ci(mv)[0], ci_hi=ci(mv)[1],
                             balanced_macro_f1=float(np.mean([REP[(t, "balanced")]["obs"].mean() for t in tg])),
                             diff_vs_balanced=obs, diff_ci_lo=ci(d)[0], diff_ci_hi=ci(d)[1], p_item=pval(d)))
    return out, pd.DataFrame(prow)


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    a = ap.parse_args(argv)
    B = a.B
    TAB.mkdir(parents=True, exist_ok=True)
    store = P2.load_store(False)
    log("store loaded")
    A1 = a1_identity()
    A1.round(8).to_csv(TAB / "T21_A1_model_identity.csv", index=False)
    log("A1 done")
    TS = study_targets(store)
    TE1, st1 = external_targets(store, "ext1")
    TE2, st2 = external_targets(store, "ext2")
    TT = {**TS, **TE1, **TE2}
    log("targets built; dev-selected sources:", {t: T.bl for t, T in TT.items()})
    MS, checks = {}, []
    order = sorted(NINE + ["EN", "TR"], key=lambda t: -TT[t].n)          # largest first (load balance)
    with ProcessPoolExecutor(max_workers=min(len(order), os.cpu_count() or 1)) as ex:
        futs = {t: ex.submit(_boot_target, TT[t], B) for t in order}
        for t in NINE + ["EN", "TR"]:
            M = futs[t].result()
            T = TT[t]
            M["_T"] = T
            MS[t] = M
            checks += reproduce(T, M, B)
            log(f"{t}: {len([k for k in M if k != '_T'])} methods bootstrapped (n = {T.n})")
    CH = pd.DataFrame(checks)
    bad = CH[~CH.ok]
    assert not len(bad), bad.to_string()
    CH.round(8).to_csv(TAB / "T21_reproduction_checks.csv", index=False)
    log(f"reproduction checks: {len(CH)} values, all within tolerance")
    S2, P2r = a2(MS)
    S2.round(6).to_csv(TAB / "T21_A2_summary.csv", index=False)
    P2r.round(6).to_csv(TAB / "T21_A2_paired.csv", index=False)
    R3, S3 = a3(MS, B)
    R3.round(6).to_csv(TAB / "T21_A3_regret.csv", index=False)
    S3.round(6).to_csv(TAB / "T21_A3_regret_summary.csv", index=False)
    M4, C4 = a4(MS)
    M4.round(6).to_csv(TAB / "T21_A4_label_budget_methods.csv", index=False)
    C4.round(6).to_csv(TAB / "T21_A4_label_budget_contrasts.csv", index=False)
    A5 = a5(MS, B)
    A5.round(6).to_csv(TAB / "T21_A5_unconditional.csv", index=False)
    log("A2-A5 done")
    L6, Z6 = a6(MS, store)
    L6.round(6).to_csv(TAB / "T21_A6_stress_long.csv", index=False)
    Z6.round(6).to_csv(TAB / "T21_A6_stress_anchor.csv", index=False)
    W = L6[~L6.method.str.contains(" - ")].pivot_table(index=["target", "prevalence"], columns="method",
                                                        values="mf1_mean", sort=False).reset_index()
    W = W[["target", "prevalence", "PAME", "PAME_L", "NAIVE_PF_S3", "TRZS_05", "A6", "ORACLE_cut"]]
    W["_o"] = W.target.map({t: i for i, t in enumerate(STUDY + ["agg4"])})
    W = W.sort_values(["_o", "prevalence"], kind="stable").drop(columns="_o")
    W.columns.name = None
    W.round(6).to_csv(TAB / "T21_A6_stress_wide.csv", index=False)
    log("A6 done")
    MSa = {t: (TT[t], MS[t]) for t in AGGL + ["EN", "TR"] + EXT}
    A7, A7p = a7(MSa, B)
    A7.round(6).to_csv(TAB / "T21_A7_calweights.csv", index=False)
    A7p.round(6).to_csv(TAB / "T21_A7_calweights_paired.csv", index=False)
    log("A7 done")
    write_report(TT, MS, A1, S2, P2r, R3, S3, M4, C4, A5, L6, Z6, W, A7, A7p, CH, B, store)
    log("report written")
    return 0


# ================================================================================================ reproduction
def reproduce(T, M, B):
    """Recomputed rows vs the stored tables (Macro-F1 and bootstrap CI where the same resample stream was used; the
    stored CIs use B = 10000, so CI limits are compared only when B = 10000)."""
    out = []

    def chk(what, mine, ref, tol):
        if " CI " in f" {what} " and B != 10000:
            return
        out.append(dict(target=T.name, check=what, recomputed=mine, stored=ref, ok=bool(abs(mine - ref) <= tol)))

    if T.kind == "ext":
        name = "T19_external.csv" if T.name in EXT1 else "T20_external2.csv"
        ref = pd.read_csv(TAB / name)
        ref = ref[(ref.level == "mean_over_seeds") & (ref.target == T.name)].set_index("row")
        for mine, theirs in [("PAME", "PAME"), ("A1", "A1"), ("A6", "A6"), ("NAIVE@0.5", "NAIVE@0.5"),
                             ("MAJ@0.5", "MAJ@0.5"), ("SS:TR@0.5", "TR-ZS"), (f"SS:{T.bl}@0.5", "best-LF-single"),
                             (f"SS:{T.bl}@pibar", "best-LF+S13")]:
            m = M[mine]
            chk(f"{theirs} Macro-F1", m["obs"].mean(), ref.at[theirs, "macro_f1"], 2e-6)
            lo, hi = ci(m["R"].mean(0))
            chk(f"{theirs} CI low", lo, ref.at[theirs, "ci_low"], 2e-6)
            chk(f"{theirs} CI high", hi, ref.at[theirs, "ci_high"], 2e-6)
        for mine, theirs in [("PAME", "PAME"), ("A1", "A1"), ("A6", "A6"), (f"SS:{T.bl}@pibar", "best-LF+S13")]:
            for r, rr in zip(M[mine]["runs"], T.ref[theirs]["runs"]):
                chk(f"{theirs} s{r['seed']} predictions identical", float(np.array_equal(r["pred"], rr["pred"])), 1.0, 0)
        if T.name in EXT2:
            for mine, theirs in [("PAME-L", "E14N50:PAME"), ("EN+S1-L", "E14N50:BL")]:
                m = M[mine]
                chk(f"{theirs} Macro-F1", m["obs"].mean(), ref.at[theirs, "macro_f1"], 2e-6)
                lo, hi = ci(m["R"].mean(0))
                chk(f"{theirs} CI low", lo, ref.at[theirs, "ci_low"], 2e-6)
                chk(f"{theirs} CI high", hi, ref.at[theirs, "ci_high"], 2e-6)
        lab = pd.read_csv(TAB / ("T19_external_labels.csv" if T.name in EXT1 else "T20_external2_labels.csv"))
        lab = lab[(lab.analysis == "E14") & (lab.N == N_L) & (lab.target == T.name)].set_index("method")
        chk("E14 N=50 PAME mean (label-budget section)", M["PAME-L"]["obs"].mean(), lab.at["PAME", "mf1_mean"], 2e-6)
        chk("E14 N=50 BL+S1 mean (label-budget section)", M["EN+S1-L"]["obs"].mean(), lab.at["BL+S1", "mf1_mean"], 2e-6)
        chk("E14 N=50 anchor mean", M["PAME-L"]["anchor"].mean(), lab.at["PAME", "anchor_mean"], 2e-6)
    else:
        e10 = pd.read_csv(TAB / "T18_E10_matched_anchor.csv")
        e10 = e10[e10.target == T.name].set_index("row")
        for s in T.S:
            for an, mine in [("pibar_t", f"SS:{s}@pibar"), ("own", f"SS:{s}@own")]:
                if f"SS:{s}@{an}" in e10.index:
                    chk(f"E10 SS:{s}@{an} Macro-F1", M[mine]["obs"].mean(), e10.at[f"SS:{s}@{an}", "macro_f1"], 2e-6)
        e11 = pd.read_csv(TAB / "T18_E11_priorfree.csv")
        e11 = e11[e11.target == T.name].set_index("row")
        for mine, theirs in [("A1", "NAIVE-PF+S3"), ("A6", "A6"), ("NAIVE@0.5", "NAIVE@0.5"), ("MAJ@0.5", "MAJ@0.5")]:
            chk(f"E11 {theirs} Macro-F1", M[mine]["obs"].mean(), e11.at[theirs, "macro_f1"], 2e-6)
        ci_ = pd.read_csv(TAB / "T18_E1_pame_ci.csv").set_index("target")
        lo, hi = ci(M["PAME"]["R"].mean(0))
        chk("PAME Macro-F1 (T18_E1_pame_ci)", M["PAME"]["obs"].mean(), ci_.at[T.name, "macro_f1"], 2e-6)
        chk("PAME CI low (T18_E1_pame_ci)", lo, ci_.at[T.name, "ci_lo_rerun"], 2e-6)
        chk("PAME CI high (T18_E1_pame_ci)", hi, ci_.at[T.name, "ci_hi_rerun"], 2e-6)
        e14 = pd.read_csv(TAB / "T18_E14_anchor_labels.csv")
        e14 = e14[(e14.target == T.name) & (e14.N == N_L)]
        if "PAME-L" in M and len(e14) and not np.isnan(e14.mf1_mean.iloc[0]):
            chk("E14 N=50 PAME-L Macro-F1", M["PAME-L"]["obs"].mean(), e14.mf1_mean.iloc[0], 2e-6)
            chk("E14 N=50 anchor mean", M["PAME-L"]["anchor"].mean(), e14.anchor_mean.iloc[0], 2e-6)
    return out


# ================================================================================================ report
def f3(x, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def fp(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


NAMES = {"PAME": "PAME (label-free)", "PAME-L": "PAME-L (N = 50)", "SS:EN@pibar": "English + Steps 1,3",
         "A1": "A1 (prior-free naive + Step 3)", "A6": "A6 (PAME score, quota at pibar)",
         "NAIVE@0.5": "naive ensemble at 0.5", "SS:EN@0.5": "English at 0.5", "SS:TR@0.5": "TR zero-shot",
         "DEVSEL+S13": "dev-selected source + Steps 1,3", "MAJ@0.5": "majority vote at 0.5",
         "EN+S1-L": "English + Step 1 (same 50 labels)", "A6-L": "PAME quota at pi_hat (same labels)",
         "NAIVEQ-L": "naive-ensemble quota at pi_hat (same labels)",
         "A1Q-L": "A1-score quota at pi_hat (same labels; descriptive)"}


def nm(k):
    if k in NAMES:
        return NAMES[k]
    if k.startswith("SS:"):
        s, an = k[3:].split("@")
        return {"0.5": f"{s} at 0.5", "pibar": f"{s} + Steps 1,3", "own": f"{s} + Steps 1,3 (own rate)"}[an]
    return k


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_report(TT, MS, A1, S2, P2r, R3, S3, M4, C4, A5, L6, Z6, W, A7, A7p, CH, B, store):
    L = ["# Robustness analyses R4-A1 ... R4-A7 (auto-generated by src/analyses_robustness.py)\n",
         f"CPU only, saved predictions only. Bootstrap B = {B} item resamples everywhere a CI or p-value is given; "
         f"run time {time.time() - T0:.0f} s. Seeds fixed (master seed {RNG_SEED}). src/pame.py, "
         "src/pame_supplementary.py and src/pame_external.py are imported, not modified; no existing table is changed. "
         "Every number below is read from the T21_*.csv files written in the same run.\n",
         "## Conventions\n",
         "- Targets. Four study targets KO, JA, FI, HU (sources: the other five study languages); five external "
         "languages AR, DA, GR (OffensEval 2020) and DE, PL (sealed set) (sources: all six study languages). "
         "'Nine targets' = these nine. EN and TR (also sources) appear only in A6, A7 and the eleven-target block.",
         "- Macro-F1 of a method on a target = mean over the three seeds. Item bootstrap: the resample stream of the "
         "existing analysis of that target (pame_supplementary.Boot for study targets, pame_external.rng_for for external "
         "targets), so recomputed rows reproduce the stored CIs exactly (check table at the end). Step 3 is re-run "
         "inside every replicate (plug-in k* recomputed; quotas keep k). Means over targets: stratified bootstrap "
         "(independent resamples per target, replicate-wise mean). Paired Δ use the same resamples and the common "
         "seeds; p = two-sided bootstrap sign test (count + 1)/(B + 1).",
         f"- English + Steps 1,3 = the English source calibrated on the development sets of the other study languages "
         f"(Step 1) with the plug-in rule at the matched anchor pibar (the anchor PAME uses on that target; 0.4273 "
         f"externally). It is the dev-selected single source on all nine targets.",
         f"- PAME-L = PAME with the anchor taken from N = {N_L} labelled target items (E14); 20 draws x 3 seeds, the "
         "draws of T18_E14 (study targets: development items) and of T19/T20 label-budget sections (external: the "
         "500-item pool). HU has 40 development items, so PAME-L N = 50 is not defined there. Unless stated otherwise, "
         "PAME-L inference is **conditional on the drawn label sets** (each replicate averages the 20 draws of a seed, "
         "each draw's anchor fixed); A5 gives the unconditional view.\n"]

    # ---------------- A1
    q = A1[~A1.replica_file.str.startswith("SUMMARY")]
    s15 = A1[A1.replica_file == "SUMMARY: all 15 ext2 replicas"].iloc[0]
    s14 = A1[A1.replica_file == "SUMMARY: 14 ext2 replicas without EN s123"].iloc[0]
    en = q[(q.source == "EN") & (q.seed == 123)]
    L += ["## R4-A1. Model identity of the re-trained replicas (T21_A1_model_identity.csv)\n",
          "Development predictions written by the re-trained replicas (the DE/PL re-runs wrote their own development "
          "predictions for all 15 retrained models; the AR/DA/GR re-runs only for English seed 123) compared item by "
          "item with the study development predictions (all six development sets, 4,836 items per model). "
          "Probabilities are stored with six decimals, so |Δp| ≤ 1e-6 is identity at storage precision.\n",
          "| source | seed | set | items | max abs Δp | mean abs Δp | share abs Δp ≤ 1e-6 | prediction agreement | own dev Macro-F1 study / replica |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in q.iterrows():
        L.append(f"| {r.source} | {int(r.seed)} | {r.external_set} | {int(r.n_dev_items)} | {r.max_abs_dprob:.6f} | "
                 f"{r.mean_abs_dprob:.2e} | {r.share_dprob_le_1e6:.4f} | {r.pred_agreement:.4f} | "
                 f"{r.own_dev_mf1_study:.5f} / {r.own_dev_mf1_replica:.5f} |")
    L += ["",
          f"Over the 14 DE/PL replicas other than English seed 123: maximum |Δp| = {s14.max_abs_dprob:.6f}, "
          f"prediction agreement = {s14.pred_agreement:.4f} ({int(s14.n_pred_disagree)} disagreements in "
          f"{int(s14.n_dev_items)} item predictions). Including English seed 123 (all 15): maximum |Δp| = "
          f"{s15.max_abs_dprob:.6f}, agreement {s15.pred_agreement:.4f}. English seed 123 is a different model "
          f"(DE/PL replica: max |Δp| = {en.iloc[0].max_abs_dprob:.4f}, agreement {en.iloc[0].pred_agreement:.4f}; "
          f"AR/DA/GR replica: max |Δp| = {en.iloc[1].max_abs_dprob:.4f}, agreement {en.iloc[1].pred_agreement:.4f}); "
          "it is substituted as disclosed. The AR/DA/GR replicas other than English seed 123 wrote no development "
          "predictions, so their identity rests on the development Macro-F1 check only.\n"]

    # ---------------- A2
    def srow(scope, k):
        r = S2[(S2.scope == scope) & (S2.method_key == k)]
        return None if not len(r) else r.iloc[0]

    def prow_(scope, a, b):
        r = P2r[(P2r.scope == scope) & (P2r.method_a == a) & (P2r.method_b == b)]
        if len(r):
            return r.iloc[0], 1
        r = P2r[(P2r.scope == scope) & (P2r.method_a == b) & (P2r.method_b == a)]
        return (r.iloc[0], -1) if len(r) else (None, 1)

    L += ["## R4-A2. Five-language and nine-target summary (T21_A2_summary.csv, T21_A2_paired.csv)\n",
          "| method | " + " | ".join(EXT) + " | five-language mean [95% CI] | " + " | ".join(AGGL) +
          " | nine-target mean [95% CI] |", "|---|" + "---|" * (len(EXT) + len(AGGL) + 2)]
    for k, _ in A2_METHODS:
        cells = []
        for t in EXT:
            r = srow(t, k); cells.append(f3(r.macro_f1) if r is not None else "—")
        r5 = srow("MEAN5", k)
        cells.append(f"**{r5.macro_f1:.3f}** [{r5.ci_lo:.3f}, {r5.ci_hi:.3f}]" if r5 is not None else "—")
        for t in AGGL:
            r = srow(t, k); cells.append(f3(r.macro_f1) if r is not None else "—")
        r9 = srow("MEAN9", k) if k != "PAME-L" else srow("MEAN8", k)
        cells.append((f"{r9.macro_f1:.3f} [{r9.ci_lo:.3f}, {r9.ci_hi:.3f}]" + (" (8 targets, no HU)"
                                                                               if k == "PAME-L" else ""))
                     if r9 is not None else "—")
        L.append(f"| {nm(k)} | " + " | ".join(cells) + " |")
    L += ["", "Paired differences (row minus column method; stratified item bootstrap, Step 3 re-run):\n",
          "| contrast | five-language Δ [95% CI] | p | nine-target Δ [95% CI] | p | four study targets Δ [95% CI] | p |",
          "|---|---|---|---|---|---|---|"]
    for a in ["PAME", "PAME-L"]:
        for b, _ in A2_METHODS:
            if b == a:
                continue
            cells = []
            for sc in ["MEAN5", "MEAN9" if a == "PAME" else "MEAN8", "MEAN4"]:
                r, sg = prow_(sc, a, b)
                if r is None:
                    cells += ["—", "—"]
                    continue
                d, lo, hi = sg * r["diff"], (sg * r.ci_lo if sg > 0 else -r.ci_hi), (sg * r.ci_hi if sg > 0 else -r.ci_lo)
                cells += [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", fp(r.p_item)]
            L.append(f"| {nm(a)} − {nm(b)} | " + " | ".join(cells) + " |")
    L += ["", "PAME-L rows: the nine-target column covers eight targets (HU excluded); the four-study-target column "
          "is not defined for PAME-L (HU). PAME-L p-values are conditional on the drawn label sets.\n"]
    r11 = {k: srow("MEAN11", k) for k in ["PAME", "A1", "NAIVE@0.5"]}
    if all(v is not None for v in r11.values()):
        pr, sg = prow_("MEAN11", "PAME", "A1"); pr2, sg2 = prow_("MEAN11", "PAME", "NAIVE@0.5")
        L += [f"Eleven targets (methods defined on every target): PAME {r11['PAME'].macro_f1:.3f} "
              f"[{r11['PAME'].ci_lo:.3f}, {r11['PAME'].ci_hi:.3f}], A1 {r11['A1'].macro_f1:.3f}, naive ensemble "
              f"{r11['NAIVE@0.5'].macro_f1:.3f}; PAME − A1 {sg * pr['diff']:+.3f} (p {fp(pr.p_item)}), PAME − naive "
              f"{sg2 * pr2['diff']:+.3f} (p {fp(pr2.p_item)}). English + Steps 1,3, English at 0.5 and TR zero-shot "
              "are not defined on their own language, so no eleven-target mean is given for them.\n"]
    # per-target PAME - EN+S13
    L += ["Per target, PAME − English + Steps 1,3: " + "; ".join(
        f"{t} {P2r[(P2r.scope == t) & (P2r.method_a == 'PAME') & (P2r.method_b == 'SS:EN@pibar')].iloc[0]['diff']:+.3f} "
        f"(p {fp(P2r[(P2r.scope == t) & (P2r.method_a == 'PAME') & (P2r.method_b == 'SS:EN@pibar')].iloc[0].p_item)})"
        for t in NINE) + ".\n"]

    # ---------------- A3
    R = R3[R3.family == "main"]
    SS = S3[S3.family == "main"].set_index("method_key")
    L += ["## R4-A3. Regret on the nine targets (T21_A3_regret.csv, T21_A3_regret_summary.csv)\n",
          "Regret = Macro-F1 of the best label-free method on that target − Macro-F1 of the method. Family (fixed "
          "before computing): PAME, A1, A6, naive ensemble at 0.5, and for every source of the target the single "
          "source at 0.5 and the single source + Steps 1,3 at the matched anchor (study targets: 4 + 2 x 5 = 14 "
          "methods; external: 4 + 2 x 6 = 16). The dev-selected single source + Steps 1,3 is the member chosen without "
          "target labels by mean development Macro-F1 on the other languages (English on all nine targets).\n",
          "| target | best label-free method | best | PAME | PAME regret (rank) | dev-selected + S1,3 regret | A1 regret | naive regret | p (best − PAME) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t in NINE:
        q = R[R.target == t].set_index("method_key")
        p_ = q.at["PAME", "p_best_minus_method"]
        L.append(f"| {t} | {nm(q.best_method.iloc[0])} | {q.best_macro_f1.iloc[0]:.3f} | {q.at['PAME', 'macro_f1']:.3f} "
                 f"| {q.at['PAME', 'regret']:.3f} ({int(q.at['PAME', 'rank'])}/{int(q.n_family.iloc[0])}) | "
                 f"{q.at['DEVSEL+S13', 'regret']:.3f} | {q.at['A1', 'regret']:.3f} | {q.at['NAIVE@0.5', 'regret']:.3f} "
                 f"| {'(PAME best)' if q.at['PAME', 'regret'] == 0 else fp(p_)} |")
    L += ["", "| method | targets | mean regret (9) [95% CI] | worst-case regret (target) | mean regret, 4 study | "
              "mean regret, 5 external | worst, 5 external | best on | regret ≤ 0.02 on | not significantly below the best on |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ["PAME", "DEVSEL+S13", "A1", "A6", "NAIVE@0.5"] + [f"SS:{x}@pibar" for x in LANGS] + \
            [f"SS:{x}@0.5" for x in LANGS]:
        if k not in SS.index:
            continue
        r = SS.loc[k]
        cil = f" [{r.mean_regret_boot_ci_lo:.3f}, {r.mean_regret_boot_ci_hi:.3f}]" if not np.isnan(
            r.get("mean_regret_boot_ci_lo", np.nan)) else ""
        L.append(f"| {nm(k)} | {int(r.n_targets)} | {r.mean_regret:.3f}{cil} | {r.worst_regret:.3f} ({r.worst_target}) | "
                 f"{f3(r.mean_regret_study4)} | {f3(r.mean_regret_ext5)} | {f3(r.worst_regret_ext5)} | "
                 f"{int(r.n_best)} | {int(r.n_regret_le_0_02)} | {int(r.n_not_sig_below_best)} |")
    rk = SS.sort_values("mean_regret")
    rk9 = rk[(rk.n_targets == len(NINE)) & (rk.index != "SS:EN@pibar")]       # = DEVSEL+S13 on all nine targets
    rkw = rk9.sort_values("worst_regret")
    L += ["", f"Lowest mean regret over the nine targets: {nm(rk9.index[0])} ({rk9.iloc[0].mean_regret:.3f}), then "
              f"{nm(rk9.index[1])} ({rk9.iloc[1].mean_regret:.3f}) and {nm(rk9.index[2])} ({rk9.iloc[2].mean_regret:.3f}). "
              f"Lowest worst-case regret: {nm(rkw.index[0])} ({rkw.iloc[0].worst_regret:.3f}), then "
              f"{nm(rkw.index[1])} ({rkw.iloc[1].worst_regret:.3f}). The regret CI is a percentile interval of the "
              "replicate-wise mean regret with the family maximum recomputed in each replicate (a maximum over noisy "
              "replicates is biased upwards, so the interval is shifted towards larger regret). Single sources other "
              "than English and Turkish are defined on eight of the nine targets (not on their own language). "
              "'Not significantly below the best' counts targets on which the method is the best or its paired "
              "difference to the observed best method has p ≥ 0.05 (the best method is selected on the test data, "
              "so this count is favourable to every method alike).\n"]
    SE = S3[S3.family == "extended"].set_index("method_key")
    L += [f"Extended family (adds every single source + Steps 1,3 at its own training rate and the majority vote): "
          f"PAME mean regret {SE.at['PAME', 'mean_regret']:.3f}, worst {SE.at['PAME', 'worst_regret']:.3f} "
          f"({SE.at['PAME', 'worst_target']}); dev-selected + Steps 1,3 mean {SE.at['DEVSEL+S13', 'mean_regret']:.3f}, "
          f"worst {SE.at['DEVSEL+S13', 'worst_regret']:.3f} ({SE.at['DEVSEL+S13', 'worst_target']}).\n"]

    # ---------------- A4
    L += ["## R4-A4. Comparators at the same label budget, secondary family (T21_A4_label_budget_*.csv)\n",
          f"N = {N_L} labelled pool items, the same 20 draws x 3 seeds for every row. English + Step 1: u = a z + b of "
          "the English source, plug-in rule with the anchor logit pi_hat (E14 rule). Quotas: the top round(pi_hat n) "
          "test items by the PAME score U, by the naive-ensemble mean posterior, or (descriptive, outside the family) "
          "by the A1 score. Secondary family: PAME-L − {English + Step 1, PAME quota, naive quota} on AR, DA, GR, DE, "
          "PL, Holm m = 15; inference conditional on the drawn label sets.\n",
          "| target | PAME-L | English + Step 1 | PAME quota at pi_hat | naive quota at pi_hat | A1 quota at pi_hat | label-free PAME | mean anchor pi_hat | true rate |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t in EXT + ["MEAN5"]:
        q = M4[M4.target == t].set_index("method_key")
        L.append(f"| {t} | " + " | ".join(f"{q.at[k, 'macro_f1']:.3f} [{q.at[k, 'ci_lo']:.3f}, {q.at[k, 'ci_hi']:.3f}]"
                                          for k in ["PAME-L", "EN+S1-L", "A6-L", "NAIVEQ-L", "A1Q-L", "PAME"]) +
                 f" | {q.at['PAME-L', 'anchor_mean']:.3f} | {q.at['PAME-L', 'true_rate']:.3f} |")
    L += ["", "| target | contrast | Δ [95% CI] | p | p Holm (m = 15) | decision |", "|---|---|---|---|---|---|"]
    for _, r in C4.iterrows():
        L.append(f"| {r.target} | PAME-L − {nm(r.contrast.split(' - ')[1])} | "
                 f"{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {fp(r.p_item)} | "
                 f"{fp(r.p_holm) if not np.isnan(r.p_holm) else '(outside family)'} | {r.decision} |")
    ties = C4[(C4.decision == "tie") & (C4.contrast == "PAME-L - EN+S1-L")].target.tolist()
    wins = C4[(C4.decision == "PAME-L higher") & (C4.contrast == "PAME-L - EN+S1-L")].target.tolist()
    loss = C4[(C4.decision == "PAME-L lower") & (C4.contrast == "PAME-L - EN+S1-L")].target.tolist()
    L += ["", f"PAME-L ties English + Step 1 (Holm p ≥ 0.05) on {', '.join(ties) or 'none'}; PAME-L is higher on "
              f"{', '.join(wins) or 'none'}; lower on {', '.join(loss) or 'none'}.\n"]

    # ---------------- A5
    L += ["## R4-A5. Unconditional view of PAME-L (T21_A5_unconditional.csv)\n",
          "Single draws: each of the 60 (seed, draw) label sets is one deployment; share of them in which PAME-L has a "
          "higher test Macro-F1 than the comparator (label-using comparators on the same draw; label-free comparators "
          "with the same seed), Wilson 95% interval. Joint bootstrap: in every replicate the items are resampled "
          "(same stream as A2) and, for each seed, ONE of the 20 label draws is chosen at random (the same draw for "
          "the label-using comparator), so the interval contains label-draw and item variability. Five-language row: "
          "single draw j of seed k averaged over the five languages; the joint bootstrap draws independently per "
          "language. The conditional columns repeat the A2/A4 inference (draw-averaged, anchors fixed) for "
          "comparison: **existing PAME-L p-values (Table 16, Table G4, T20_external2_paired.csv) are conditional on "
          "the drawn label sets.**\n",
          "| target | comparator | PAME-L wins (share of 60 single draws) [Wilson 95%] | single-draw Δ mean (2.5–97.5%) | "
          "unconditional Δ 95% CI | p (uncond.) | P(PAME-L higher), joint | conditional Δ 95% CI | p (cond.) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in A5.iterrows():
        L.append(f"| {r.target} | {nm(r.comparator)} | {r.share_PAME_L_wins:.2f} [{r.wilson95_lo:.2f}, "
                 f"{r.wilson95_hi:.2f}] | {r.single_draw_diff_mean:+.3f} ({r.single_draw_diff_p2_5:+.3f}, "
                 f"{r.single_draw_diff_p97_5:+.3f}) | [{r.joint_diff_ci_lo:+.3f}, {r.joint_diff_ci_hi:+.3f}] | "
                 f"{fp(r.joint_p)} | {r.joint_prob_PAME_L_higher:.2f} | [{r.conditional_ci_lo:+.3f}, "
                 f"{r.conditional_ci_hi:+.3f}] | {fp(r.conditional_p)} |")
    L.append("")

    # ---------------- A6
    L += ["## R4-A6. PAME-L in the prevalence stress test (T21_A6_stress_*.csv)\n",
          f"E12 protocol (pame_supplementary.run_e12): for each study target and prevalence, {PX.E12_R} label-shifted "
          "resamples of the test set of the original size (same random stream, so the PAME, A6, A1 and TR zero-shot "
          f"columns reproduce T18_E12). PAME-L: in each resample, N = {N_L} positions drawn without replacement from "
          "the stressed pool; anchor = their positive rate, with 0.5/(N + 1) when no positive is drawn (add-half; the "
          "symmetric 1 − 0.5/(N + 1) for 50 of 50 positives); plug-in rule on the whole stressed pool, scored on the "
          "whole stressed pool; the same 50 positions for the three seed models. Cells: mean Macro-F1 over resamples "
          "(seed-averaged). On the TR target the 'TR zero-shot' column is the supervised in-language TR model.\n",
          "| target | prevalence | PAME | PAME-L | A1 | TR zero-shot | A6 | ORACLE cut |", "|---|---|---|---|---|---|---|---|"]
    for _, r in W.iterrows():
        L.append(f"| {r.target} | {r.prevalence:.2f} | {r.PAME:.3f} | **{r.PAME_L:.3f}** | {r.NAIVE_PF_S3:.3f} | "
                 f"{r.TRZS_05:.3f} | {r.A6:.3f} | {r.ORACLE_cut:.3f} |")
    ag = L6[L6.target == "agg4"]
    def agv(p, mth, col="mf1_mean"):
        return ag[(np.isclose(ag.prevalence, p)) & (ag.method == mth)][col].iloc[0]
    L += ["", "Four-target mean (KO, JA, FI, HU), paired by resample, PAME-L − comparator (mean; 2.5–97.5% over "
              "resamples):\n", "| prevalence | − PAME | − A1 | − TR zero-shot | − A6 |", "|---|---|---|---|---|"]
    for p in PX.E12_PREVS:
        L.append(f"| {p:.2f} | " + " | ".join(
            f"{agv(p, f'PAME_L - {b}'):+.3f} ({agv(p, f'PAME_L - {b}', 'mf1_p2_5'):+.3f}, "
            f"{agv(p, f'PAME_L - {b}', 'mf1_p97_5'):+.3f})" for b in ["PAME", "NAIVE_PF_S3", "TRZS_05", "A6"]) + " |")
    z = Z6
    L += ["", f"Zero-positive label draws: {int(z.n_zero_pos.sum())} of {int(z.n_resamples.sum())} stressed pools "
              f"(at p = 0.05: {int(z[np.isclose(z.prevalence, 0.05)].n_zero_pos.sum())} of "
              f"{int(z[np.isclose(z.prevalence, 0.05)].n_resamples.sum())}); all-positive draws: "
              f"{int(z.n_all_pos.sum())}. Mean PAME-L anchor at p = 0.05 / 0.10 / 0.80 (four targets): "
              + " / ".join(f"{z[np.isclose(z.prevalence, p) & z.target.isin(AGGL)].anchor_mean.mean():.3f}"
                           for p in [0.05, 0.10, 0.80]) + ".\n"]
    L += ["Four-target line (prevalence: PAME-L vs PAME / A1 / TR zero-shot): " + "; ".join(
        f"{p:.2f}: {agv(p, 'PAME_L'):.3f} vs {agv(p, 'PAME'):.3f} / {agv(p, 'NAIVE_PF_S3'):.3f} / {agv(p, 'TRZS_05'):.3f}"
        for p in PX.E12_PREVS) + ".\n"]

    # ---------------- A7
    L += ["## R4-A7. Calibration-weight sensitivity of Step 1 (T21_A7_calweights*.csv)\n",
          "Eq. (2) language weights W_l replaced by size-proportional W_l = n_l / Σ n or W_l = √n_l / Σ √n "
          "(n_l = development items of calibration language l); within a language the weight stays split equally "
          "between the two classes. Everything else of PAME unchanged. The balanced refit reproduces the PAME maps "
          "(|Δa|, |Δb| < 1e-6, identical predictions). External targets are shown as a supplement.\n",
          "| target | balanced (PAME) | size-proportional | Δ [95% CI] | p | √n | Δ [95% CI] | p |",
          "|---|---|---|---|---|---|---|---|"]
    for t in AGGL + ["agg4", "EN", "TR"] + EXT + ["MEAN5"]:
        q = A7p[A7p.target == t].set_index("weights")
        if not len(q):
            continue
        L.append(f"| {t} | {q.at['size', 'balanced_macro_f1']:.3f} | {q.at['size', 'macro_f1']:.3f} | "
                 f"{q.at['size', 'diff_vs_balanced']:+.3f} [{q.at['size', 'diff_ci_lo']:+.3f}, "
                 f"{q.at['size', 'diff_ci_hi']:+.3f}] | {fp(q.at['size', 'p_item'])} | {q.at['sqrt', 'macro_f1']:.3f} | "
                 f"{q.at['sqrt', 'diff_vs_balanced']:+.3f} [{q.at['sqrt', 'diff_ci_lo']:+.3f}, "
                 f"{q.at['sqrt', 'diff_ci_hi']:+.3f}] | {fp(q.at['sqrt', 'p_item'])} |")
    L.append("")

    # ---------------- checks
    L += ["## Reproduction checks (T21_reproduction_checks.csv)\n",
          f"{len(CH)} recomputed values were compared with the stored tables (T18_E1_pame_ci, T18_E10, T18_E11, "
          "T18_E14, T19_external, T20_external2 and their label-budget sections): Macro-F1, bootstrap CI limits, "
          "anchors and per-seed predictions. All agree (tolerance 2e-6; the stored values are rounded to 6 decimals). "
          f"The E12 columns of A6 are compared with T18_E12_prevalence.csv in the verification step.\n",
          "## Inputs and hashes\n",
          f"- src/analyses_robustness.py SHA-256 {sha(Path(__file__))}",
          f"- src/pame.py {sha(Path(P2.__file__))}; src/pame_supplementary.py {sha(Path(PX.__file__))}; "
          f"src/pame_external.py {sha(Path(PE.__file__))}",
          "- dev-selected single source per target: " + ", ".join(f"{t} {TT[t].bl}" for t in NINE + ["EN", "TR"]),
          "- dev-file substitution (external analyses, as in T19/T20): " + "; ".join(
              f"{','.join(EXT1)}: {', '.join(TT['AR'].subst) or 'none'}" if i == 0 else
              f"{','.join(EXT2)}: {', '.join(TT['DE'].subst) or 'none'}" for i in range(2))]
    (TAB / "ROBUSTNESS_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
