"""External-test diagnosis analyses R5-B1 ... R5-B6 (the analysis plan). CPU only, saved predictions only.

src/pame.py, src/pame_supplementary.py, src/pame_external.py and src/analyses_robustness.py are imported, not modified (PAME
Steps 1-3, calibration, decision rules, data loading, external-model verification, the R4 target objects and their
item-resample streams). No method setting is changed; every new row is an analysis requested by the brief.

  B1  external diagnosis (AR, DA, GR, DE, PL): every source at 0.5 (predicted vs true rate, AUROC, Macro-F1 at 0.5,
      prior-matched and oracle cut, operating-point gain and share) and the E4 label-shift checks (EM, BBSE,
      KS mixture) on the external test sets; the study-target E4 rows are recomputed as a check.
  B2  mechanism of the study-target margin of PAME over the dev-selected English source + Steps 1,3: AUROC, oracle
      cut, common quota at pibar and at the true count; decomposition of the +0.038 into ranking and cut parts.
  B3  PAME-L vs few-shot fine-tuning (TR + N target items) at N = 50 (also 100, 200) on KO, JA, FI, EN: paired item
      bootstrap (conditional), joint bootstrap over label draws and items (unconditional), single-draw win shares.
  B4  prevalence stress test (E12 protocol) with the labelled items excluded from scoring; distinct-item pools where the
      class pools allow; distinct-item counts of the E12 resamples.
  B5  external data counts (official sizes, release sizes, removals by cause) from the raw parquet files, following
      prepare_offenseval2020.py / prepare_germeval_poleval.py; counts only (no text is printed or stored).
  B6  fixed anchor 0.3 on DE and PL, read from the stored anchor grid (T19/T20 *_labels.csv), recomputed as a check,
      with bootstrap intervals.

Outputs  outputs/tables/T22_*.csv, outputs/tables/EXTERNAL_DIAGNOSIS_REPORT.md (no existing table is touched).
Usage    (from the repository root)  python src/analyses_external_diagnosis.py [--B 10000] [--bks 1000]
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pame as P2  # noqa: E402  (imported, not modified)
import pame_supplementary as PX  # noqa: E402  (imported, not modified)
import pame_external as PE  # noqa: E402  (imported, not modified)
import analyses_robustness as R4  # noqa: E402  (imported, not modified)
from pame import AGGL, BASE, LANGS, SEEDS, auroc, fit_bcts, holm, logit, mf1, oracle_threshold, pval  # noqa: E402
from common import OUT, ROOT  # noqa: E402

TAB = OUT / "tables"
RNG_SEED = 20261209
N_L = 50
N_DRAWS = 20
EXT1, EXT2 = ["AR", "DA", "GR"], ["DE", "PL"]
EXT = EXT1 + EXT2
STUDY = ["KO", "JA", "FI", "HU", "EN", "TR"]
B3_TARGETS = ["KO", "JA", "FI", "EN"]          # PAME-L N = 50 and few-shot N = 50 both exist (HU: 40 dev items)
B3_NS = [50, 100, 200]
MIN_SCORED = 100                               # B4 distinct-item pools: run only if >= 100 unlabelled items are scored
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def wilson(k, n, z=1.959964):
    return R4.wilson(k, n, z)


# ================================================================================================ bootstrap engine
def eval_specs(y, idx, specs):
    """Macro-F1 (or AUROC) of every spec on every resample (rows of idx). Specs of pame_external.eval_idx ('fixed',
    'plugin', 'quota', 'plugin_shift') plus ('oracle', s): best top-k cut of s on the resample labels (analysis only);
    ('pm', s): top-P cut, P = positives of the resample (prior-matched, analysis only); ('auroc', s)."""
    base = {k: v for k, v in specs.items() if v[0] in ("fixed", "plugin", "quota", "plugin_shift")}
    out = PE.eval_idx(y, idx, base) if base else {}
    m, n = idx.shape
    Y = y[idx]; P = Y.sum(1); rr = np.arange(m)
    groups = {}
    for k, v in specs.items():
        if v[0] in ("oracle", "pm", "auroc"):
            groups.setdefault(id(v[1]), []).append(k)
    for names in groups.values():
        s = specs[names[0]][1]
        Sr = s[idx]
        need_sort = any(specs[k][0] in ("oracle", "pm") for k in names)
        if need_sort:
            o = np.argsort(-Sr, axis=1, kind="stable")
            cy = np.concatenate([np.zeros((m, 1)), np.cumsum(np.take_along_axis(Y, o, 1), 1)], 1)
        for k in names:
            kind = specs[k][0]
            if kind == "oracle":
                out[k] = PE.mf1_counts(cy, np.arange(n + 1)[None, :], P[:, None], n).max(1)
            elif kind == "pm":
                out[k] = PE.mf1_counts(cy[rr, P], P, P, n)
            else:
                Rk = rankdata(Sr, axis=1)
                n1 = P.astype(float); n0 = n - n1
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[k] = ((Rk * Y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def boot_specs(T, specs, B, chunk=1000):
    """All specs on the same B item resamples of target T (the target's existing resample stream, R4.Tgt.item_rng)."""
    y = T.y
    ident = {k: v[0] for k, v in eval_specs(y, np.arange(T.n)[None, :], specs).items()}
    out = {k: np.empty(B) for k in specs}
    for c, st in enumerate(range(0, B, chunk)):
        mm = min(chunk, B - st)
        idx = T.item_rng(c).integers(0, T.n, (mm, T.n))
        for k, v in eval_specs(y, idx, specs).items():
            out[k][st:st + mm] = v
    return ident, out


def direct_value(y, sp):
    """Value of a spec on the full test set computed with the pame functions (engine identity check)."""
    kind = sp[0]
    if kind == "fixed":
        return mf1(y, sp[1])
    if kind == "plugin":
        return mf1(y, P2.plugin_decision(sp[1])[0])
    if kind == "quota":
        o = np.argsort(-sp[1], kind="stable"); pr = np.zeros(len(y), int); pr[o[:sp[2]]] = 1
        return mf1(y, pr)
    if kind == "plugin_shift":
        return mf1(y, P2.plugin_decision(expit(sp[1] + sp[2]))[0])
    if kind == "oracle":
        return mf1(y, oracle_threshold(y, sp[1]))
    if kind == "pm":
        o = np.argsort(-sp[1], kind="stable"); pr = np.zeros(len(y), int); pr[o[:int(y.sum())]] = 1
        return mf1(y, pr)
    return auroc(y, sp[1])


def check_ident(T, specs, ident, tol=1e-12):
    for k, sp in specs.items():
        d = direct_value(T.y, sp)
        assert abs(ident[k] - d) < tol, (T.name, k, ident[k], d)


# ================================================================================================ B1 worker
def _ext_worker(T, B):
    """External target: every source at 0.5 / oracle / prior-matched; PAME, oracle and prior-matched cut of U,
    English + Steps 1,3, A6, and PAME with the fixed anchor 0.3 (B6)."""
    assert T.bl == "EN", T.bl
    specs = {}
    for i, sd in enumerate(SEEDS):
        R = T.seed[sd]
        for s in LANGS:
            p = R["p"][s]
            specs[f"S|{s}|{sd}|05"] = ("fixed", (p >= 0.5).astype(int))
            specs[f"S|{s}|{sd}|or"] = ("oracle", p)
            specs[f"S|{s}|{sd}|pm"] = ("pm", p)
        pr = T.ref["PAME"]["runs"][i]
        assert pr["seed"] == sd
        U = pr["score"]
        specs[f"PAME|{sd}"] = pr["rerun"]
        specs[f"U|{sd}|or"] = ("oracle", U)
        specs[f"U|{sd}|pm"] = ("pm", U)
        eb = T.ref["best-LF+S13"]["runs"][i]
        assert eb["seed"] == sd
        specs[f"ENS13|{sd}"] = eb["rerun"]
        specs[f"A6|{sd}"] = T.ref["A6"]["runs"][i]["rerun"]
        specs[f"A03|{sd}"] = ("plugin", expit(U + float(logit(0.3))))
    ident, out = boot_specs(T, specs, B)
    check_ident(T, specs, ident)
    for i, sd in enumerate(SEEDS):                       # stored decisions reproduced
        assert abs(ident[f"PAME|{sd}"] - mf1(T.y, T.ref["PAME"]["runs"][i]["pred"])) < 1e-12
        assert abs(ident[f"ENS13|{sd}"] - mf1(T.y, T.ref["best-LF+S13"]["runs"][i]["pred"])) < 1e-12
    return ident, out


# ================================================================================================ B2 / B3 worker
def _study_worker(T, fs, anchors, B):
    """Study target: PAME, A6, oracle / prior-matched cut and AUROC of U; English source at 0.5, + Steps 1,3, quota at
    pibar, oracle / prior-matched cut and AUROC; PAME-L (N in B3_NS, E14 draws) and few-shot runs (fixed predictions)."""
    specs, meta = {}, {}
    n, pb = T.n, T.pibar
    cpb = float(logit(pb)); kq = int(np.floor(pb * n + 0.5))
    for sd in SEEDS:
        R = T.seed[sd]
        u = {s: R["ab"][s][0] * logit(R["p"][s]) + R["ab"][s][1] for s in T.S}
        U = np.mean([u[s] for s in T.S], axis=0)
        q = expit(U + cpb)
        specs[f"PAME|{sd}"] = ("plugin", q)
        specs[f"A6|{sd}"] = ("quota", q, kq)
        specs[f"U|{sd}|or"] = ("oracle", U)
        specs[f"U|{sd}|pm"] = ("pm", U)
        specs[f"U|{sd}|auc"] = ("auroc", U)
        if "EN" in T.S:
            uE = u["EN"]; qE = expit(uE + cpb)
            specs[f"ENS13|{sd}"] = ("plugin", qE)
            specs[f"ENQ|{sd}"] = ("quota", qE, kq)
            specs[f"EN|{sd}|or"] = ("oracle", uE)
            specs[f"EN|{sd}|pm"] = ("pm", uE)
            specs[f"EN|{sd}|auc"] = ("auroc", uE)
            specs[f"EN05|{sd}"] = ("fixed", (R["p"]["EN"] >= 0.5).astype(int))
        for N, A in anchors.items():
            for j, pih in enumerate(A[sd]):
                c = float(logit(pih))
                assert len(np.unique(expit(U + c))) == len(np.unique(U)), "sigmoid ties; plugin_shift inexact"
                specs[f"PL{N}|{sd}|{j}"] = ("plugin_shift", U, c)
    for N, runs in fs.items():
        for r in runs:
            specs[f"FS{N}|{r['seed']}|{r['draw']}"] = ("fixed", np.asarray(r["pred"], int))
    ident, out = boot_specs(T, specs, B)
    check_ident(T, specs, ident)
    return ident, out


# ================================================================================================ E4 (label-shift checks)
def e4_one(zd, yd, pdev05, zt, pit, rng, bks):
    """E4 of pame_supplementary.main for one (source model, test set): EM prior on own-dev-calibrated scores, own-dev
    TPR/FPR at 0.5 (for BBSE), KS distance to the label-shift mixture of the own-dev class-conditional scores, KS
    p-value from bks pseudo-targets (same arithmetic and random-number order as pame_supplementary)."""
    a_, b_ = fit_bcts([zd], [yd])
    tpr, fpr = pdev05[yd == 1].mean(), pdev05[yd == 0].mean()
    x1, x0 = np.sort(zd[yd == 1]), np.sort(zd[yd == 0])
    em, hit = PX.em_prior_bounded(a_ * zt + b_)
    ks = PX.ks_mix(zt, x1, x0, pit)
    n1, n0, nt = len(x1), len(x0), len(zt)
    cnt = 0
    for _ in range(bks):
        lab = rng.random(nt) < pit
        xt = np.where(lab, x1[rng.integers(0, n1, nt)], x0[rng.integers(0, n0, nt)])
        cnt += PX.ks_mix(xt, x1[rng.integers(0, n1, n1)], x0[rng.integers(0, n0, n0)], pit) >= ks
    return dict(a_own=a_, b_own=b_, em_prior=em, em_hit_bound=hit, own_dev_tpr=tpr, own_dev_fpr=fpr, ks=ks,
                ks_p=(cnt + 1) / (bks + 1))


def _e4_worker(jobs, bks):
    rows = []
    for jb in jobs:
        rng = np.random.default_rng(jb["rng"])
        r = e4_one(jb["zd"], jb["yd"], jb["pdev05"], jb["zt"], jb["pit"], rng, bks)
        rate = float((jb["pt"] >= 0.5).mean())
        bb = (rate - r["own_dev_fpr"]) / (r["own_dev_tpr"] - r["own_dev_fpr"]) \
            if r["own_dev_tpr"] != r["own_dev_fpr"] else np.nan
        rows.append(dict(set=jb["set"], source=jb["s"], target=jb["t"], seed=jb["sd"], control=jb["s"] == jb["t"],
                         true_rate=jb["pit"], a_own=r["a_own"], b_own=r["b_own"], em_prior=r["em_prior"],
                         em_hit_bound=r["em_hit_bound"], em_abs_err=abs(r["em_prior"] - jb["pit"]),
                         own_dev_tpr=r["own_dev_tpr"], own_dev_fpr=r["own_dev_fpr"], pred_rate_05=rate, bbse=bb,
                         bbse_in_01=bool(0 <= bb <= 1) if not np.isnan(bb) else False,
                         bbse_abs_err=abs(bb - jb["pit"]), ks=r["ks"], ks_p=r["ks_p"]))
    return rows


def e4_jobs(store_study, ext_sets):
    """Study jobs reproduce T18_E4_labelshift_seed (same random streams); external jobs use the external store of their
    set (substituted dev predictions where the external analysis substituted them) and new streams."""
    jobs = []
    for s in LANGS:
        for sd in SEEDS:
            r = store_study.run(s, sd)
            zd, yd = logit(r.dev_prob[s]), store_study.dev_y[s]
            for t in LANGS:
                jobs.append(dict(set="study", s=s, t=t, sd=sd, zd=zd, yd=yd, pdev05=(r.dev_prob[s] >= 0.5),
                                 zt=logit(r.test_prob[t]), pt=r.test_prob[t], pit=store_study.test_y[t].mean(),
                                 rng=[RNG_SEED, 4, LANGS.index(s), LANGS.index(t), sd]))
    for name, (TT, st) in ext_sets.items():
        for s in LANGS:
            for sd in SEEDS:
                r = st.run(s, sd)
                zd, yd = logit(r.dev_prob[s]), st.dev_y[s]
                for t, T in TT.items():
                    p = T.seed[sd]["p"][s]
                    jobs.append(dict(set=name, s=s, t=t, sd=sd, zd=zd, yd=yd, pdev05=(r.dev_prob[s] >= 0.5),
                                     zt=logit(p), pt=p, pit=float(T.y.mean()),
                                     rng=[RNG_SEED, 4, LANGS.index(s), 10 + PE.RNG_IDX[t], sd]))
    return jobs


# ================================================================================================ B1 assembly
def b1_tables(TE, EO, ER, S2):
    """Per (external target, source): seed means and bootstrap CIs; MEAN5 rows (stratified bootstrap)."""
    rows, vec = [], {}
    for t in EXT:
        T, ob, rp = TE[t], EO[t], ER[t]
        y = T.y
        orc = {}
        for s in LANGS:
            orc[s] = np.mean([ob[f"S|{s}|{sd}|or"] for sd in SEEDS])
        ceil = max(orc.values()); ceil_src = max(orc, key=orc.get)
        for s in LANGS + ["PAME(U)", "EN+S13"]:
            if s in LANGS:
                f05 = [ob[f"S|{s}|{sd}|05"] for sd in SEEDS]
                r05 = np.mean([rp[f"S|{s}|{sd}|05"] for sd in SEEDS], 0)
                fo = [ob[f"S|{s}|{sd}|or"] for sd in SEEDS]; ro = np.mean([rp[f"S|{s}|{sd}|or"] for sd in SEEDS], 0)
                fpm = [ob[f"S|{s}|{sd}|pm"] for sd in SEEDS]
                rates = [float((T.seed[sd]["p"][s] >= 0.5).mean()) for sd in SEEDS]
                au = [auroc(y, T.seed[sd]["p"][s]) for sd in SEEDS]
                kind = "single source at 0.5"
            elif s == "PAME(U)":
                f05 = [ob[f"PAME|{sd}"] for sd in SEEDS]; r05 = np.mean([rp[f"PAME|{sd}"] for sd in SEEDS], 0)
                fo = [ob[f"U|{sd}|or"] for sd in SEEDS]; ro = np.mean([rp[f"U|{sd}|or"] for sd in SEEDS], 0)
                fpm = [ob[f"U|{sd}|pm"] for sd in SEEDS]
                rates = [float(r["pred"].mean()) for r in T.ref["PAME"]["runs"]]
                au = [auroc(y, r["score"]) for r in T.ref["PAME"]["runs"]]
                kind = "PAME: pooled score U with the anchor pibar (plug-in) instead of 0.5"
            else:
                f05 = [ob[f"ENS13|{sd}"] for sd in SEEDS]; r05 = np.mean([rp[f"ENS13|{sd}"] for sd in SEEDS], 0)
                fo = [ob[f"S|EN|{sd}|or"] for sd in SEEDS]; ro = np.mean([rp[f"S|EN|{sd}|or"] for sd in SEEDS], 0)
                fpm = [ob[f"S|EN|{sd}|pm"] for sd in SEEDS]
                rates = [float(r["pred"].mean()) for r in T.ref["best-LF+S13"]["runs"]]
                au = [auroc(y, T.seed[sd]["p"]["EN"]) for sd in SEEDS]
                kind = "English + Steps 1,3 (anchor pibar) instead of 0.5"
            gain = ro - r05
            m05, mo = float(np.mean(f05)), float(np.mean(fo))
            vec[(t, s)] = dict(r05=r05, ro=ro, gain=gain)
            rows.append(dict(target=t, source=s, decision=kind, n=T.n, true_rate=float(y.mean()),
                             pred_rate=float(np.mean(rates)), displacement=float(np.mean(rates) - y.mean()),
                             direction=("over" if np.mean(rates) - y.mean() > 0.05 else
                                        "under" if np.mean(rates) - y.mean() < -0.05 else "within 0.05"),
                             auroc=float(np.mean(au)), mf1_decision=m05, mf1_decision_ci_lo=ci(r05)[0],
                             mf1_decision_ci_hi=ci(r05)[1], mf1_prior_matched=float(np.mean(fpm)), mf1_oracle=mo,
                             mf1_oracle_ci_lo=ci(ro)[0], mf1_oracle_ci_hi=ci(ro)[1], op_gain=mo - m05,
                             op_gain_ci_lo=ci(gain)[0], op_gain_ci_hi=ci(gain)[1], op_gain_p=pval(gain),
                             best_source_oracle=ceil, best_source_oracle_source=ceil_src,
                             op_share_of_gap_to_best_source_oracle=((mo - m05) / (ceil - m05))
                             if (s in LANGS and ceil > m05) else np.nan,
                             per_seed_rate=";".join(f"{sd}:{x:.4f}" for sd, x in zip(SEEDS, rates)),
                             per_seed_mf1=";".join(f"{sd}:{x:.4f}" for sd, x in zip(SEEDS, f05))))
    D = pd.DataFrame(rows)
    for s in LANGS + ["PAME(U)", "EN+S13"]:
        q = D[D.source == s]
        r05 = np.mean([vec[(t, s)]["r05"] for t in EXT], 0); ro = np.mean([vec[(t, s)]["ro"] for t in EXT], 0)
        g = ro - r05
        rows.append(dict(target="MEAN5", source=s, decision=q.decision.iloc[0], n=np.nan,
                         true_rate=q.true_rate.mean(), pred_rate=q.pred_rate.mean(),
                         displacement=q.displacement.mean(), direction="", auroc=q.auroc.mean(),
                         mf1_decision=q.mf1_decision.mean(), mf1_decision_ci_lo=ci(r05)[0],
                         mf1_decision_ci_hi=ci(r05)[1], mf1_prior_matched=q.mf1_prior_matched.mean(),
                         mf1_oracle=q.mf1_oracle.mean(), mf1_oracle_ci_lo=ci(ro)[0], mf1_oracle_ci_hi=ci(ro)[1],
                         op_gain=q.op_gain.mean(), op_gain_ci_lo=ci(g)[0], op_gain_ci_hi=ci(g)[1], op_gain_p=pval(g),
                         best_source_oracle=q.best_source_oracle.mean(), best_source_oracle_source="",
                         op_share_of_gap_to_best_source_oracle=(q.op_share_of_gap_to_best_source_oracle.mean()
                                                                if s in LANGS else np.nan),
                         mean_abs_displacement=q.displacement.abs().mean()))
    return pd.DataFrame(rows)


def b1_study_reference(TS, store, S2):
    """Same definitions on the study targets (no bootstrap): TR (and every source) at 0.5, prior-matched and oracle
    cut; share of the loss against the in-language reference (S2_threshold_diagnosis.csv definition, reproduced) and
    share of the gap to the best-source oracle (the definition used externally)."""
    rows = []
    for t in STUDY:
        T = TS[t]; y = T.y
        cand = {}
        for s in T.S:
            f05 = [mf1(y, (T.seed[sd]["p"][s] >= 0.5).astype(int)) for sd in SEEDS]
            fo = [mf1(y, oracle_threshold(y, T.seed[sd]["p"][s])) for sd in SEEDS]
            o = [np.argsort(-T.seed[sd]["p"][s], kind="stable") for sd in SEEDS]
            fpm = []
            for oo in o:
                pr = np.zeros(T.n, int); pr[oo[:int(y.sum())]] = 1; fpm.append(mf1(y, pr))
            rates = [float((T.seed[sd]["p"][s] >= 0.5).mean()) for sd in SEEDS]
            au = [auroc(y, T.seed[sd]["p"][s]) for sd in SEEDS]
            cand[s] = dict(f05=np.mean(f05), fo=np.mean(fo), fpm=np.mean(fpm), rate=np.mean(rates), au=np.mean(au))
        ceil = max(v["fo"] for v in cand.values()); cs = max(cand, key=lambda k: cand[k]["fo"])
        s2 = S2[(S2.model == "XLM-R-base (TR-trained)") & (S2.target == t)]
        inl = float(s2.inlang_mf1.iloc[0]) if len(s2) else np.nan
        for s, v in cand.items():
            rows.append(dict(target=t, source=s, true_rate=float(y.mean()), pred_rate=v["rate"],
                             displacement=v["rate"] - y.mean(),
                             direction=("over" if v["rate"] - y.mean() > 0.05 else
                                        "under" if v["rate"] - y.mean() < -0.05 else "within 0.05"),
                             auroc=v["au"], mf1_05=v["f05"], mf1_prior_matched=v["fpm"], mf1_oracle=v["fo"],
                             op_gain=v["fo"] - v["f05"], best_source_oracle=ceil, best_source_oracle_source=cs,
                             op_share_of_gap_to_best_source_oracle=(v["fo"] - v["f05"]) / (ceil - v["f05"])
                             if ceil > v["f05"] else np.nan,
                             inlang_mf1_S2=inl if s == "TR" else np.nan,
                             op_share_of_loss_vs_inlang=((v["fo"] - v["f05"]) / (inl - v["f05"])) if s == "TR" else np.nan))
    return pd.DataFrame(rows)


def e4_summary(E):
    rows = []
    for (st, t), q in E[~E.control].groupby(["set", "target"], sort=False):
        rows.append(dict(set=st, target=t, n_tests=len(q), true_rate=q.true_rate.iloc[0],
                         em_mae=q.em_abs_err.mean(), em_bound_hits=int(q.em_hit_bound.sum()),
                         bbse_mae=q.bbse_abs_err.mean(), bbse_outside_01=int((~q.bbse_in_01.astype(bool)).sum()),
                         ks_mean=q.ks.mean(), ks_n_p_lt_05=int((q.ks_p < 0.05).sum()),
                         n_rate_over_005=int(((q.pred_rate_05 - q.true_rate) > 0.05).sum()),
                         n_rate_under_005=int(((q.pred_rate_05 - q.true_rate) < -0.05).sum())))
    S = pd.DataFrame(rows)
    out = []
    for lab, sel in [("study cross-lingual (t != s), recomputed", S.set == "study"),
                     ("five external languages", S.set != "study")]:
        q = S[sel]
        ee = E[(~E.control) & ((E.set == "study") if lab.startswith("study") else (E.set != "study"))]
        out.append(dict(set=lab, target="ALL", n_tests=int(q.n_tests.sum()), true_rate=np.nan,
                        em_mae=ee.em_abs_err.mean(), em_bound_hits=int(q.em_bound_hits.sum()),
                        bbse_mae=ee.bbse_abs_err.mean(), bbse_outside_01=int(q.bbse_outside_01.sum()),
                        ks_mean=ee.ks.mean(), ks_n_p_lt_05=int(q.ks_n_p_lt_05.sum()),
                        n_rate_over_005=int(q.n_rate_over_005.sum()), n_rate_under_005=int(q.n_rate_under_005.sum())))
    ctl = E[E.control & (E.set == "study")]
    out.append(dict(set="study in-language controls (t = s), recomputed", target="ALL", n_tests=len(ctl),
                    em_mae=ctl.em_abs_err.mean(), em_bound_hits=int(ctl.em_hit_bound.sum()),
                    bbse_mae=ctl.bbse_abs_err.mean(), bbse_outside_01=int((~ctl.bbse_in_01.astype(bool)).sum()),
                    ks_mean=ctl.ks.mean(), ks_n_p_lt_05=int((ctl.ks_p < 0.05).sum())))
    return pd.concat([S, pd.DataFrame(out)], ignore_index=True)


def e4_by_source(E):
    rows = []
    for (s, t), q in E[(E.set != "study")].groupby(["source", "target"], sort=False):
        rows.append(dict(source=s, target=t, true_rate=q.true_rate.iloc[0], pred_rate_05=q.pred_rate_05.mean(),
                         em_prior=q.em_prior.mean(), em_bound_hits=int(q.em_hit_bound.sum()), bbse=q.bbse.mean(),
                         bbse_outside_01=int((~q.bbse_in_01.astype(bool)).sum()), ks=q.ks.mean(),
                         ks_p_max=q.ks_p.max(), ks_n_p_lt_05=int((q.ks_p < 0.05).sum()), n_seeds=len(q)))
    return pd.DataFrame(rows)


# ================================================================================================ B2 / B3 assembly
def sm(ob, rp, fmt):
    """Seed mean of observed values and of replicate vectors for keys fmt.format(sd=...)."""
    o = float(np.mean([ob[fmt.format(sd=sd)] for sd in SEEDS]))
    r = np.mean([rp[fmt.format(sd=sd)] for sd in SEEDS], 0)
    return o, r


B2_KEYS = [("PAME", "PAME|{sd}", "PAME (U, plug-in at pibar)"),
           ("ENS13", "ENS13|{sd}", "English + Steps 1,3 (plug-in at pibar)"),
           ("A6", "A6|{sd}", "U, quota top round(pibar n)"),
           ("ENQ", "ENQ|{sd}", "English, quota top round(pibar n)"),
           ("U_PM", "U|{sd}|pm", "U, prior-matched cut (true count; analysis only)"),
           ("EN_PM", "EN|{sd}|pm", "English, prior-matched cut (analysis only)"),
           ("U_ORACLE", "U|{sd}|or", "U, oracle cut (analysis only)"),
           ("EN_ORACLE", "EN|{sd}|or", "English, oracle cut (analysis only)"),
           ("EN05", "EN05|{sd}", "English at 0.5"),
           ("U_AUROC", "U|{sd}|auc", "AUROC of U"),
           ("EN_AUROC", "EN|{sd}|auc", "AUROC of the English source")]
B2_CONTRASTS = [("total: PAME - English + Steps 1,3", "PAME", "ENS13", None),
                ("ranking at the oracle cut: U oracle - English oracle", "U_ORACLE", "EN_ORACLE", None),
                ("cut part (oracle): total - ranking at the oracle cut", None, None, "oracle"),
                ("ranking at the common quota pibar: U quota - English quota", "A6", "ENQ", None),
                ("cut part (quota pibar): total - ranking at the common quota", None, None, "quota"),
                ("ranking at the true count: U prior-matched - English prior-matched", "U_PM", "EN_PM", None),
                ("cut part (true count): total - ranking at the true count", None, None, "pm"),
                ("plug-in vs quota on U: PAME - U quota", "PAME", "A6", None),
                ("plug-in vs quota on English: English + Steps 1,3 - English quota", "ENS13", "ENQ", None),
                ("cut loss of U: U oracle - PAME", "U_ORACLE", "PAME", None),
                ("cut loss of English: English oracle - English + Steps 1,3", "EN_ORACLE", "ENS13", None),
                ("AUROC: U - English", "U_AUROC", "EN_AUROC", None)]


def b2_tables(SO, SR, TS):
    tg4 = AGGL
    V = {t: {k: sm(SO[t], SR[t], f) for k, f, _ in B2_KEYS} for t in tg4}
    mrows, crows = [], []
    for scope in tg4 + ["MEAN4"]:
        tg = tg4 if scope == "MEAN4" else [scope]
        for k, _, lab in B2_KEYS:
            o = float(np.mean([V[t][k][0] for t in tg])); r = np.mean([V[t][k][1] for t in tg], 0)
            mrows.append(dict(target=scope, key=k, method=lab, value=o, ci_lo=ci(r)[0], ci_hi=ci(r)[1],
                              metric="AUROC" if "AUROC" in k else "Macro-F1",
                              true_rate=float(np.mean([TS[t].y.mean() for t in tg])),
                              pibar=float(np.mean([TS[t].pibar for t in tg]))))
        tot_o = float(np.mean([V[t]["PAME"][0] - V[t]["ENS13"][0] for t in tg]))
        tot_r = np.mean([V[t]["PAME"][1] - V[t]["ENS13"][1] for t in tg], 0)
        rk = {}
        for lab, a, b, part in B2_CONTRASTS:
            if part is None:
                o = float(np.mean([V[t][a][0] - V[t][b][0] for t in tg]))
                d = np.mean([V[t][a][1] - V[t][b][1] for t in tg], 0)
                if a in ("U_ORACLE", "A6", "U_PM") and b in ("EN_ORACLE", "ENQ", "EN_PM"):
                    rk[{"U_ORACLE": "oracle", "A6": "quota", "U_PM": "pm"}[a]] = (o, d)
            else:
                o = tot_o - rk[part][0]; d = tot_r - rk[part][1]
            crows.append(dict(target=scope, contrast=lab, diff=o, ci_lo=ci(d)[0], ci_hi=ci(d)[1], p_item=pval(d),
                              share_of_total=(o / tot_o) if not lab.startswith(("plug-in", "cut loss", "AUROC"))
                              else np.nan))
    return pd.DataFrame(mrows), pd.DataFrame(crows)


def b3_tables(SO, SR, TS, FS, ANC, B):
    mrows, prows = [], []
    PLv, FSv = {}, {}
    for t in B3_TARGETS:
        ob, rp = SO[t], SR[t]
        for N in B3_NS:
            if N not in ANC[t] or (t, N) not in FS:
                continue
            D = np.stack([np.vstack([rp[f"PL{N}|{sd}|{j}"] for j in range(N_DRAWS)]) for sd in SEEDS])   # 3 x 20 x B
            od = np.array([[ob[f"PL{N}|{sd}|{j}"] for j in range(N_DRAWS)] for sd in SEEDS])
            runs = FS[(t, N)]
            fseeds = sorted({r["seed"] for r in runs})
            assert fseeds == SEEDS, (t, N, fseeds)
            Fd = [np.vstack([rp[f"FS{N}|{sd}|{r['draw']}"] for r in runs if r["seed"] == sd]) for sd in SEEDS]
            fo = [np.array([ob[f"FS{N}|{sd}|{r['draw']}"] for r in runs if r["seed"] == sd]) for sd in SEEDS]
            PLv[(t, N)] = dict(D=D, od=od, R=D.mean(1), obs=od.mean(1),
                               anchor=float(np.mean([ANC[t][N][sd] for sd in SEEDS])))
            FSv[(t, N)] = dict(Fd=Fd, fo=fo, R=np.vstack([f.mean(0) for f in Fd]),
                               obs=np.array([f.mean() for f in fo]), n_runs=len(runs))
    # joint (unconditional) replicate vectors: per replicate and seed one PAME-L draw and one few-shot draw
    JV = {}
    for (t, N), pv in PLv.items():
        fv = FSv[(t, N)]
        Bn = pv["D"].shape[2]
        rng = np.random.default_rng([RNG_SEED, 52, LANGS.index(t), N])
        jl = rng.integers(0, N_DRAWS, (Bn, len(SEEDS)))
        jf = np.column_stack([rng.integers(0, fv["Fd"][i].shape[0], Bn) for i in range(len(SEEDS))])
        ar = np.arange(Bn)
        JV[(t, N)] = (np.mean([pv["D"][i, jl[:, i], ar] for i in range(len(SEEDS))], 0),
                      np.mean([fv["Fd"][i][jf[:, i], ar] for i in range(len(SEEDS))], 0))
    scopes = [(t, [t]) for t in B3_TARGETS] + [("MEAN3 (KO, JA, FI)", ["KO", "JA", "FI"]),
                                                ("MEAN4 (KO, JA, FI, EN)", B3_TARGETS)]
    for N in B3_NS:
        for sc, tg in scopes:
            if not all((t, N) in PLv for t in tg):
                continue
            Lr = np.mean([PLv[(t, N)]["R"].mean(0) for t in tg], 0)
            Fr = np.mean([FSv[(t, N)]["R"].mean(0) for t in tg], 0)
            Lo = float(np.mean([PLv[(t, N)]["obs"].mean() for t in tg]))
            Fo = float(np.mean([FSv[(t, N)]["obs"].mean() for t in tg]))
            mrows.append(dict(target=sc, N=N, method="PAME-L", macro_f1=Lo, ci_lo=ci(Lr)[0], ci_hi=ci(Lr)[1],
                              anchor_mean=float(np.mean([PLv[(t, N)]["anchor"] for t in tg])),
                              label_source="target DEV items (20 draws x 3 seeds, E14 draws)", n_runs=60))
            mrows.append(dict(target=sc, N=N, method="few-shot (TR + N target items)", macro_f1=Fo, ci_lo=ci(Fr)[0],
                              ci_hi=ci(Fr)[1], label_source="target POOL items (3 draws x 3 seeds, own draws)",
                              n_runs=int(np.sum([FSv[(t, N)]["n_runs"] for t in tg]))))
            dc = Lr - Fr
            dj = np.mean([JV[(t, N)][0] - JV[(t, N)][1] for t in tg], 0)
            # single draws: every PAME-L draw against every few-shot run of the same seed (and target position)
            wins, ties, tot, d_single, w60 = 0, 0, 0, [], []
            for i in range(len(SEEDS)):
                Lsd = np.mean([PLv[(t, N)]["od"][i] for t in tg], 0)                     # 20 draws
                Fsd = np.mean([FSv[(t, N)]["fo"][i] for t in tg], 0) if len({len(FSv[(t, N)]["fo"][i])
                                                                             for t in tg}) == 1 else None
                if Fsd is None:
                    continue
                dd = Lsd[:, None] - Fsd[None, :]
                wins += int((dd > 0).sum()); ties += int((dd == 0).sum()); tot += dd.size; d_single += list(dd.ravel())
                w60 += list(Lsd > Fsd.mean())
            lo, hi = wilson(int(np.sum(w60)), len(w60))
            prows.append(dict(target=sc, N=N, contrast="PAME-L - few-shot", pame_l=Lo, few_shot=Fo, diff=Lo - Fo,
                              cond_ci_lo=ci(dc)[0], cond_ci_hi=ci(dc)[1], cond_p=pval(dc),
                              joint_ci_lo=ci(dj)[0], joint_ci_hi=ci(dj)[1], joint_p=pval(dj),
                              joint_prob_pame_l_higher=float((dj > 0).mean()),
                              single_pairs=tot, share_pame_l_wins_single_pairs=wins / tot if tot else np.nan,
                              share_ties_single_pairs=ties / tot if tot else np.nan,
                              single_diff_p2_5=float(np.percentile(d_single, 2.5)) if tot else np.nan,
                              single_diff_p97_5=float(np.percentile(d_single, 97.5)) if tot else np.nan,
                              share_60_draws_above_fewshot_seed_mean=float(np.mean(w60)) if w60 else np.nan,
                              wilson95_lo=lo, wilson95_hi=hi,
                              note="label sources differ: PAME-L uses target DEV labels (E14 draws), few-shot its own "
                                   "draws of target POOL items; conditional = draw-averaged per seed, anchors fixed"))
    P = pd.DataFrame(prows)
    P["p_holm_m4_cond"] = np.nan
    sel = (P.N == 50) & P.target.isin(B3_TARGETS)
    P.loc[sel, "p_holm_m4_cond"] = holm(P.loc[sel, "cond_p"].to_numpy())
    return pd.DataFrame(mrows), P, PLv, FSv


# ================================================================================================ B4 (stress test)
def ranks_of(o):
    r = np.empty_like(o)
    np.put_along_axis(r, o, np.broadcast_to(np.arange(o.shape[1]), o.shape).copy(), 1)
    return r


def pred_rows(kind, S, k=None, c=None, Y=None):
    """Prediction matrix (rows x m) of a decision rule applied to each pool row (decision on the whole pool)."""
    o = np.argsort(-S, axis=1, kind="stable")
    if kind == "plugin":
        kk = PX.plugin_k_rows(np.take_along_axis(S, o, 1))
    elif kind == "plugin_shift":
        kk = PX.plugin_k_rows(expit(np.take_along_axis(S, o, 1) + c[:, None]))
    elif kind == "quota":
        kk = np.full(S.shape[0], int(k))
    else:
        raise ValueError(kind)
    return ranks_of(o) < kk[:, None]


def score_rows(pred, Y, mask):
    tp = (pred & Y & mask).sum(1); k = (pred & mask).sum(1); P = (Y & mask).sum(1); ns = mask.sum(1)
    return PE.mf1_counts(tp, k, P, ns), k / ns


def oracle_rows(S, Y, mask):
    """Best top-k cut of S on the scored items of each row (analysis only)."""
    o = np.argsort(-S, axis=1, kind="stable")
    ys = np.take_along_axis(Y & mask, o, 1); ms = np.take_along_axis(mask, o, 1)
    z = np.zeros((S.shape[0], 1))
    tp = np.concatenate([z, np.cumsum(ys, 1)], 1); kk = np.concatenate([z, np.cumsum(ms, 1)], 1)
    P = (Y & mask).sum(1)[:, None]; ns = mask.sum(1)[:, None]
    allk = PE.mf1_counts(tp, kk, P, ns)
    j = np.argmax(allk, 1); rr = np.arange(S.shape[0])
    return allk[rr, j], kk[rr, j] / ns[:, 0]


def b4_target(T, prep):
    """E12 resamples (with replacement; same stream as pame_supplementary.run_e12 / r4 A6) and distinct-item pools.
    Variants: 'scored_all' (labelled positions scored; reproduces T21_A6), 'labelled_excluded' (every position holding
    one of the labelled items is excluded from scoring), 'distinct_pool' (pool drawn without replacement at the largest
    size the class pools allow, the 50 labelled items excluded from scoring). Decisions always use the whole pool."""
    t, y, n = T.name, T.y, T.n
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    long, cnt = [], []
    R = PX.E12_R
    for p in PX.E12_PREVS:
        pc = int(round(p * 100))
        pools = {}
        npos = int(np.floor(p * n + 0.5))
        rng = np.random.default_rng([RNG_SEED, 12, LANGS.index(t), pc])
        idx = np.concatenate([pos[rng.integers(0, len(pos), (R, npos))],
                              neg[rng.integers(0, len(neg), (R, n - npos))]], axis=1)
        idx = rng.permuted(idx, axis=1)
        rl = np.random.default_rng([RNG_SEED, 46, LANGS.index(t), pc])
        lab = np.vstack([rl.choice(n, N_L, replace=False) for _ in range(R)])
        excl = np.vstack([~np.isin(idx[r], idx[r, lab[r]]) for r in range(R)])
        pools["scored_all"] = (idx, lab, np.ones_like(excl), n)
        pools["labelled_excluded"] = (idx, lab, excl, n)
        dist = np.array([len(np.unique(idx[r])) for r in range(R)])
        dpos = np.array([len(np.unique(idx[r][y[idx[r]] == 1])) for r in range(R)])
        dneg = np.array([len(np.unique(idx[r][y[idx[r]] == 0])) for r in range(R)])
        dlab = np.array([len(np.unique(idx[r, lab[r]])) for r in range(R)])
        # distinct-item pool size
        m = n
        while m > 0 and not (int(np.floor(p * m + 0.5)) <= len(pos) and m - int(np.floor(p * m + 0.5)) <= len(neg)):
            m -= 1
        mpos = int(np.floor(p * m + 0.5))
        run_d = m - N_L >= MIN_SCORED
        if run_d:
            rd = np.random.default_rng([RNG_SEED, 53, LANGS.index(t), pc])
            didx = np.vstack([rd.permutation(np.concatenate([rd.choice(pos, mpos, replace=False),
                                                             rd.choice(neg, m - mpos, replace=False)]))
                              for _ in range(R)])
            dl = np.vstack([rd.choice(m, N_L, replace=False) for _ in range(R)])
            dmask = np.ones((R, m), bool); np.put_along_axis(dmask, dl, False, 1)
            pools["distinct_pool"] = (didx, dl, dmask, m)
        cnt.append(dict(target=t, n=n, n_pos_available=len(pos), n_neg_available=len(neg), prevalence=p,
                        n_pos_in_pool=npos, e12_distinct_items_mean=dist.mean(), e12_distinct_items_min=int(dist.min()),
                        e12_distinct_items_max=int(dist.max()), e12_distinct_share_mean=dist.mean() / n,
                        e12_distinct_pos_mean=dpos.mean(), e12_distinct_neg_mean=dneg.mean(),
                        labelled_distinct_items_mean=dlab.mean(),
                        excluded_positions_mean=float((~excl).sum(1).mean()),
                        scored_positions_mean_labelled_excluded=float(excl.sum(1).mean()),
                        scored_distinct_items_mean_labelled_excluded=float(np.mean(
                            [len(np.unique(idx[r][excl[r]])) for r in range(R)])),
                        distinct_pool_size=m, distinct_pool_pos=mpos, distinct_pool_scored=m - N_L,
                        distinct_pool_run=bool(run_d)))
        for var, (ix, lb, mask, mm) in pools.items():
            Y = y[ix].astype(bool)
            kq = int(np.floor(T.pibar * mm + 0.5))
            npl = np.take_along_axis(Y, lb, 1).sum(1)
            pih = npl / N_L
            pih = np.where(npl == 0, 0.5 / (N_L + 1), np.where(npl == N_L, 1 - 0.5 / (N_L + 1), pih))
            cvec = logit(pih)
            res = {}
            for nm in ["PAME", "PAME_L", "NAIVE_PF_S3", "TRZS_05", "A6", "ORACLE_cut"]:
                F, K = [], []
                for i, sd in enumerate(SEEDS):
                    pr = prep[sd]
                    if nm == "PAME":
                        f, r_ = score_rows(pred_rows("plugin", pr["q"][ix]), Y, mask)
                    elif nm == "PAME_L":
                        f, r_ = score_rows(pred_rows("plugin_shift", pr["U"][ix], c=cvec), Y, mask)
                    elif nm == "NAIVE_PF_S3":
                        f, r_ = score_rows(pred_rows("plugin", pr["qpf"][ix]), Y, mask)
                    elif nm == "A6":
                        f, r_ = score_rows(pred_rows("quota", pr["U"][ix], k=kq), Y, mask)
                    elif nm == "TRZS_05":
                        f, r_ = score_rows(pr["tr"][ix].astype(bool), Y, mask)
                    else:
                        f, r_ = oracle_rows(pr["U"][ix], Y, mask)
                    F.append(f); K.append(r_)
                res[nm] = (np.mean(F, 0), np.mean(K, 0))
            for nm, (f, r_) in res.items():
                long.append(dict(variant=var, target=t, n=n, pool_size=mm, prevalence=p,
                                 n_pos=int(np.floor(p * mm + 0.5)), method=nm, mf1_mean=f.mean(),
                                 mf1_p2_5=np.percentile(f, 2.5), mf1_p97_5=np.percentile(f, 97.5),
                                 rate_mean=r_.mean(), scored_mean=float(mask.sum(1).mean()), _f=f, _r=r_))
            for b in ["PAME", "NAIVE_PF_S3", "TRZS_05", "A6"]:
                d = res["PAME_L"][0] - res[b][0]
                long.append(dict(variant=var, target=t, n=n, pool_size=mm, prevalence=p,
                                 n_pos=int(np.floor(p * mm + 0.5)), method=f"PAME_L - {b}", mf1_mean=d.mean(),
                                 mf1_p2_5=np.percentile(d, 2.5), mf1_p97_5=np.percentile(d, 97.5),
                                 share_positive=float((d > 0).mean()), _f=d, _r=None))
    return long, cnt


def b4_prep(T, MSt, store):
    """Per seed: PAME q and U, A1 q, TR predictions at 0.5 (TR target: the in-language TR model), as r4 A6."""
    prep = {}
    cpb = float(logit(T.pibar))
    trp = None
    if T.name == "TR":
        trp = {r["seed"]: np.asarray(r["pred"], int)
               for r in PX.complete_runs(store, "TR", BASE, "single_source", "TR")[0]}
    for sd in SEEDS:
        R = T.seed[sd]
        u = {s: R["ab"][s][0] * logit(R["p"][s]) + R["ab"][s][1] for s in T.S}
        U = np.mean([u[s] for s in T.S], axis=0)
        Upf = np.mean([logit(R["p"][s]) - float(logit(R["eff"][s])) for s in T.S], axis=0)
        prep[sd] = dict(U=U, q=expit(U + cpb), qpf=expit(Upf + cpb),
                        tr=trp[sd] if T.name == "TR" else (R["p"]["TR"] >= 0.5).astype(int))
    return prep


def _b4_worker(T, prep):
    return b4_target(T, prep)


def b4_aggregate(long):
    out = [{k: v for k, v in r.items() if not k.startswith("_")} for r in long]
    AG = {}
    for r in long:
        if r["target"] in AGGL:
            AG.setdefault((r["variant"], r["prevalence"], r["method"]), []).append(r)
    for (var, p, nm), v in AG.items():
        if len(v) != len(AGGL):
            continue
        f = np.mean([x["_f"] for x in v], 0)
        row = dict(variant=var, target="agg4", prevalence=p, method=nm, mf1_mean=f.mean(),
                   mf1_p2_5=np.percentile(f, 2.5), mf1_p97_5=np.percentile(f, 97.5))
        if v[0]["_r"] is not None:
            row["rate_mean"] = float(np.mean([x["_r"] for x in v], 0).mean())
            row["scored_mean"] = float(np.mean([x["scored_mean"] for x in v]))
        else:
            row["share_positive"] = float((f > 0).mean())
        out.append(row)
    return pd.DataFrame(out)


# ================================================================================================ B5 (external counts)
OFFICIAL = {  # sizes published with the shared tasks (dataset papers); train for AR = train + dev of the release
    ("AR", "test"): (2000, "OffensEval 2020 (Zampieri et al., 2020), Arabic test"),
    ("AR", "train"): (8000, "OffensEval 2020 (Zampieri et al., 2020), Arabic training incl. development"),
    ("DA", "test"): (329, "OffensEval 2020 (Zampieri et al., 2020), Danish test"),
    ("DA", "train"): (2961, "OffensEval 2020 (Zampieri et al., 2020), Danish training"),
    ("GR", "test"): (1544, "OffensEval 2020 (Zampieri et al., 2020), Greek test"),
    ("GR", "train"): (8743, "OffensEval 2020 (Zampieri et al., 2020), Greek training"),
    ("DE", "test"): (3532, "GermEval 2018 (Wiegand et al., 2018), test"),
    ("DE", "train"): (5009, "GermEval 2018 (Wiegand et al., 2018), training"),
    ("PL", "test"): (1000, "PolEval 2019 Task 6 (Ptaszynski et al., 2019), test"),
    ("PL", "train"): (10041, "PolEval 2019 Task 6 (Ptaszynski et al., 2019), training"),
}


def _dup_counts(d):
    """(duplicates removed by drop_duplicates('text'), of which with a label different from the kept item)."""
    dup = d.duplicated("text", keep="first")
    first = d.groupby("text", sort=False)["label"].transform("first")
    return int(dup.sum()), int((dup & (d["label"] != first)).sum())


def b5_counts():
    """Counts only: the texts are read into memory to reproduce the cleaning, never printed or written."""
    rows = []
    ext_root = ROOT / "data" / "external"
    ev1 = pd.read_csv(ext_root / "ext_eval.csv", usecols=["id", "label", "lang", "split"], dtype={"id": str})
    ev2 = pd.read_csv(ext_root / "ext2_eval.csv", usecols=["id", "label", "lang", "split"], dtype={"id": str})
    # ---- AR, DA, GR (prepare_offenseval2020.py)
    for c, L in {"ar": "AR", "da": "DA", "gr": "GR"}.items():
        raw = {sp: pd.read_parquet(ext_root / "offenseval2020" / f"{c}_{sp}.parquet",
                                   columns=["id", "text", "subtask_a"]) for sp in ("test", "train")}
        te = raw["test"]; tr = raw["train"]
        rec = {}
        for sp, d0 in (("test", te), ("train", tr)):
            d = d0.dropna(subset=["subtask_a"]).copy()
            rec[sp] = dict(raw=len(d0), nan_label=len(d0) - len(d), nan_text_kept=int(d["text"].isna().sum()))
            d["text"] = d["text"].astype(str).str.strip(); d["label"] = d["subtask_a"].astype(int)
            rec[sp]["d"] = d
        d = rec["test"]["d"]
        rec["test"]["empty"] = int((d.text == "").sum()); d = d[d.text != ""]
        rec["test"]["dup"], rec["test"]["dup_conflict"] = _dup_counts(d); te_c = d.drop_duplicates("text")
        rec["test"]["overlap"] = 0
        d = rec["train"]["d"]; tset = set(te_c.text)
        rec["train"]["empty"] = int((d.text == "").sum()); d = d[d.text != ""]
        rec["train"]["overlap"] = int(d.text.isin(tset).sum()); d = d[~d.text.isin(tset)]
        rec["train"]["dup"], rec["train"]["dup_conflict"] = _dup_counts(d); tr_c = d.drop_duplicates("text")
        pool = tr_c.sample(n=min(500, len(tr_c)), random_state=RNG_SEED)
        for sp, fin, ids in (("test", te_c, [f"{L}_test_{i}" for i in te_c["id"].astype(str)]),
                             ("train", tr_c, [f"{L}_pool_{i}" for i in pool["id"].astype(str)])):
            e = ev1[(ev1.lang == L) & (ev1.split == ("test" if sp == "test" else "pool"))]
            rows.append(_b5_row("AR/DA/GR (prepare_offenseval2020.py)", L, sp, rec[sp], fin, pool if sp == "train" else None,
                                ids, e))
    # ---- DE, PL (prepare_germeval_poleval.py)
    specs = {"DE": ("de", "text", "binary", lambda s: (s.astype(str) == "OFFENSE").astype(int)),
             "PL": ("pl", "TEXT", "GENERAL TAG", lambda s: s.astype(int))}
    for L, (c, tcol, lcol, lab) in specs.items():
        rec, parts = {}, {}
        for sp in ("test", "train"):
            d0 = pd.read_parquet(ext_root / "fresh" / f"{c}_{sp}.parquet", columns=[tcol, lcol])
            d = d0.dropna(subset=[tcol, lcol]).copy()
            r = dict(raw=len(d0), nan_label=int(d0[lcol].isna().sum()),
                     nan_text=int(d0[tcol].isna().sum()), nan_any=len(d0) - len(d))
            d["text"] = d[tcol].astype(str).str.strip(); d["label"] = lab(d[lcol]); d["rid"] = range(len(d))
            r["empty"] = int((d.text == "").sum()); d = d[d.text != ""]
            r["dup"], r["dup_conflict"] = _dup_counts(d)
            parts[sp] = d.drop_duplicates("text"); rec[sp] = r
        te_c, tr_c = parts["test"], parts["train"]
        rec["test"]["overlap"] = 0
        ov = tr_c.text.isin(set(te_c.text)); rec["train"]["overlap"] = int(ov.sum()); tr_c = tr_c[~ov]
        pool = tr_c.sample(n=min(500, len(tr_c)), random_state=RNG_SEED)
        for sp, fin, ids in (("test", te_c, [f"{L}_test_{i}" for i in te_c["rid"]]),
                             ("train", tr_c, [f"{L}_pool_{i}" for i in pool["rid"]])):
            e = ev2[(ev2.lang == L) & (ev2.split == ("test" if sp == "test" else "pool"))]
            rows.append(_b5_row("DE/PL (prepare_germeval_poleval.py)", L, sp, rec[sp], fin, pool if sp == "train" else None,
                                ids, e))
    return pd.DataFrame(rows)


def _b5_row(setname, L, sp, r, fin, pool, ids, e):
    off, src = OFFICIAL[(L, sp)]
    out = dict(set=setname, lang=L, split=sp, official_n=off, official_source=src, release_rows=r["raw"],
               release_minus_official=r["raw"] - off,
               removed_nan=r.get("nan_any", r.get("nan_label", 0)), nan_label=r.get("nan_label", 0),
               nan_text=r.get("nan_text", np.nan), nan_text_kept_as_string=r.get("nan_text_kept", np.nan),
               removed_empty=r["empty"], removed_duplicate=r["dup"], duplicates_label_conflict=r["dup_conflict"],
               removed_test_overlap=r["overlap"], after_cleaning=len(fin),
               used_n=len(ids), used_split="test" if sp == "test" else "pool (500 sampled, seed 20261209)",
               used_pos=int(e.label.sum()), used_pos_rate=float(e.label.mean()),
               check_counts_equal_eval_file=bool(len(e) == len(ids)),
               check_ids_equal_eval_file=bool(list(e["id"]) == list(ids)))
    if pool is not None:
        out["check_pool_labels_equal"] = bool(np.array_equal(pool["label"].to_numpy(int), e["label"].to_numpy(int)))
    else:
        out["check_pool_labels_equal"] = bool(np.array_equal(fin["label"].to_numpy(int), e["label"].to_numpy(int)))
    assert out["check_counts_equal_eval_file"] and out["check_ids_equal_eval_file"] and out["check_pool_labels_equal"], out
    assert r["raw"] - out["removed_nan"] - r["empty"] - r["dup"] - r["overlap"] == len(fin), out
    return out


# ================================================================================================ B6
def b6_table(TE, EO, ER):
    lab = pd.concat([pd.read_csv(TAB / "T19_external_labels.csv"), pd.read_csv(TAB / "T20_external2_labels.csv")])
    g = lab[lab.analysis == "anchor_grid"]
    rows, chk = [], []
    for t in EXT:
        q = g[g.target == t]
        for _, r in q.iterrows():
            rows.append(dict(target=t, anchor=r["anchor"], anchor_label=r["anchor_label"], macro_f1=r["mf1_mean"],
                             pred_rate=r["pred_rate_mean"], true_rate=r["true_test_rate"], per_seed=r["per_seed_mf1"],
                             source="read from T19_external_labels.csv / T20_external2_labels.csv (anchor_grid)"))
        T = TE[t]
        for a in PE.ANCHOR_GRID + [T.pibar]:
            v = float(np.mean([mf1(T.y, P2.plugin_decision(expit(r_["score"] + float(logit(a))))[0])
                               for r_ in T.ref["PAME"]["runs"]]))
            st = q[np.isclose(q.anchor, a)].mf1_mean
            chk.append(dict(target=t, check=f"B6 anchor {a:.4f} Macro-F1 recomputed vs anchor grid", recomputed=v,
                            stored=float(st.iloc[0]), ok=bool(abs(v - float(st.iloc[0])) <= 2e-6)))
    A = pd.DataFrame(rows)
    # bootstrap of anchor 0.3 (same resamples as B1) and paired differences
    crow = []
    for sc, tg in [(t, [t]) for t in EXT] + [("MEAN2 (DE, PL)", EXT2), ("MEAN5", EXT)]:
        vals = {}
        for k in ["A03", "PAME", "ENS13"]:
            vals[k] = (float(np.mean([np.mean([EO[t][f"{k}|{sd}"] for sd in SEEDS]) for t in tg])),
                       np.mean([np.mean([ER[t][f"{k}|{sd}"] for sd in SEEDS], 0) for t in tg], 0))
        for a, b in [("A03", None), ("A03", "PAME"), ("A03", "ENS13")]:
            if b is None:
                crow.append(dict(scope=sc, contrast="PAME with fixed anchor 0.3", value=vals[a][0],
                                 ci_lo=ci(vals[a][1])[0], ci_hi=ci(vals[a][1])[1], p_item=np.nan))
            else:
                d = vals[a][1] - vals[b][1]
                crow.append(dict(scope=sc, contrast=f"anchor 0.3 - {'PAME (pibar)' if b == 'PAME' else 'English + Steps 1,3'}",
                                 value=vals[a][0] - vals[b][0], ci_lo=ci(d)[0], ci_hi=ci(d)[1], p_item=pval(d)))
    return A, pd.DataFrame(crow), chk


# ================================================================================================ checks
def checks_ext(TE, EO, ER, B):
    out = []

    def chk(t, what, mine, ref, tol=2e-6):
        if " CI " in f" {what} " and B != 10000:
            return
        out.append(dict(target=t, check=what, recomputed=mine, stored=ref, ok=bool(abs(mine - ref) <= tol)))

    for t in EXT:
        ref = pd.read_csv(TAB / ("T19_external.csv" if t in EXT1 else "T20_external2.csv"))
        ref = ref[(ref.level == "mean_over_seeds") & (ref.target == t)].set_index("row")
        ob, rp = EO[t], ER[t]
        for mine, theirs in [("S|TR|{sd}|05", "TR-ZS"), ("S|EN|{sd}|05", "best-LF-single"), ("PAME|{sd}", "PAME"),
                             ("ENS13|{sd}", "best-LF+S13"), ("A6|{sd}", "A6"), ("U|{sd}|or", "ORACLE")]:
            o, r = sm(ob, rp, mine)
            chk(t, f"{theirs} Macro-F1", o, ref.at[theirs, "macro_f1"])
            if theirs != "ORACLE":                    # stored ORACLE CI is the fixed-cut bootstrap; not comparable
                chk(t, f"{theirs} CI low", ci(r)[0], ref.at[theirs, "ci_low"])
                chk(t, f"{theirs} CI high", ci(r)[1], ref.at[theirs, "ci_high"])
        chk(t, "TR-ZS predicted positive rate", float(np.mean([(TE[t].seed[sd]["p"]["TR"] >= 0.5).mean()
                                                                for sd in SEEDS])), ref.at["TR-ZS", "pred_pos_rate"])
        chk(t, "TR-ZS AUROC", float(np.mean([auroc(TE[t].y, TE[t].seed[sd]["p"]["TR"]) for sd in SEEDS])),
            ref.at["TR-ZS", "auroc"])
        chk(t, "PAME AUROC (U)", float(np.mean([auroc(TE[t].y, r_["score"]) for r_ in TE[t].ref["PAME"]["runs"]])),
            ref.at["PAME", "auroc"])
    return out


def checks_study(TS, SO, SR, FS, PLv, FSv, B):
    out = []

    def chk(t, what, mine, ref, tol=2e-6):
        if " CI " in f" {what} " and B != 10000:
            return
        out.append(dict(target=t, check=what, recomputed=mine, stored=ref, ok=bool(abs(mine - ref) <= tol)))

    A2 = pd.read_csv(TAB / "T21_A2_summary.csv")
    E11 = pd.read_csv(TAB / "T18_E11_priorfree.csv")
    E3 = pd.read_csv(TAB / "T18_E3_comparators.csv")
    E14 = pd.read_csv(TAB / "T18_E14_anchor_labels.csv")
    E8 = pd.read_csv(TAB / "T18_E8_fewshot.csv")
    for t in AGGL:
        ob, rp = SO[t], SR[t]
        a2 = A2[A2.scope == t].set_index("method_key")
        for mine, theirs in [("PAME|{sd}", "PAME"), ("ENS13|{sd}", "SS:EN@pibar")]:
            o, r = sm(ob, rp, mine)
            chk(t, f"A2 {theirs} Macro-F1", o, a2.at[theirs, "macro_f1"])
            chk(t, f"A2 {theirs} CI low", ci(r)[0], a2.at[theirs, "ci_lo"])
            chk(t, f"A2 {theirs} CI high", ci(r)[1], a2.at[theirs, "ci_hi"])
        chk(t, "A2 AUROC of U", sm(ob, rp, "U|{sd}|auc")[0], a2.at["PAME", "auroc"])
        chk(t, "A2 AUROC of English", sm(ob, rp, "EN|{sd}|auc")[0], a2.at["SS:EN@0.5", "auroc"])
        chk(t, "A2 English at 0.5 Macro-F1", sm(ob, rp, "EN05|{sd}")[0], a2.at["SS:EN@0.5", "macro_f1"])
        chk(t, "E11 A6 Macro-F1", sm(ob, rp, "A6|{sd}")[0], E11[(E11.target == t) & (E11.row == "A6")].macro_f1.iloc[0])
        chk(t, "E3 ORACLE-thr Macro-F1", sm(ob, rp, "U|{sd}|or")[0],
            E3[(E3.target == t) & (E3.row == "ORACLE-thr")].macro_f1.iloc[0])
    for t in B3_TARGETS + ["HU"]:
        for N in B3_NS:
            e = E14[(E14.target == t) & (E14.N == N)]
            if (t, N) in PLv and len(e):
                chk(t, f"E14 N={N} PAME-L Macro-F1", float(PLv[(t, N)]["obs"].mean()), e.mf1_mean.iloc[0])
                chk(t, f"E14 N={N} anchor mean", PLv[(t, N)]["anchor"], e.anchor_mean.iloc[0])
            if (t, N) in FSv and len(e) and not np.isnan(e.fewshot_mf1.iloc[0]):
                chk(t, f"E14 N={N} few-shot Macro-F1", float(FSv[(t, N)]["obs"].mean()), e.fewshot_mf1.iloc[0])
            e8 = E8[(E8.target == t) & (E8.N == N)]
            if len(e8) and (t, N) in FS and t in SO:
                ob, rp = SO[t], SR[t]
                fo = float(np.mean([np.mean([ob[f"FS{N}|{sd}|{r['draw']}"] for r in FS[(t, N)] if r["seed"] == sd])
                                    for sd in SEEDS]))
                chk(t, f"E8 N={N} few-shot Macro-F1", fo, e8.fewshot_mf1.iloc[0])
                po, pr_ = sm(ob, rp, "PAME|{sd}")
                fr = np.mean([np.mean([rp[f"FS{N}|{sd}|{r['draw']}"] for r in FS[(t, N)] if r["seed"] == sd], 0)
                              for sd in SEEDS], 0)
                d = pr_ - fr
                chk(t, f"E8 N={N} PAME - few-shot diff (re-run)", po - fo, e8.diff_rerun.iloc[0])
                chk(t, f"E8 N={N} PAME - few-shot CI low", ci(d)[0], e8.d_lo_rerun.iloc[0])
                chk(t, f"E8 N={N} PAME - few-shot CI high", ci(d)[1], e8.d_hi_rerun.iloc[0])
    # four-target paired PAME - English + Steps 1,3 (A2 MEAN4)
    pr = pd.read_csv(TAB / "T21_A2_paired.csv")
    pr = pr[(pr.scope == "MEAN4") & (pr.method_a == "PAME") & (pr.method_b == "SS:EN@pibar")].iloc[0]
    d = np.mean([sm(SO[t], SR[t], "PAME|{sd}")[1] - sm(SO[t], SR[t], "ENS13|{sd}")[1] for t in AGGL], 0)
    o = float(np.mean([sm(SO[t], SR[t], "PAME|{sd}")[0] - sm(SO[t], SR[t], "ENS13|{sd}")[0] for t in AGGL]))
    chk("MEAN4", "A2 PAME - English + Steps 1,3 diff", o, pr["diff"])
    chk("MEAN4", "A2 PAME - English + Steps 1,3 CI low", ci(d)[0], pr.ci_lo)
    chk("MEAN4", "A2 PAME - English + Steps 1,3 CI high", ci(d)[1], pr.ci_hi)
    return out


def checks_e4(E, bks):
    ref = pd.read_csv(TAB / "T18_E4_labelshift_seed.csv")
    mine = E[E.set == "study"].merge(ref, on=["source", "target", "seed"], suffixes=("", "_ref"), validate="one_to_one")
    assert len(mine) == len(ref) == 108
    out = []
    for c in ["em_prior", "bbse", "ks", "ks_p", "pred_rate_05", "a_own", "b_own"]:
        if c == "ks_p" and bks != 1000:
            continue
        dev = float(np.nanmax(np.abs(mine[c] - mine[f"{c}_ref"])))
        out.append(dict(target="study (108 rows)", check=f"E4 {c} max abs diff vs T18_E4_labelshift_seed",
                        recomputed=dev, stored=0.0, ok=bool(dev <= 2e-6)))
    return out


def checks_b4(L4):
    ref = pd.read_csv(TAB / "T21_A6_stress_long.csv")
    mine = L4[L4.variant == "scored_all"]
    out, worst = [], 0.0
    n = 0
    for _, r in ref.iterrows():
        q = mine[(mine.target == r.target) & np.isclose(mine.prevalence, r.prevalence) & (mine.method == r.method)]
        assert len(q) == 1, (r.target, r.prevalence, r.method)
        for c in ["mf1_mean", "mf1_p2_5", "mf1_p97_5", "rate_mean", "share_positive"]:
            if c in ref.columns and not pd.isna(r[c]):
                worst = max(worst, abs(float(q[c].iloc[0]) - float(r[c]))); n += 1
    out.append(dict(target="stress test (6 targets + agg4)", check=f"B4 scored_all vs T21_A6_stress_long "
                    f"({n} values) max abs diff", recomputed=worst, stored=0.0, ok=bool(worst <= 2e-6)))
    return out


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--bks", type=int, default=1000)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    B = a.B
    store = P2.load_store(False)
    log("store loaded")
    TS = R4.study_targets(store)
    TE1, st1 = R4.external_targets(store, "ext1")
    TE2, st2 = R4.external_targets(store, "ext2")
    TE = {**TE1, **TE2}
    log("targets built; dev-selected sources:", {t: T.bl for t, T in {**TS, **TE}.items()})
    S2 = pd.read_csv(OUT / "tables" / "S2_threshold_diagnosis.csv")
    fsall, notes = PX.load_fewshot(store)
    FS = {k: v for k, v in fsall.items() if k[0] in B3_TARGETS + ["HU"] and k[1] in B3_NS}
    ANC = {}
    for t in B3_TARGETS + ["HU"]:
        nd = len(store.dev_y[t]); ANC[t] = {}
        for N in B3_NS:
            if N >= nd:
                continue
            ANC[t][N] = {}
            for sd in SEEDS:
                rng = np.random.default_rng([RNG_SEED, 8, LANGS.index(t), N, sd])      # E14 draws, same order
                ANC[t][N][sd] = [float(store.dev_y[t][rng.choice(nd, N, replace=False)].mean())
                                 for _ in range(N_DRAWS)]
        if N_L in ANC[t]:
            assert ANC[t][N_L] == TS[t].anchors, t
    # ---------------- E4 jobs (study reproduction + external)
    jobs = e4_jobs(store, {"ext1": (TE1, st1), "ext2": (TE2, st2)})
    nw = min(28, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=nw) as ex:
        fut_e4 = [ex.submit(_e4_worker, jobs[i::nw], a.bks) for i in range(nw)]
        fut_ext = {t: ex.submit(_ext_worker, TE[t], B) for t in sorted(EXT, key=lambda x: -TE[x].n)}
        fut_st = {t: ex.submit(_study_worker, TS[t], {N: FS[(t, N)] for N in B3_NS if (t, N) in FS},
                               ANC.get(t, {}) if t in B3_TARGETS else {}, B)
                  for t in ["EN", "HU", "JA", "KO", "FI"]}
        fut_b4 = {t: ex.submit(_b4_worker, TS[t], b4_prep(TS[t], None, store)) for t in STUDY}
        EO, ER = {}, {}
        for t, f in fut_ext.items():
            EO[t], ER[t] = f.result(); log(f"B1 bootstrap {t} done")
        SO, SR = {}, {}
        for t, f in fut_st.items():
            SO[t], SR[t] = f.result(); log(f"B2/B3 bootstrap {t} done")
        long4, cnt4 = [], []
        for t, f in fut_b4.items():
            l_, c_ = f.result(); long4 += l_; cnt4 += c_
        log("B4 done")
        E4rows = []
        for f in fut_e4:
            E4rows += f.result()
        log("E4 done")
    E4 = pd.DataFrame(E4rows).sort_values(["set", "source", "target", "seed"], kind="stable").reset_index(drop=True)
    checks = checks_e4(E4, a.bks)
    E4.round(6).to_csv(TAB / "T22_B1_labelshift_seed.csv", index=False)
    E4s = e4_summary(E4); E4s.round(6).to_csv(TAB / "T22_B1_labelshift_summary.csv", index=False)
    E4b = e4_by_source(E4); E4b.round(6).to_csv(TAB / "T22_B1_labelshift_by_source.csv", index=False)
    B1 = b1_tables(TE, EO, ER, S2); B1.round(6).to_csv(TAB / "T22_B1_external_sources.csv", index=False)
    B1s = b1_study_reference(TS, store, S2); B1s.round(6).to_csv(TAB / "T22_B1_study_reference.csv", index=False)
    s2 = S2[S2.model == "XLM-R-base (TR-trained)"].set_index("target")
    for t in ["KO", "JA", "FI", "HU", "EN"]:
        q = B1s[(B1s.target == t) & (B1s.source == "TR")].iloc[0]
        for c, c2 in [("mf1_05", "mf1_05"), ("mf1_oracle", "mf1_oracle"), ("mf1_prior_matched", "mf1_prior_matched"),
                      ("pred_rate", "pred_rate_05")]:
            checks.append(dict(target=t, check=f"S2 TR-trained {c2}", recomputed=float(q[c]), stored=float(s2.at[t, c2]),
                               ok=bool(abs(float(q[c]) - float(s2.at[t, c2])) <= 2e-6)))
        checks.append(dict(target=t, check="S2 threshold_share_of_loss (4 decimals)",
                           recomputed=float(q.op_share_of_loss_vs_inlang), stored=float(s2.at[t, "threshold_share_of_loss"]),
                           ok=bool(abs(float(q.op_share_of_loss_vs_inlang) - float(s2.at[t, "threshold_share_of_loss"]))
                                   <= 6e-4)))
    checks += checks_ext(TE, EO, ER, B)
    log("B1 tables written")
    M2, C2 = b2_tables(SO, SR, TS)
    M2.round(6).to_csv(TAB / "T22_B2_mechanism.csv", index=False)
    C2.round(6).to_csv(TAB / "T22_B2_decomposition.csv", index=False)
    M3, P3, PLv, FSv = b3_tables(SO, SR, TS, FS, ANC, B)
    M3.round(6).to_csv(TAB / "T22_B3_methods.csv", index=False)
    P3.round(6).to_csv(TAB / "T22_B3_pamel_vs_fewshot.csv", index=False)
    checks += checks_study(TS, SO, SR, FS, PLv, FSv, B)
    log("B2/B3 tables written")
    L4 = b4_aggregate(long4)
    checks += checks_b4(L4)
    L4.round(6).to_csv(TAB / "T22_B4_stress_long.csv", index=False)
    W = L4[~L4.method.str.contains(" - ")].pivot_table(index=["variant", "target", "prevalence"], columns="method",
                                                       values="mf1_mean", sort=False).reset_index()
    W = W[["variant", "target", "prevalence", "PAME", "PAME_L", "NAIVE_PF_S3", "TRZS_05", "A6", "ORACLE_cut"]]
    W["_v"] = W.variant.map({"scored_all": 0, "labelled_excluded": 1, "distinct_pool": 2})
    W["_o"] = W.target.map({t: i for i, t in enumerate(STUDY + ["agg4"])})
    W = W.sort_values(["_v", "_o", "prevalence"], kind="stable").drop(columns=["_v", "_o"])
    W.columns.name = None
    W.round(6).to_csv(TAB / "T22_B4_stress_wide.csv", index=False)
    C4 = pd.DataFrame(cnt4); C4.round(6).to_csv(TAB / "T22_B4_distinct_counts.csv", index=False)
    log("B4 tables written")
    B5 = b5_counts(); B5.to_csv(TAB / "T22_B5_external_counts.csv", index=False)
    log("B5 done")
    A6g, A6c, ch6 = b6_table(TE, EO, ER)
    checks += ch6
    A6g.round(6).to_csv(TAB / "T22_B6_anchor_grid.csv", index=False)
    A6c.round(6).to_csv(TAB / "T22_B6_anchor03.csv", index=False)
    CH = pd.DataFrame(checks)
    CH.round(8).to_csv(TAB / "T22_reproduction_checks.csv", index=False)
    bad = CH[~CH.ok]
    assert not len(bad), bad.to_string()
    log(f"reproduction checks: {len(CH)} values, all within tolerance")
    write_report(dict(TE=TE, TS=TS, B1=B1, B1s=B1s, E4=E4, E4s=E4s, E4b=E4b, M2=M2, C2=C2, M3=M3, P3=P3, L4=L4, W=W,
                      C4=C4, B5=B5, A6g=A6g, A6c=A6c, CH=CH, B=B, bks=a.bks, FS=FS))
    log("report written")
    return 0


# ================================================================================================ report
def f3(x, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def fp(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


SRC_NAME = {"PAME(U)": "PAME (U at pibar)", "EN+S13": "English + Steps 1,3"}


def write_report(D):
    B, B1, B1s, E4s, E4b, M2, C2, M3, P3, L4, W, C4, B5, A6g, A6c, CH = (
        D["B"], D["B1"], D["B1s"], D["E4s"], D["E4b"], D["M2"], D["C2"], D["M3"], D["P3"], D["L4"], D["W"], D["C4"],
        D["B5"], D["A6g"], D["A6c"], D["CH"])
    L = ["# External-test diagnosis analyses R5-B1 ... R5-B6 (auto-generated by src/analyses_external_diagnosis.py)\n",
         f"CPU only, saved predictions only. Bootstrap B = {B} item resamples wherever a CI or p-value is given (KS "
         f"p-values of E4: {D['bks']} pseudo-targets, as in E4); run time {time.time() - T0:.0f} s; master seed "
         f"{RNG_SEED}. src/pame.py, src/pame_supplementary.py, src/pame_external.py and src/analyses_robustness.py are imported, "
         "not modified; no existing table is changed. Every number below is read from the T22_*.csv files written "
         "in the same run. Item resamples use the existing stream of each target (pame_supplementary.Boot for study "
         "targets, pame_external.rng_for for external targets), so recomputed rows reproduce stored CIs (checks at "
         "the end). Means over targets: stratified bootstrap (replicate-wise mean). p = two-sided bootstrap sign test "
         "(count + 1)/(B + 1). Oracle and prior-matched cuts read the target test labels (analysis only); in the "
         "bootstrap they are re-optimised in every replicate.\n"]

    # ---------------- B1
    L += ["## R5-B1. External diagnosis (T22_B1_external_sources.csv, T22_B1_labelshift_*.csv)\n",
          "Per external language and source model (mean over three seeds): predicted positive rate at 0.5 against "
          "the true test rate, AUROC, Macro-F1 at 0.5, at the prior-matched cut (top true-count items) and at the "
          "oracle cut, and the operating-point gain = oracle − 0.5 [95% CI]. There is no in-language model on the "
          "external languages, so the share is given against the best-source oracle (the highest oracle-cut "
          "Macro-F1 of any single source on that language): share = (oracle − 0.5) / (best-source oracle − 0.5); "
          "the remainder is the ranking gap to the best source. The same definition on the study targets is in "
          "T22_B1_study_reference.csv, next to the in-language definition of Table 11 (reproduced).\n",
          "| target | true rate | source | rate at 0.5 | Δ rate | AUROC | M-F1 at 0.5 [95% CI] | prior-matched | oracle [95% CI] | oracle − 0.5 [95% CI] | share of gap to best-source oracle |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in EXT + ["MEAN5"]:
        q = B1[B1.target == t]
        for _, r in q.iterrows():
            L.append(f"| {t} | {r.true_rate:.3f} | {SRC_NAME.get(r.source, r.source)} | {r.pred_rate:.3f} | "
                     f"{r.displacement:+.3f} | {r.auroc:.3f} | {r.mf1_decision:.3f} [{r.mf1_decision_ci_lo:.3f}, "
                     f"{r.mf1_decision_ci_hi:.3f}] | {r.mf1_prior_matched:.3f} | {r.mf1_oracle:.3f} "
                     f"[{r.mf1_oracle_ci_lo:.3f}, {r.mf1_oracle_ci_hi:.3f}] | {r.op_gain:+.3f} [{r.op_gain_ci_lo:+.3f}, "
                     f"{r.op_gain_ci_hi:+.3f}] | " + (f"{100 * r.op_share_of_gap_to_best_source_oracle:.1f}%"
                                                      if not np.isnan(r.op_share_of_gap_to_best_source_oracle)
                                                      else "—") + " |")
    L += ["", "PAME and English + Steps 1,3 rows: 'rate at 0.5' and 'M-F1 at 0.5' are the rate and Macro-F1 of the "
              "method's own decision (plug-in at pibar); oracle = oracle cut of U or of the English score. MEAN5 share = mean of "
              "the five per-language shares (the 40.0% of Table 11 is likewise a mean of per-target shares).\n"]
    ex = B1[(B1.target.isin(EXT)) & B1.source.isin(LANGS)]
    trr = B1[(B1.source == "TR") & B1.target.isin(EXT)]
    L += [f"Displacement of the 30 (source, language) cells at 0.5: {int((ex.direction == 'over').sum())} over the "
          f"true rate by more than 0.05, {int((ex.direction == 'under').sum())} under, "
          f"{int((ex.direction == 'within 0.05').sum())} within 0.05; per language "
          + "; ".join(f"{t}: {int((ex[ex.target == t].direction == 'over').sum())} over / "
                      f"{int((ex[ex.target == t].direction == 'under').sum())} under" for t in EXT) + ". "
          f"Turkish source: " + ", ".join(f"{r.target} {r.pred_rate:.3f} vs {r.true_rate:.3f}"
                                          for _, r in trr.iterrows()) + ".\n"]
    r5 = B1[(B1.target == "MEAN5")].set_index("source")
    L += [f"Five-language means: Turkish source at 0.5 {r5.at['TR', 'mf1_decision']:.3f}, oracle cut "
          f"{r5.at['TR', 'mf1_oracle']:.3f}, gain {r5.at['TR', 'op_gain']:+.3f} [{r5.at['TR', 'op_gain_ci_lo']:+.3f}, "
          f"{r5.at['TR', 'op_gain_ci_hi']:+.3f}] ({100 * r5.at['TR', 'op_share_of_gap_to_best_source_oracle']:.1f}% of "
          f"the gap to the best-source oracle); English source at 0.5 {r5.at['EN', 'mf1_decision']:.3f}, oracle "
          f"{r5.at['EN', 'mf1_oracle']:.3f}, gain {r5.at['EN', 'op_gain']:+.3f} [{r5.at['EN', 'op_gain_ci_lo']:+.3f}, "
          f"{r5.at['EN', 'op_gain_ci_hi']:+.3f}]; mean over the six sources of the gain "
          f"{r5.loc[LANGS, 'op_gain'].mean():+.3f}; PAME {r5.at['PAME(U)', 'mf1_decision']:.3f} vs oracle cut of U "
          f"{r5.at['PAME(U)', 'mf1_oracle']:.3f} (anchor loss {r5.at['PAME(U)', 'op_gain']:+.3f} "
          f"[{r5.at['PAME(U)', 'op_gain_ci_lo']:+.3f}, {r5.at['PAME(U)', 'op_gain_ci_hi']:+.3f}]); English + Steps 1,3 "
          f"{r5.at['EN+S13', 'mf1_decision']:.3f} vs English oracle {r5.at['EN+S13', 'mf1_oracle']:.3f}.\n"]
    sr = B1s[B1s.source == "TR"]
    L += ["Study targets, same definitions (Turkish source; T22_B1_study_reference.csv): " + "; ".join(
        f"{r.target} gain {r.op_gain:+.3f}, share of gap to best-source oracle "
        f"{100 * r.op_share_of_gap_to_best_source_oracle:.1f}%" + (f", share of loss vs in-language "
                                                                  f"{100 * r.op_share_of_loss_vs_inlang:.1f}%"
                                                                  if not np.isnan(r.op_share_of_loss_vs_inlang) else "")
        for _, r in sr.iterrows() if r.target != "TR") + ". Mean over KO, JA, FI, HU: gain "
          f"{sr[sr.target.isin(AGGL)].op_gain.mean():+.3f}, share of gap to best-source oracle "
          f"{100 * sr[sr.target.isin(AGGL)].op_share_of_gap_to_best_source_oracle.mean():.1f}% (mean of per-target "
          "shares).\n"]
    ss = B1s[B1s.target.isin(STUDY)]
    L += [f"Study cross-lingual cells (30 source-target pairs) at 0.5: {int((ss.direction == 'over').sum())} over, "
          f"{int((ss.direction == 'under').sum())} under, {int((ss.direction == 'within 0.05').sum())} within 0.05; "
          f"mean |Δ rate| {ss.displacement.abs().mean():.3f} against {ex.displacement.abs().mean():.3f} on the five "
          "external languages.\n"]
    L += ["### E4 label-shift checks on the external test sets\n",
          "E4 procedure of pame_supplementary unchanged (per source model and seed): (a) EM prior on scores calibrated on "
          "the model's own-language development set, bounds [0.01, 0.99]; (b) BBSE from own-dev TPR/FPR at 0.5; "
          "(c) analysis-only KS distance between the model's scores on the target test set and the label-shift "
          "mixture π_t F_1 + (1 − π_t) F_0 of its own-dev class-conditional scores (π_t = true test rate), p-value "
          f"from {D['bks']} pseudo-targets. External models: the saved Turkish checkpoints and the re-trained replicas "
          "(English seed 123 with its own development predictions, as in the external analyses). The 108 study rows "
          "were recomputed with the same code and reproduce T18_E4_labelshift_seed.csv.\n",
          "| set | target | true rate | tests | EM mean abs. error | EM bound hits | BBSE mean abs. error | BBSE outside [0,1] | KS mean | KS p < 0.05 | rate at 0.5 over / under (±0.05) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in E4s.iterrows():
        L.append(f"| {r.set} | {r.target} | {f3(r.true_rate)} | {int(r.n_tests)} | {r.em_mae:.3f} | "
                 f"{int(r.em_bound_hits)} | {r.bbse_mae:.3f} | {int(r.bbse_outside_01)} | {r.ks_mean:.3f} | "
                 f"{int(r.ks_n_p_lt_05)} | "
                 + (f"{int(r.n_rate_over_005)} / {int(r.n_rate_under_005)}" if not pd.isna(r.get("n_rate_over_005"))
                    else "—") + " |")
    al = E4s[E4s.target == "ALL"].set_index("set")
    xe, xs = al.loc["five external languages"], al.loc["study cross-lingual (t != s), recomputed"]
    xc = al.loc["study in-language controls (t = s), recomputed"]
    L += ["", f"KS rejects the label-shift mixture (p < 0.05) in {int(xe.ks_n_p_lt_05)} of {int(xe.n_tests)} external "
              f"tests, against {int(xs.ks_n_p_lt_05)} of {int(xs.n_tests)} study cross-lingual tests and "
              f"{int(xc.ks_n_p_lt_05)} of {int(xc.n_tests)} in-language controls. EM mean absolute error "
              f"{xe.em_mae:.3f} external vs {xs.em_mae:.3f} study ({int(xe.em_bound_hits)} and "
              f"{int(xs.em_bound_hits)} bound hits); BBSE {xe.bbse_mae:.3f} vs {xs.bbse_mae:.3f} "
              f"({int(xe.bbse_outside_01)} and {int(xs.bbse_outside_01)} estimates outside [0, 1]). Rate at 0.5 vs "
              f"true rate (±0.05), external: {int(xe.n_rate_over_005)} over / {int(xe.n_rate_under_005)} under of "
              f"{int(xe.n_tests)} model-seed tests.\n"]
    L += ["Per source (mean over seeds; KS rejections out of 3 seeds):\n",
          "| source | " + " | ".join(f"{t} EM / BBSE / KS (rej.)" for t in EXT) + " |", "|---|" + "---|" * len(EXT)]
    for s in LANGS:
        cells = []
        for t in EXT:
            r = E4b[(E4b.source == s) & (E4b.target == t)].iloc[0]
            cells.append(f"{r.em_prior:.3f} / {r.bbse:.3f} / {r.ks:.3f} ({int(r.ks_n_p_lt_05)})")
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L.append("")

    # ---------------- B2
    L += ["## R5-B2. Mechanism of the study-target margin (T22_B2_mechanism.csv, T22_B2_decomposition.csv)\n",
          "Four study targets KO, JA, FI, HU; English is the development-selected single source on all four. Same "
          "seeds, same resamples (A2 stream). Common quota = top round(pibar n) items (pibar = the anchor PAME uses); "
          "true count = top-P items (analysis only).\n",
          "| target | AUROC U | AUROC English | PAME | English + Steps 1,3 | U quota pibar | English quota pibar | U oracle | English oracle | U prior-matched | English prior-matched | English at 0.5 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in AGGL + ["MEAN4"]:
        q = M2[M2.target == t].set_index("key")
        cell = lambda k: f"{q.at[k, 'value']:.3f}"  # noqa: E731
        cellci = lambda k: f"{q.at[k, 'value']:.3f} [{q.at[k, 'ci_lo']:.3f}, {q.at[k, 'ci_hi']:.3f}]"  # noqa: E731
        f_ = cellci if t == "MEAN4" else cell
        L.append(f"| {t} | " + " | ".join(f_(k) for k in ["U_AUROC", "EN_AUROC", "PAME", "ENS13", "A6", "ENQ",
                                                           "U_ORACLE", "EN_ORACLE", "U_PM", "EN_PM", "EN05"]) + " |")
    L += ["", "| contrast | KO | JA | FI | HU | four-target mean Δ [95% CI] | p | share of total |",
          "|---|---|---|---|---|---|---|---|"]
    for lab in C2.contrast.unique():
        q = C2[C2.contrast == lab].set_index("target")
        m = q.loc["MEAN4"]
        L.append(f"| {lab} | " + " | ".join(f"{q.at[t, 'diff']:+.3f}" for t in AGGL) +
                 f" | {m['diff']:+.3f} [{m.ci_lo:+.3f}, {m.ci_hi:+.3f}] | {fp(m.p_item)} | "
                 + (f"{100 * m.share_of_total:.0f}%" if not np.isnan(m.share_of_total) else "") + " |")
    L.append("")

    # ---------------- B3
    L += ["## R5-B3. PAME-L vs few-shot adaptation at the same label budget (T22_B3_*.csv)\n",
          "PAME-L: anchor from N labelled target DEVELOPMENT items (the E14 draws: 20 draws x 3 seeds). Few-shot: "
          "XLM-R-base fine-tuned on Turkish + N labelled target POOL items (T13; 3 draws x 3 seeds, its own draws). "
          "The two methods therefore use different labelled items of the same language. Conditional inference: "
          "PAME-L replicates average the 20 draws of a seed (each draw's anchor fixed, Step 3 re-run), few-shot "
          "replicates average its 3 draws of a seed (fixed predictions); same item resamples. Unconditional (joint): "
          "in every replicate one PAME-L draw and one few-shot draw are chosen at random per seed. Single pairs: every "
          "PAME-L draw against every few-shot run of the same seed (180 pairs per target); Wilson interval for the "
          "share of the 60 PAME-L draws above the few-shot mean of their seed. HU: 40 development items, PAME-L "
          "N = 50 not defined; FI: 99 development items, N = 100 / 200 not defined.\n",
          "| target | N | PAME-L [95% CI] | few-shot [95% CI] | Δ [95% CI] (conditional) | p | p Holm (m = 4, N = 50) | Δ 95% CI (joint) | p (joint) | P(PAME-L higher), joint | PAME-L wins, single pairs | 60 draws above few-shot seed mean [Wilson 95%] |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in P3.iterrows():
        mq = M3[(M3.target == r.target) & (M3.N == r.N)].set_index("method")
        a_, b_ = mq.loc["PAME-L"], mq.loc["few-shot (TR + N target items)"]
        L.append(f"| {r.target} | {int(r.N)} | {a_.macro_f1:.3f} [{a_.ci_lo:.3f}, {a_.ci_hi:.3f}] | {b_.macro_f1:.3f} "
                 f"[{b_.ci_lo:.3f}, {b_.ci_hi:.3f}] | {r['diff']:+.3f} [{r.cond_ci_lo:+.3f}, {r.cond_ci_hi:+.3f}] | "
                 f"{fp(r.cond_p)} | {fp(r.p_holm_m4_cond)} | [{r.joint_ci_lo:+.3f}, {r.joint_ci_hi:+.3f}] | "
                 f"{fp(r.joint_p)} | {r.joint_prob_pame_l_higher:.2f} | {r.share_pame_l_wins_single_pairs:.2f} | "
                 f"{r.share_60_draws_above_fewshot_seed_mean:.2f} [{r.wilson95_lo:.2f}, {r.wilson95_hi:.2f}] |")
    L.append("")

    # ---------------- B4
    L += ["## R5-B4. Stress test with the labelled items excluded from scoring (T22_B4_*.csv)\n",
          f"E12 protocol (pame_supplementary.run_e12 and R4-A6): {PX.E12_R} label-shifted resamples per study target and "
          "prevalence, same random streams and the same 50 labelled positions as R4-A6. Decisions (Step 3, quotas, "
          "PAME-L plug-in with the anchor of the 50 labels) always use the whole stressed pool. Variants: "
          "'scored_all' = R4-A6 (labelled positions scored; reproduces T21_A6_stress_long.csv); "
          "'labelled_excluded' = every position holding one of the labelled items (all copies) is removed from "
          "scoring, for every method; 'distinct_pool' = pools drawn WITHOUT replacement at the largest size m the class "
          "pools allow (m − 50 ≥ 100 required), 50 of the m items labelled and the other m − 50 scored.\n",
          "Four-target mean (KO, JA, FI, HU), mean Macro-F1 over resamples:\n",
          "| variant | prevalence | PAME | PAME-L | A1 | TR zero-shot | A6 | oracle cut | PAME-L − PAME (2.5–97.5%) | PAME-L − A1 (2.5–97.5%) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for var in ["scored_all", "labelled_excluded"]:
        w = W[(W.variant == var) & (W.target == "agg4")]
        for _, r in w.iterrows():
            def dd(b):
                x = L4[(L4.variant == var) & (L4.target == "agg4") & np.isclose(L4.prevalence, r.prevalence)
                       & (L4.method == f"PAME_L - {b}")].iloc[0]
                return f"{x.mf1_mean:+.3f} ({x.mf1_p2_5:+.3f}, {x.mf1_p97_5:+.3f})"
            L.append(f"| {var} | {r.prevalence:.2f} | {r.PAME:.3f} | **{r.PAME_L:.3f}** | {r.NAIVE_PF_S3:.3f} | "
                     f"{r.TRZS_05:.3f} | {r.A6:.3f} | {r.ORACLE_cut:.3f} | {dd('PAME')} | {dd('NAIVE_PF_S3')} |")
    L += ["", "Per target, labelled items excluded (PAME / PAME-L / A1 / TR zero-shot):\n",
          "| target | " + " | ".join(f"{p:.2f}" for p in PX.E12_PREVS) + " |", "|---|" + "---|" * len(PX.E12_PREVS)]
    for t in STUDY:
        w = W[(W.variant == "labelled_excluded") & (W.target == t)]
        L.append(f"| {t} | " + " | ".join(f"{r.PAME:.3f} / **{r.PAME_L:.3f}** / {r.NAIVE_PF_S3:.3f} / {r.TRZS_05:.3f}"
                                          for _, r in w.iterrows()) + " |")
    L += ["", "Distinct-item pools (no repeated item; labelled items not scored). Pool size m and scored items per "
              "target and prevalence; cells PAME / PAME-L / A1 / TR zero-shot (— = class pools too small):\n",
          "| target | " + " | ".join(f"{p:.2f}" for p in PX.E12_PREVS) + " |", "|---|" + "---|" * len(PX.E12_PREVS)]
    for t in STUDY:
        cells = []
        for p in PX.E12_PREVS:
            c = C4[(C4.target == t) & np.isclose(C4.prevalence, p)].iloc[0]
            w = W[(W.variant == "distinct_pool") & (W.target == t) & np.isclose(W.prevalence, p)]
            if len(w):
                r = w.iloc[0]
                cells.append(f"m = {int(c.distinct_pool_size)}: {r.PAME:.3f} / **{r.PAME_L:.3f}** / "
                             f"{r.NAIVE_PF_S3:.3f} / {r.TRZS_05:.3f}")
            else:
                cells.append(f"— (m = {int(c.distinct_pool_size)})")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    L += ["", "Distinct items per E12 resample (pool size n, drawn with replacement within each class):\n",
          "| target | n | positives / negatives available | " + " | ".join(f"p = {p:.2f}" for p in PX.E12_PREVS) + " |",
          "|---|---|---|" + "---|" * len(PX.E12_PREVS)]
    for t in STUDY:
        q = C4[C4.target == t]
        L.append(f"| {t} | {int(q.n.iloc[0])} | {int(q.n_pos_available.iloc[0])} / {int(q.n_neg_available.iloc[0])} | "
                 + " | ".join(f"{r.e12_distinct_items_mean:.0f} ({100 * r.e12_distinct_share_mean:.0f}%)"
                              for _, r in q.iterrows()) + " |")
    ex_ = C4[C4.target.isin(AGGL)]
    L += ["", f"Labelled-item exclusion removes on average {ex_.excluded_positions_mean.mean():.1f} positions per "
              f"resample on the four targets (50 labelled positions plus their copies); the 50 labelled positions hold "
              f"{ex_.labelled_distinct_items_mean.mean():.1f} distinct items on average.\n"]

    # ---------------- B5
    L += ["## R5-B5. External data counts (T22_B5_external_counts.csv)\n",
          "Counts recomputed from data/external/offenseval2020/*.parquet and data/external/fresh/*.parquet with the "
          "cleaning of prepare_offenseval2020.py (AR, DA, GR) and prepare_germeval_poleval.py (DE, PL); the resulting ids, counts "
          "and labels equal ext_eval.csv / ext2_eval.csv (checked). No text is printed or stored. 'Official' = size "
          "published with the shared task (dataset paper); 'release' = rows in the file used.\n",
          "| language | split | official n | release rows | NaN removed | empty removed | duplicates removed (label conflicts) | overlap with test removed | after cleaning | used | positives used (rate) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in B5.iterrows():
        L.append(f"| {r.lang} | {r.split} | {int(r.official_n):,} | {int(r.release_rows):,} | {int(r.removed_nan)} | "
                 f"{int(r.removed_empty)} | {int(r.removed_duplicate)} ({int(r.duplicates_label_conflict)}) | "
                 f"{int(r.removed_test_overlap)} | {int(r.after_cleaning):,} | {int(r.used_n):,} "
                 f"({'test' if r.split == 'test' else 'pool'}) | {int(r.used_pos)} ({r.used_pos_rate:.3f}) |")
    L += ["", "Sources of the official sizes: " + "; ".join(sorted(set(B5.official_source))) + ".\n"]

    # ---------------- B6
    L += ["## R5-B6. Fixed anchor 0.3 on DE and PL (T22_B6_*.csv)\n",
          "Read from the stored anchor grid (T19_external_labels.csv, T20_external2_labels.csv; analysis only: PAME "
          "with the anchor fixed instead of pibar = 0.4273, Steps 1-2 and the plug-in rule unchanged) and recomputed "
          "(all grid values reproduced). Bootstrap on the B1 resamples.\n",
          "| target | true rate | 0.1 | 0.15 | 0.2 | **0.3** | 0.4 | 0.5 | pibar (PAME) | rate at 0.3 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for t in EXT:
        q = A6g[A6g.target == t].sort_values("anchor")
        g = {round(r.anchor, 4): r.macro_f1 for _, r in q.iterrows()}
        r3 = q[np.isclose(q.anchor, 0.3)].iloc[0]
        L.append(f"| {t} | {q.true_rate.iloc[0]:.3f} | " + " | ".join(f"{g[a]:.3f}" for a in [0.1, 0.15, 0.2]) +
                 f" | **{g[0.3]:.3f}** | {g[0.4]:.3f} | {g[0.5]:.3f} | {g[round(0.427306, 4)]:.3f} | {r3.pred_rate:.3f} |")
    L += ["", "| scope | contrast | value [95% CI] | p |", "|---|---|---|---|"]
    for _, r in A6c.iterrows():
        L.append(f"| {r.scope} | {r.contrast} | {r.value:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {fp(r.p_item)} |"
                 if " - " in r.contrast else
                 f"| {r.scope} | {r.contrast} | {r.value:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | |")
    L.append("")

    # ---------------- checks
    L += ["## Reproduction checks (T22_reproduction_checks.csv)\n",
          f"{len(CH)} recomputed values compared with stored tables: E4 study rows (T18_E4_labelshift_seed), TR-trained "
          "threshold diagnosis (S2_threshold_diagnosis.csv), external Macro-F1 and CIs (T19_external, T20_external2), "
          "A2 rows and the four-target PAME − English + Steps 1,3 contrast (T21_A2_*), A6 (T18_E11), oracle cut "
          "(T18_E3), PAME-L and few-shot means (T18_E14, T18_E8, incl. the E8 re-run CI), the R4-A6 stress test "
          "(T21_A6_stress_long) and the anchor grid. All within tolerance (2e-6; S2 shares stored with 4 "
          "decimals: 6e-4).\n",
          "## Inputs and hashes\n",
          f"- src/analyses_external_diagnosis.py SHA-256 {sha(Path(__file__))}",
          f"- src/pame.py {sha(Path(P2.__file__))}; src/pame_supplementary.py {sha(Path(PX.__file__))}; "
          f"src/pame_external.py {sha(Path(PE.__file__))}; src/analyses_robustness.py {sha(Path(R4.__file__))}",
          "- dev-selected single source: " + ", ".join(f"{t} {T.bl}" for t, T in {**D['TS'], **D['TE']}.items()),
          "- few-shot runs: " + ", ".join(f"{t} N={N}: {len(v)}" for (t, N), v in sorted(D["FS"].items()))]
    (TAB / "EXTERNAL_DIAGNOSIS_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
