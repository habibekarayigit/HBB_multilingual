"""Greek-sensitivity and provenance analyses (the analysis plan: 'Data provenance', 'Comparator (M1)' and the
anchor-error item of 'Few-shot scope'). CPU only, saved predictions only.

src/pame.py, src/pame_supplementary.py, src/pame_external.py, src/analyses_robustness.py and src/analyses_external_diagnosis.py are imported,
not modified. No method setting is changed. Every target is built by analyses_robustness (study_targets / external_targets),
every method of R4 is re-run by analyses_robustness.method_runs + evaluate on the same item-resample streams, so all stored
R4/R5 rows are reproduced (checked); the new rows are added to the same resamples.

  M1  English-quota comparator: the development-selected single source (English on KO, JA, FI, HU and the five
      external languages; Japanese on EN and TR) with Step 1, cut as a quota at the anchor pibar_t (top
      round(pibar_t n) items; the quota keeps k in every replicate, Step 3 is re-run for every plug-in row).
      (a) Table 12 Panel B row: per-target value, Δ = PAME - row, paired p; four-target mean with stratified CI and
          paired Δ [CI], p (B = 10000); Holm over the 20 four-target contrasts of Table 12 / E6 plus this one (m = 21).
      (b) the same comparator on the external sets (five languages; four without Greek).
      (c) regret families: the main family of R4-A3 (G7) plus the development-selected quota, and plus the quota of
          every single source.
      (d) every single source cut as a quota (study targets), label-free comparator ranking.
  GR  Greek sensitivity: the official Greek test gold could not be obtained (src/check_greek_labels.py,
      T23_greek_provenance.csv), so every five-language and nine-target summary is repeated without Greek
      (AR, DA, DE, PL; KO, JA, FI, HU + AR, DA, DE, PL; PAME-L: KO, JA, FI + AR, DA, DE, PL).
  AE  anchor error of the 50 labels (existing draws: E14 development draws on the study targets, the label-budget pool
      draws on the external targets): |pi_hat - pi_test|, bias, draw SD, finite-population factor.
  PV  provenance counts of the AR, DE and PL releases (counts only; texts are read into memory, never written).

Outputs  outputs/tables/T23_*.csv and outputs/tables/GREEK_SENSITIVITY_REPORT.md (no existing file is touched).
Usage    (from the repository root)  python src/analyses_greek_sensitivity.py [--B 10000]
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import hashlib  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pame as P2  # noqa: E402  (imported, not modified)
import pame_supplementary as PX  # noqa: E402  (imported, not modified)
import pame_external as PE  # noqa: E402  (imported, not modified)
import analyses_robustness as R4  # noqa: E402  (imported, not modified)
import analyses_external_diagnosis as R5  # noqa: E402  (imported, not modified)
from pame import AGGL, LANGS, SEEDS, auroc, holm, logit, plugin_decision, pval, quantile_decision  # noqa: E402
from common import OUT, ROOT  # noqa: E402

TAB = OUT / "tables"
RNG_SEED = 20261209
N_L = 50
EXT1, EXT2 = ["AR", "DA", "GR"], ["DE", "PL"]
EXT = EXT1 + EXT2
EXT4 = ["AR", "DA", "DE", "PL"]                 # without Greek
STUDY = ["KO", "JA", "FI", "HU", "EN", "TR"]
NINE = AGGL + EXT
EIGHTX = AGGL + EXT4
PL8 = ["KO", "JA", "FI"] + EXT                   # PAME-L defined (HU: 40 dev items)
PL7X = ["KO", "JA", "FI"] + EXT4
GR_NOTE = ("Greek labels from the strombergnlp/offenseval_2020 release, which differ from the official test "
           "distribution (242 vs 425 positives)")
T0 = time.time()
ci = R4.ci


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ================================================================================================ methods
def add_rows(T, M):
    """New rows on top of analyses_robustness.method_runs: every single source s with Step 1, cut as a quota at pibar_t
    (SS:s@quota; the development-selected one is SS:{T.bl}@quota), and on external targets PAME with the fixed
    anchor 0.3 (A03, analysis only, as R5-B6)."""
    n, pb = T.n, T.pibar
    cpb = float(logit(pb))

    def add(key, label, kind, run):
        M.setdefault(key, dict(label=label, kind=kind, runs=[]))["runs"].append(run)

    for i, sd in enumerate(SEEDS):
        R = T.seed[sd]
        for s in T.S:
            u = R["ab"][s][0] * logit(R["p"][s]) + R["ab"][s][1]
            qs = expit(u + cpb)
            pred, k = quantile_decision(qs, pb)
            assert k == int(np.floor(pb * n + 0.5))
            add(f"SS:{s}@quota", f"single source {s} + Step 1, quota top round(pibar n)", "label-free",
                dict(seed=sd, pred=pred, rerun=("quota", qs, k), score=u))
        if T.kind == "ext":
            pr = M["PAME"]["runs"][i]
            assert pr["seed"] == sd
            q3 = expit(pr["score"] + float(logit(0.3)))
            add("A03", "PAME with the fixed anchor 0.3 (analysis only)", "label-free",
                dict(seed=sd, pred=plugin_decision(q3)[0], rerun=("plugin", q3), score=pr["score"]))
    return M


def _worker(T, B):
    M = R4.method_runs(T)
    add_rows(T, M)
    return R4.evaluate(T, M, B)


def _b1_worker(T, B):
    """Turkish source at 0.5 and at its oracle cut, U at the oracle cut (R5-B1 definitions, same resamples)."""
    specs = {}
    for i, sd in enumerate(SEEDS):
        p = T.seed[sd]["p"]["TR"]
        specs[f"TR05|{sd}"] = ("fixed", (p >= 0.5).astype(int))
        specs[f"TRor|{sd}"] = ("oracle", p)
        specs[f"PAME|{sd}"] = T.ref["PAME"]["runs"][i]["rerun"]
        specs[f"Uor|{sd}"] = ("oracle", T.ref["PAME"]["runs"][i]["score"])
    ident, out = R5.boot_specs(T, specs, B)
    R5.check_ident(T, specs, ident)
    return ident, out


# ================================================================================================ helpers
def mb(MS, tg, k):
    return R4.mean_block(MS, tg, k)


def pm(MS, tg, a, b):
    return R4.paired_mean(MS, tg, a, b)


def dsq(T):
    return f"SS:{T.bl}@quota"


def dss(T):
    return f"SS:{T.bl}@pibar"


# ================================================================================================ M1 study
HOLM20 = [  # the 20 four-target contrasts named in the Table 12 caption (15 rows + 5 rows of Table E6)
    ("Panel A", "TR zero-shot, 0.5", "T18_E3_comparators.csv", "TR-ZS"),
    ("Panel A", "best label-free single source, 0.5", "T18_E3_comparators.csv", "best-LF-single"),
    ("Panel A", "naive ensemble, 0.5", "T18_E3_comparators.csv", "NAIVE@0.5"),
    ("Panel A", "majority vote", "T18_E3_comparators.csv", "MAJ@0.5"),
    ("Panel A", "Gemma 3 12B, 0.5", "T18_E3_comparators.csv", "GEMMA@0.5"),
    ("Panel B", "prior-free naive ensemble + Step 3", "T18_E11_priorfree.csv", "NAIVE-PF+S3"),
    ("Panel B", "prior-free naive ensemble, quota", "T18_E11_priorfree.csv", "NAIVE-PF-quota"),
    ("Panel B", "dev-selected single source + Steps 1,3", "T18_E10_matched_anchor.csv", "DEVSEL@pibar_t"),
    ("Panel B", "TR source + Steps 1,3", "T18_E10_matched_anchor.csv", "SS:TR@pibar_t"),
    ("Panel B", "TR three-seed ensemble + Steps 1,3", "T18_E10_matched_anchor.csv", "TRENS@pibar_t"),
    ("Panel B", "Gemma quota", "T18_E11_priorfree.csv", "GEMMA-quota"),
    ("Panel C", "LOTO joint, 0.5", "T18_E11_priorfree.csv", "LOTO@0.5"),
    ("Panel C", "LOTO joint, prior-free + Step 3", "T18_E11_priorfree.csv", "LOTO-PF+S3"),
    ("Panel C", "LOTO joint, quota", "T18_E11_priorfree.csv", "LOTO-PF-quota"),
    ("Panel C", "oracle threshold on U", "T18_E3_comparators.csv", "ORACLE-thr"),
    ("Table E6", "naive ensemble + Step 3 on raw log-odds", "T18_E11_priorfree.csv", "NAIVE+S3"),
    ("Table E6", "dev-selected single source + Steps 1,3, own rate", "T18_E10_matched_anchor.csv", "DEVSEL@own"),
    ("Table E6", "TR source + Steps 1,3, own rate", "T18_E10_matched_anchor.csv", "SS:TR@own"),
    ("Table E6", "TR three-seed ensemble + Steps 1,3, own rate", "T18_E10_matched_anchor.csv", "TRENS@own"),
    ("Table E6", "Gemma + Step 3", "T18_E3_comparators.csv", "GEMMA+S3"),
]


def m1_study(MS, TT):
    rows = []
    for t in STUDY:
        T = TT[t]
        k = dsq(T)
        m = MS[t][k]
        pr = pm(MS, [t], "PAME", k)
        pr2 = pm(MS, [t], dss(T), k)
        pr3 = pm(MS, [t], "A6", k)
        lo, hi = ci(m["R"].mean(0))
        rows.append(dict(scope=t, dev_selected_source=T.bl, method="dev-selected single source + Step 1, quota at pibar_t",
                         macro_f1=float(m["obs"].mean()), ci_lo=lo, ci_hi=hi, pred_pos_rate=float(m["rate"].mean()),
                         true_rate=float(T.y.mean()), pibar=T.pibar, auroc=m["auroc"],
                         pame=float(MS[t]["PAME"]["obs"].mean()), diff_pame_minus_row=pr["diff"], d_ci_lo=pr["ci"][0],
                         d_ci_hi=pr["ci"][1], p_item=pr["p"], mark="*" if pr["p"] < 0.05 else "",
                         plugin_minus_quota_same_source=pr2["diff"], pq_ci_lo=pr2["ci"][0], pq_ci_hi=pr2["ci"][1],
                         pq_p=pr2["p"], a6_minus_row=pr3["diff"], a6_ci_lo=pr3["ci"][0], a6_ci_hi=pr3["ci"][1],
                         a6_p=pr3["p"], per_seed=";".join(f"{sd}:{x:.4f}" for sd, x in zip(SEEDS, m["obs"]))))
    for sc, tg in [("MEAN4", AGGL), ("MEAN5 (KO, JA, FI, HU, EN)", AGGL + ["EN"])]:
        if sc.startswith("MEAN5"):
            # EN target: dev-selected source is JA; the mean is over each target's own dev-selected quota row
            rv = np.mean([MS[t][dsq(TT[t])]["R"].mean(0) for t in tg], 0)
            ob = float(np.mean([MS[t][dsq(TT[t])]["obs"].mean() for t in tg]))
            d = np.mean([MS[t]["PAME"]["R"].mean(0) - MS[t][dsq(TT[t])]["R"].mean(0) for t in tg], 0)
            od = float(np.mean([MS[t]["PAME"]["obs"].mean() - MS[t][dsq(TT[t])]["obs"].mean() for t in tg]))
            b = dict(macro_f1=ob, ci=ci(rv)); pr = dict(diff=od, ci=ci(d), p=pval(d))
            pr2 = dict(diff=np.nan, ci=(np.nan, np.nan), p=np.nan); pr3 = pr2
        else:
            b = mb(MS, tg, "SS:EN@quota"); pr = pm(MS, tg, "PAME", "SS:EN@quota")
            pr2 = pm(MS, tg, "SS:EN@pibar", "SS:EN@quota"); pr3 = pm(MS, tg, "A6", "SS:EN@quota")
        rows.append(dict(scope=sc, dev_selected_source="EN" if sc == "MEAN4" else "EN (KO, JA, FI, HU), JA (EN)",
                         method="dev-selected single source + Step 1, quota at pibar_t", macro_f1=b["macro_f1"],
                         ci_lo=b["ci"][0], ci_hi=b["ci"][1],
                         pame=float(np.mean([MS[t]["PAME"]["obs"].mean() for t in tg])),
                         diff_pame_minus_row=pr["diff"], d_ci_lo=pr["ci"][0], d_ci_hi=pr["ci"][1], p_item=pr["p"],
                         plugin_minus_quota_same_source=pr2["diff"], pq_ci_lo=pr2["ci"][0], pq_ci_hi=pr2["ci"][1],
                         pq_p=pr2["p"], a6_minus_row=pr3["diff"], a6_ci_lo=pr3["ci"][0], a6_ci_hi=pr3["ci"][1],
                         a6_p=pr3["p"]))
    return pd.DataFrame(rows)


def holm21(MS):
    rows = []
    for panel, lab, f, key in HOLM20:
        d = pd.read_csv(TAB / f)
        q = d[(d.target == "agg4") & (d.row == key)]
        assert len(q) == 1, (f, key)
        rows.append(dict(panel=panel, contrast=f"PAME - {lab}", source_file=f, source_row=key,
                         diff=float(q.diff_rerun.iloc[0]), ci_lo=float(q.d_lo_rerun.iloc[0]),
                         ci_hi=float(q.d_hi_rerun.iloc[0]), p_item=float(q.p_rerun.iloc[0])))
    pr = pm(MS, AGGL, "PAME", "SS:EN@quota")
    rows.append(dict(panel="Panel B (new, r6)", contrast="PAME - dev-selected single source, quota at pibar_t",
                     source_file="T23_M1_study_panelB.csv", source_row="MEAN4", diff=pr["diff"], ci_lo=pr["ci"][0],
                     ci_hi=pr["ci"][1], p_item=pr["p"]))
    H = pd.DataFrame(rows)
    H["p_holm_m21"] = holm(H.p_item.to_numpy())
    H["p_holm_m20_without_new"] = np.r_[holm(H.p_item.to_numpy()[:20]), np.nan]
    H["significant_unadjusted"] = H.p_item < 0.05
    H["significant_holm_m21"] = H.p_holm_m21 < 0.05
    H["decision_changed_by_holm"] = H.significant_unadjusted != H.significant_holm_m21
    return H


def single_source_quota(MS, TT):
    """Every single source with Step 1 cut as a quota at pibar_t (study targets), next to the same source with the
    plug-in rule; the oracle-chosen best quota source per target (test labels; analysis only)."""
    rows = []
    for t in STUDY:
        T = TT[t]
        for s in T.S:
            q, p_ = MS[t][f"SS:{s}@quota"], MS[t][f"SS:{s}@pibar"]
            pr = pm(MS, [t], "PAME", f"SS:{s}@quota")
            rows.append(dict(target=t, source=s, dev_selected=s == T.bl, quota_macro_f1=float(q["obs"].mean()),
                             plugin_macro_f1=float(p_["obs"].mean()), auroc=q["auroc"],
                             pame=float(MS[t]["PAME"]["obs"].mean()), pame_minus_quota=pr["diff"],
                             d_ci_lo=pr["ci"][0], d_ci_hi=pr["ci"][1], p_item=pr["p"]))
    D = pd.DataFrame(rows)
    D["best_quota_source_on_target_oracle"] = False
    for t in STUDY:
        q = D[D.target == t]
        D.loc[q.quota_macro_f1.idxmax(), "best_quota_source_on_target_oracle"] = True
    return D


def best_quota_gain(MS, TT):
    """Study-target mean gain of PAME over the best single source cut as a quota. 'fixed': the source with the highest
    observed quota Macro-F1 on each target (test labels; oracle choice held fixed in every replicate); 're-chosen':
    the best quota source re-chosen in every replicate (conservative for PAME). Also the development-selected quota
    and the one source whose quota mean over the targets is highest."""
    rows = []
    for sc, tg in [("MEAN4", AGGL), ("MEAN5 (KO, JA, FI, HU, EN)", AGGL + ["EN"]), ("MEAN6 (incl. TR)", STUDY)]:
        best = {t: max(TT[t].S, key=lambda s: MS[t][f"SS:{s}@quota"]["obs"].mean()) for t in tg}
        pa = {t: MS[t]["PAME"]["R"].mean(0) for t in tg}
        pame = float(np.mean([MS[t]["PAME"]["obs"].mean() for t in tg]))
        fx = np.mean([pa[t] - MS[t][f"SS:{best[t]}@quota"]["R"].mean(0) for t in tg], 0)
        ofx = float(np.mean([MS[t]["PAME"]["obs"].mean() - MS[t][f"SS:{best[t]}@quota"]["obs"].mean() for t in tg]))
        rm = np.mean([pa[t] - np.max([MS[t][f"SS:{s}@quota"]["R"].mean(0) for s in TT[t].S], 0) for t in tg], 0)
        rows.append(dict(scope=sc, comparator="best single-source quota per target (oracle choice, held fixed)",
                         sources=";".join(f"{t}:{best[t]}" for t in tg),
                         comparator_macro_f1=float(np.mean([MS[t][f"SS:{best[t]}@quota"]["obs"].mean() for t in tg])),
                         pame=pame, diff=ofx, ci_lo=ci(fx)[0], ci_hi=ci(fx)[1], p_item=pval(fx), note=""))
        rows.append(dict(scope=sc, comparator="best single-source quota per target, re-chosen in every replicate",
                         sources="replicate-wise", comparator_macro_f1=np.nan, pame=pame, diff=ofx,
                         ci_lo=ci(rm)[0], ci_hi=ci(rm)[1], p_item=pval(rm),
                         note="point value = fixed choice; interval from the replicate-wise maximum"))
        dq = np.mean([pa[t] - MS[t][dsq(TT[t])]["R"].mean(0) for t in tg], 0)
        rows.append(dict(scope=sc, comparator="development-selected single-source quota",
                         sources=";".join(f"{t}:{TT[t].bl}" for t in tg),
                         comparator_macro_f1=float(np.mean([MS[t][dsq(TT[t])]["obs"].mean() for t in tg])), pame=pame,
                         diff=float(np.mean([MS[t]["PAME"]["obs"].mean() - MS[t][dsq(TT[t])]["obs"].mean() for t in tg])),
                         ci_lo=ci(dq)[0], ci_hi=ci(dq)[1], p_item=pval(dq), note=""))
        common = [s for s in LANGS if all(f"SS:{s}@quota" in MS[t] for t in tg)]
        if common:
            s1 = max(common, key=lambda s: mb(MS, tg, f"SS:{s}@quota")["macro_f1"])
            pr = pm(MS, tg, "PAME", f"SS:{s1}@quota")
            rows.append(dict(scope=sc, comparator="one source for all targets: highest quota mean (oracle)",
                             sources=s1, comparator_macro_f1=mb(MS, tg, f"SS:{s1}@quota")["macro_f1"], pame=pame,
                             diff=pr["diff"], ci_lo=pr["ci"][0], ci_hi=pr["ci"][1], p_item=pr["p"], note=""))
    return pd.DataFrame(rows)


def lf_ranking(MS, tg, scope):
    """Label-free comparators defined on every target of tg, ranked by the mean over tg (PAME and its A6 variant
    included for reference; label-light rows excluded)."""
    keys = [k for k in MS[tg[0]] if k != "_T" and all(k in MS[t] for t in tg)
            and MS[tg[0]][k].get("kind") == "label-free" and "D" not in MS[tg[0]][k]]
    rows = []
    for k in keys:
        b = mb(MS, tg, k)
        pr = pm(MS, tg, "PAME", k) if k != "PAME" else None
        rows.append(dict(scope=scope, targets=",".join(tg), method_key=k, macro_f1=b["macro_f1"], ci_lo=b["ci"][0],
                         ci_hi=b["ci"][1], pame_minus_row=pr["diff"] if pr else np.nan,
                         d_ci_lo=pr["ci"][0] if pr else np.nan, d_ci_hi=pr["ci"][1] if pr else np.nan,
                         p_item=pr["p"] if pr else np.nan))
    D = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    D["rank"] = np.arange(1, len(D) + 1)
    return D


# ================================================================================================ M1 external
def m1_external(MS):
    rows = []
    scopes = [(t, [t]) for t in EXT] + [("MEAN5", EXT), ("MEAN4 without GR (AR, DA, DE, PL)", EXT4),
                                        ("MEAN9 (KO, JA, FI, HU + five unseen)", NINE),
                                        ("MEAN8 without GR", EIGHTX)]
    for sc, tg in scopes:
        b = mb(MS, tg, "SS:EN@quota")
        r = dict(scope=sc, targets=",".join(tg), method="English source + Step 1, quota at pibar (0.4273)",
                 macro_f1=b["macro_f1"], ci_lo=b["ci"][0], ci_hi=b["ci"][1], pred_pos_rate=b["rate"],
                 true_rate=float(np.mean([MS[t]["_T"].y.mean() for t in tg])),
                 auroc_en=float(np.mean([MS[t]["SS:EN@quota"]["auroc"] for t in tg])),
                 pame=mb(MS, tg, "PAME")["macro_f1"], en_s13=mb(MS, tg, "SS:EN@pibar")["macro_f1"],
                 greek_labels=GR_NOTE if "GR" in tg else "")
        for a, lab in [("PAME", "pame"), ("SS:EN@pibar", "ens13"), ("A6", "a6")]:
            pr = pm(MS, tg, a, "SS:EN@quota")
            r.update({f"{lab}_minus_enq": pr["diff"], f"{lab}_minus_enq_ci_lo": pr["ci"][0],
                      f"{lab}_minus_enq_ci_hi": pr["ci"][1], f"{lab}_minus_enq_p": pr["p"]})
        if all("PAME-L" in MS[t] for t in tg):
            pr = pm(MS, tg, "PAME-L", "SS:EN@quota")
            r.update(pamel=mb(MS, tg, "PAME-L")["macro_f1"], pamel_minus_enq=pr["diff"],
                     pamel_minus_enq_ci_lo=pr["ci"][0], pamel_minus_enq_ci_hi=pr["ci"][1], pamel_minus_enq_p=pr["p"],
                     pamel_note="conditional on the drawn label sets")
        rows.append(r)
    return pd.DataFrame(rows)


# ================================================================================================ regret
def fam(T, name):
    F = R4.family(T)
    if name == "main + dev-selected quota":
        F = F + [dsq(T)]
    elif name == "main + every single-source quota":
        F = F + [f"SS:{s}@quota" for s in T.S]
    return F


FAMILIES = ["main", "main + dev-selected quota", "main + every single-source quota"]


def regret(MS, TT):
    rows, srows, REG = [], [], {}
    for fn in FAMILIES:
        for t in NINE:
            T = TT[t]
            F = fam(T, fn)
            obs = {k: MS[t][k]["obs"].mean() for k in F}
            best = max(F, key=lambda k: obs[k])
            Rm = np.vstack([MS[t][k]["R"].mean(0) for k in F])
            best_b = Rm.max(0)
            order = sorted(F, key=lambda k: -obs[k])
            alias = {dss(T): "DEVSEL+S13", dsq(T): "DEVSEL-QUOTA"}
            for i, k in enumerate(F):
                REG[(fn, t, k)] = best_b - Rm[i]
                pr = pm(MS, [t], best, k) if k != best else None
                base = dict(family=fn, target=t, method_key=k, macro_f1=obs[k], best_method=best,
                            best_macro_f1=obs[best], regret=obs[best] - obs[k], rank=order.index(k) + 1,
                            n_family=len(F), p_best_minus_method=pr["p"] if pr else np.nan,
                            second_best=order[1], second_best_macro_f1=obs[order[1]])
                rows.append(base)
                if k in alias:
                    REG[(fn, t, alias[k])] = REG[(fn, t, k)]
                    rows.append({**base, "method_key": alias[k]})
    R = pd.DataFrame(rows)
    for fn in FAMILIES:
        Rf = R[R.family == fn]
        keys = ["PAME", "DEVSEL+S13", "DEVSEL-QUOTA", "A1", "A6", "NAIVE@0.5", "SS:EN@quota", "SS:EN@pibar",
                "SS:EN@0.5", "SS:TR@0.5"]
        for k in keys:
            q = Rf[Rf.method_key == k]
            if not len(q):
                continue
            out = dict(family=fn, method_key=k, n_targets=len(q))
            for nm_, sub in [("nine", NINE), ("study4", AGGL), ("ext5", EXT), ("ext4_noGR", EXT4),
                             ("eight_noGR", EIGHTX)]:
                qq = q[q.target.isin(sub)]
                full = len(qq) == len(sub)
                out[f"mean_regret_{nm_}"] = qq.regret.mean() if full else np.nan
                out[f"worst_regret_{nm_}"] = qq.regret.max() if full else np.nan
                out[f"worst_target_{nm_}"] = qq.loc[qq.regret.idxmax(), "target"] if full else ""
                out[f"n_best_{nm_}"] = int((qq.regret == 0).sum()) if full else np.nan
                out[f"best_on_{nm_}"] = ",".join(qq[qq.regret == 0].target) if full else ""
                if full and nm_ in ("nine", "study4", "ext5", "ext4_noGR"):
                    v = np.mean([REG[(fn, t, k)] for t in sub], 0)
                    out[f"mean_regret_{nm_}_ci_lo"], out[f"mean_regret_{nm_}_ci_hi"] = ci(v)
            out["mean_rank_nine"] = q["rank"].mean() if len(q) == len(NINE) else np.nan
            srows.append(out)
    return R, pd.DataFrame(srows)


# ================================================================================================ Greek sensitivity
GR_METHODS = [("PAME", "PAME (label-free)"), ("PAME-L", "PAME-L, N = 50"),
              ("SS:EN@pibar", "English + Steps 1,3 (matched anchor)"),
              ("SS:EN@quota", "English + Step 1, quota at pibar (r6)"), ("A1", "A1 (prior-free naive + Step 3)"),
              ("A6", "A6 (PAME score, quota at pibar)"), ("NAIVE@0.5", "naive ensemble at 0.5"),
              ("SS:EN@0.5", "English at 0.5"), ("SS:TR@0.5", "TR zero-shot (TR at 0.5)"),
              ("A03", "PAME, fixed anchor 0.3 (analysis only)")]
GR_SCOPES = [("MEAN5", EXT, "five unseen languages (Greek with release labels)"),
             ("MEAN4X", EXT4, "four unseen languages without Greek"),
             ("MEAN9", NINE, "nine targets (Greek with release labels)"),
             ("MEAN8X", EIGHTX, "eight targets without Greek"),
             ("MEAN8_PAMEL", PL8, "PAME-L targets (Greek with release labels)"),
             ("MEAN7X_PAMEL", PL7X, "PAME-L targets without Greek")]


def gr_sensitivity(MS, TT, B):
    srows, prows = [], []
    for sc, tg, desc in GR_SCOPES:
        for k, lab in GR_METHODS:
            if not all(k in MS[t] for t in tg):
                continue
            if sc.endswith("PAMEL") and k not in ("PAME", "PAME-L"):
                continue
            b = mb(MS, tg, k)
            srows.append(dict(scope=sc, description=desc, targets=",".join(tg), method_key=k, method=lab,
                              macro_f1=b["macro_f1"], ci_lo=b["ci"][0], ci_hi=b["ci"][1], pred_pos_rate=b["rate"],
                              true_rate=float(np.mean([MS[t]["_T"].y.mean() for t in tg])),
                              auroc=float(np.mean([MS[t][k]["auroc"] for t in tg])),
                              anchor_mean=float(np.mean([MS[t][k]["anchor"].mean() for t in tg]))
                              if "anchor" in MS[tg[0]][k] else np.nan,
                              greek_labels=GR_NOTE if "GR" in tg else ""))
        for a in ["PAME", "PAME-L", "A03"]:
            for b_, _ in GR_METHODS:
                if b_ == a or not all(a in MS[t] and b_ in MS[t] for t in tg):
                    continue
                if a == "A03" and b_ not in ("PAME", "SS:EN@pibar"):
                    continue
                if sc.endswith("PAMEL") and {a, b_} != {"PAME-L", "PAME"}:
                    continue
                if a == "PAME" and b_ in ("A03", "PAME-L"):     # reported once, as PAME-L - PAME and A03 - PAME
                    continue
                pr = pm(MS, tg, a, b_)
                prows.append(dict(scope=sc, targets=",".join(tg), method_a=a, method_b=b_, diff=pr["diff"],
                                  ci_lo=pr["ci"][0], ci_hi=pr["ci"][1], p_item=pr["p"],
                                  note="conditional on the drawn label sets" if "PAME-L" in (a, b_) else "",
                                  greek_labels=GR_NOTE if "GR" in tg else ""))
    # A4 secondary contrasts (same labels) and A5 joint view, without Greek
    a4 = []
    for sc, tg in [("MEAN5", EXT), ("MEAN4X", EXT4)]:
        for b_ in ["EN+S1-L", "A6-L", "NAIVEQ-L", "PAME", "SS:EN@pibar", "SS:EN@quota"]:
            pr = pm(MS, tg, "PAME-L", b_)
            a4.append(dict(scope=sc, contrast=f"PAME-L - {b_}", diff=pr["diff"], ci_lo=pr["ci"][0], ci_hi=pr["ci"][1],
                           p_item=pr["p"], inference="conditional on the drawn label sets"))
        JR = {t: R4.joint_rep(MS, t, ["PAME-L", "PAME", "SS:EN@pibar", "SS:EN@quota", "EN+S1-L"], B) for t in tg}
        L = np.mean([MS[x]["PAME-L"]["obs_draw"] for x in tg], 0)
        for b_ in ["PAME", "SS:EN@pibar", "SS:EN@quota", "EN+S1-L"]:
            C = (np.mean([MS[x][b_]["obs_draw"] for x in tg], 0) if "obs_draw" in MS[tg[0]][b_] else
                 np.mean([np.repeat(MS[x][b_]["obs"][:, None], R4.N_DRAWS, 1) for x in tg], 0))
            d = (L - C).ravel(); nw = int((d > 0).sum()); lo, hi = R4.wilson(nw, len(d))
            dj = np.mean([JR[x]["PAME-L"] - JR[x][b_] for x in tg], 0)
            a4.append(dict(scope=sc, contrast=f"PAME-L - {b_} (joint over items and label draws)", diff=float(d.mean()),
                           ci_lo=ci(dj)[0], ci_hi=ci(dj)[1], p_item=pval(dj), inference="unconditional (joint)",
                           single_draw_wins=nw / len(d), wilson95_lo=lo, wilson95_hi=hi))
    A4 = pd.DataFrame(a4)
    A4["greek_labels"] = np.where(A4.scope == "MEAN5", GR_NOTE, "")
    return pd.DataFrame(srows), pd.DataFrame(prows), A4


def gr_diagnosis(TE, BO, BR):
    """R5-B1 quantities without Greek: Turkish operating-point gain (bootstrap, oracle re-optimised per replicate:
    descriptive), shares of the gap to the best-source oracle (from T22_B1_external_sources.csv), displacement
    counts and the E4 label-shift counts (T22_B1_labelshift_seed.csv)."""
    B1 = pd.read_csv(TAB / "T22_B1_external_sources.csv")
    E4 = pd.read_csv(TAB / "T22_B1_labelshift_seed.csv")
    rows, chk = [], []
    for sc, tg in [("MEAN5", EXT), ("MEAN4X", EXT4)]:
        g = np.mean([np.mean([BR[t][f"TRor|{sd}"] - BR[t][f"TR05|{sd}"] for sd in SEEDS], 0) for t in tg], 0)
        go = float(np.mean([np.mean([BO[t][f"TRor|{sd}"] - BO[t][f"TR05|{sd}"] for sd in SEEDS]) for t in tg]))
        al = np.mean([np.mean([BR[t][f"Uor|{sd}"] - BR[t][f"PAME|{sd}"] for sd in SEEDS], 0) for t in tg], 0)
        alo = float(np.mean([np.mean([BO[t][f"Uor|{sd}"] - BO[t][f"PAME|{sd}"] for sd in SEEDS]) for t in tg]))
        q = B1[B1.target.isin(tg)]
        tr = q[q.source == "TR"]
        cells = q[q.source.isin(LANGS)]
        e = E4[(E4.set != "study") & E4.target.isin(tg)]
        rows.append(dict(scope=sc, targets=",".join(tg),
                         tr_mf1_05=float(tr.mf1_decision.mean()), tr_mf1_oracle=float(tr.mf1_oracle.mean()),
                         tr_op_gain=go, tr_op_gain_ci_lo=ci(g)[0], tr_op_gain_ci_hi=ci(g)[1],
                         tr_share_of_gap_to_best_source_oracle=float(tr.op_share_of_gap_to_best_source_oracle.mean()),
                         pame_anchor_loss=alo, pame_anchor_loss_ci_lo=ci(al)[0], pame_anchor_loss_ci_hi=ci(al)[1],
                         auroc_U=float(q[q.source == "PAME(U)"].auroc.mean()),
                         auroc_EN=float(q[q.source == "EN"].auroc.mean()),
                         pame_rate=float(q[q.source == "PAME(U)"].pred_rate.mean()),
                         true_rate=float(tr.true_rate.mean()),
                         cells=len(cells), cells_over=int((cells.direction == "over").sum()),
                         cells_under=int((cells.direction == "under").sum()),
                         cells_within=int((cells.direction == "within 0.05").sum()),
                         mean_abs_rate_gap=float(cells.displacement.abs().mean()),
                         e4_tests=len(e), ks_rejections=int((e.ks_p < 0.05).sum()), ks_mean=float(e.ks.mean()),
                         em_mae=float(e.em_abs_err.mean()), em_bound_hits=int(e.em_hit_bound.sum()),
                         bbse_mae=float(e.bbse_abs_err.mean()),
                         bbse_outside_01=int((~e.bbse_in_01.astype(bool)).sum()),
                         intervals="gain/anchor-loss CIs re-optimise the oracle per replicate: descriptive",
                         greek_labels=GR_NOTE if "GR" in tg else ""))
        if sc == "MEAN5":
            st = B1[(B1.target == "MEAN5")].set_index("source")
            for nm_, v, ref in [("TR op gain MEAN5", go, st.at["TR", "op_gain"]),
                                ("TR op gain CI low MEAN5", ci(g)[0], st.at["TR", "op_gain_ci_lo"]),
                                ("TR op gain CI high MEAN5", ci(g)[1], st.at["TR", "op_gain_ci_hi"]),
                                ("PAME anchor loss MEAN5", alo, st.at["PAME(U)", "op_gain"]),
                                ("PAME anchor loss CI low MEAN5", ci(al)[0], st.at["PAME(U)", "op_gain_ci_lo"]),
                                ("TR share of gap MEAN5", float(tr.op_share_of_gap_to_best_source_oracle.mean()),
                                 st.at["TR", "op_share_of_gap_to_best_source_oracle"])]:
                chk.append(dict(target="MEAN5", check=f"R5-B1 {nm_}", recomputed=v, stored=float(ref),
                                ok=bool(abs(v - float(ref)) <= 2e-6)))
    return pd.DataFrame(rows), chk


# ================================================================================================ anchor error
def anchor_error(store, TT):
    ev = pd.concat([pd.read_csv(ROOT / "data" / "external" / f, usecols=["id", "label", "lang", "split"],
                                dtype={"id": str}) for f in ["ext_eval.csv", "ext2_eval.csv"]])
    rows, draws = [], []
    for t in ["KO", "JA", "FI", "EN", "TR"] + EXT:
        T = TT[t]
        if t in EXT:
            pool = ev[(ev.lang == t) & (ev.split == "pool")].label.to_numpy(int)
            npop, ppop, src = len(pool), float(pool.mean()), "500-item pool from the training split (label-budget draws)"
            A = np.array([T.anchors[sd] for sd in SEEDS])
        else:
            nd = len(store.dev_y[t]); npop, ppop = nd, float(store.dev_y[t].mean())
            src = "development set of the same release (E14 draws)"
            A = np.array([T.anchors[sd] for sd in SEEDS])      # E14 stream, built by analyses_robustness.study_targets
        pit = float(T.y.mean())
        e = A - pit
        fpc = np.sqrt((npop - N_L) / (npop - 1))
        rows.append(dict(target=t, group="external" if t in EXT else "study", label_source=src,
                         n_population=npop, population_rate=ppop, test_rate=pit, population_minus_test=ppop - pit,
                         n_draws=A.size, anchor_mean=float(A.mean()), bias=float(e.mean()),
                         mean_abs_error=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                         draw_sd=float(A.std(ddof=1)), binomial_sd_iid=float(np.sqrt(ppop * (1 - ppop) / N_L)),
                         fpc=float(fpc), binomial_sd_with_fpc=float(np.sqrt(ppop * (1 - ppop) / N_L) * fpc),
                         share_abs_error_gt_005=float((np.abs(e) > 0.05).mean()),
                         share_abs_error_gt_010=float((np.abs(e) > 0.10).mean()),
                         label_free_anchor=T.pibar, label_free_abs_error=abs(T.pibar - pit),
                         greek_labels=GR_NOTE if t == "GR" else ""))
        for i, sd in enumerate(SEEDS):
            for j, a in enumerate(A[i]):
                draws.append(dict(target=t, seed=sd, draw=j, anchor=a, test_rate=pit, abs_error=abs(a - pit)))
    D = pd.DataFrame(rows)
    out = [D]
    for lab, sel in [("study (KO, JA, FI, EN)", ["KO", "JA", "FI", "EN"]), ("study (KO, JA, FI, EN, TR)",
                                                                           ["KO", "JA", "FI", "EN", "TR"]),
                     ("external (five)", EXT), ("external without GR (four)", EXT4)]:
        q = D[D.target.isin(sel)]
        dd = pd.DataFrame(draws); dd = dd[dd.target.isin(sel)]
        out.append(pd.DataFrame([dict(target=lab, group="summary", n_draws=len(dd),
                                      mean_abs_error=float(dd.abs_error.mean()),
                                      rmse=float(np.sqrt(((dd.anchor - dd.test_rate) ** 2).mean())),
                                      bias=float(q.bias.mean()), mean_abs_bias=float(q.bias.abs().mean()),
                                      draw_sd=float(q.draw_sd.mean()), binomial_sd_iid=float(q.binomial_sd_iid.mean()),
                                      fpc=float(q.fpc.mean()),
                                      population_minus_test_mean_abs=float(q.population_minus_test.abs().mean()),
                                      share_abs_error_gt_005=float((dd.abs_error > 0.05).mean()),
                                      share_abs_error_gt_010=float((dd.abs_error > 0.10).mean()),
                                      label_free_abs_error=float(q.label_free_abs_error.mean()),
                                      greek_labels=GR_NOTE if "GR" in sel else "")]))
    return pd.concat(out, ignore_index=True), pd.DataFrame(draws)


# ================================================================================================ provenance
def provenance():
    """Counts only. AR (strombergnlp/offenseval_2020): missing official ids and the rows that contain them; DE
    (philschmid/germeval18): rows containing embedded line breaks and the labels embedded in them; PL
    (ptaszynski/PolishCyberbullyingDataset): release counts against the expert and the official counts."""
    ex = ROOT / "data" / "external"
    rows = []

    def add(lang, item, value, source, note=""):
        rows.append(dict(lang=lang, item=item, value=value, source=source, note=note))

    for sp, lo, hi, off_n, off_pos in [("test", 8001, 10000, 2000, 402), ("train", 1, 8000, 8000, 1589)]:
        d = pd.read_parquet(ex / "offenseval2020" / f"ar_{sp}.parquet", columns=["original_id", "text", "subtask_a"])
        oid = d.original_id.astype(int).to_numpy()
        miss = sorted(set(range(lo, hi + 1)) - set(oid))
        merged = d[d.text.str.contains("\n")]
        emb = sum(len(re.findall(r"\n(\d{1,5})\t", x)) for x in merged.text)
        add("AR", f"{sp}: official items / release rows", f"{off_n} / {len(d)}",
            "Zampieri et al. (2020), Table 1; data/external/offenseval2020")
        add("AR", f"{sp}: official ids missing from the release", len(miss), "release original_id",
            f"ids {lo}-{hi}; {len(merged)} release rows contain embedded line breaks")
        add("AR", f"{sp}: official ids found embedded inside other release rows", emb, "release text (counts only)",
            "rows swallowed by a quote-character parsing error in the release (one row absorbs the next lines)")
        add("AR", f"{sp}: official OFF / release OFF", f"{off_pos} / {int(d.subtask_a.sum())}",
            "Zampieri et al. (2020), Table 1",
            f"implied OFF among the missing items: {off_pos - int(d.subtask_a.sum())} of {len(miss)} "
            f"({(off_pos - int(d.subtask_a.sum())) / max(len(miss), 1):.3f}) vs release rate {d.subtask_a.mean():.3f}")
    for sp, off_n, off_pos in [("test", 3532, 1202), ("train", 5009, 1688)]:
        d = pd.read_parquet(ex / "fresh" / f"de_{sp}.parquet", columns=["text", "binary"])
        tt = d.text.astype(str)
        merged = d[tt.str.contains("\n")]
        nl = int(merged.text.str.count("\n").sum())
        eo = int(sum(len(re.findall(r"\tOFFENSE\t", x)) for x in merged.text))
        eh = int(sum(len(re.findall(r"\tOTHER\t", x)) for x in merged.text))
        rel_off = int((d.binary == "OFFENSE").sum())
        add("DE", f"{sp}: official items / release rows", f"{off_n} / {len(d)}",
            "Wiegand et al. (2018), Table 1; philschmid/germeval18")
        add("DE", f"{sp}: release rows with embedded line breaks / embedded lines", f"{len(merged)} / {nl}",
            "release text (counts only)", "each embedded line is a further tweet with its own label columns")
        add("DE", f"{sp}: labels embedded in those rows (OFFENSE / OTHER)", f"{eo} / {eh}", "release text (counts only)",
            f"release OFFENSE {rel_off} + embedded {eo} = {rel_off + eo} (official {off_pos}); release OTHER "
            f"{int((d.binary == 'OTHER').sum())} + embedded {eh} = {int((d.binary == 'OTHER').sum()) + eh} "
            f"(official {off_n - off_pos})")
        if eo + eh:
            add("DE", f"{sp}: OFFENSE rate of the missing items vs the release", f"{eo / (eo + eh):.3f} vs "
                f"{rel_off / len(d):.3f}", "arithmetic")
    for sp, off_n, off_pos, exp_pos in [("test", 1000, 134, 189), ("train", 10041, 851, 1581)]:
        d = pd.read_parquet(ex / "fresh" / f"pl_{sp}.parquet", columns=["TEXT", "GENERAL TAG"])
        add("PL", f"{sp}: release rows / positives (GENERAL TAG = 1)", f"{len(d)} / {int(d['GENERAL TAG'].sum())}",
            "ptaszynski/PolishCyberbullyingDataset")
        add("PL", f"{sp}: expert re-annotation, items / harmful", f"{10038 if sp == 'train' else 1000} / {exp_pos}",
            "Ptaszynski et al. (2024), Data 9(1):1, doi 10.3390/data9010001, Table 13",
            "equals the release" if int(d["GENERAL TAG"].sum()) == exp_pos else "differs from the release")
        add("PL", f"{sp}: official PolEval 2019 Task 6 labels, items / harmful", f"{off_n} / {off_pos}",
            "Ptaszynski et al. (2024), Table 4 (original annotation); Ptaszynski et al. (2019)")
    ev2 = pd.read_csv(ex / "ext2_eval.csv", usecols=["id", "label", "lang", "split"], dtype={"id": str})
    q = ev2[(ev2.lang == "PL") & (ev2.split == "test")]
    add("PL", "test used after cleaning: items / positives", f"{len(q)} / {int(q.label.sum())}",
        "data/external/ext2_eval.csv", "39 exact duplicate texts removed (1 with a label conflict); T22_B5")
    return pd.DataFrame(rows)


# ================================================================================================ checks
def checks(MS, TT, B):
    out = []

    def chk(t, what, mine, ref, tol=2e-6):
        if " CI " in f" {what} " and B != 10000:
            return
        out.append(dict(target=t, check=what, recomputed=float(mine), stored=float(ref),
                        ok=bool(abs(float(mine) - float(ref)) <= tol)))

    A2 = pd.read_csv(TAB / "T21_A2_summary.csv")
    for _, r in A2.iterrows():
        tg = r.targets.split(",")
        b = mb(MS, tg, r.method_key)
        chk(r.scope, f"A2 {r.method_key} Macro-F1", b["macro_f1"], r.macro_f1)
        chk(r.scope, f"A2 {r.method_key} CI low", b["ci"][0], r.ci_lo)
        chk(r.scope, f"A2 {r.method_key} CI high", b["ci"][1], r.ci_hi)
    P2r = pd.read_csv(TAB / "T21_A2_paired.csv")
    for _, r in P2r[P2r.scope.isin(["MEAN5", "MEAN9", "MEAN4", "MEAN8"])].iterrows():
        pr = pm(MS, r.targets.split(","), r.method_a, r.method_b)
        chk(r.scope, f"A2 paired {r.method_a} - {r.method_b} diff", pr["diff"], r["diff"])
        chk(r.scope, f"A2 paired {r.method_a} - {r.method_b} CI low", pr["ci"][0], r.ci_lo)
        chk(r.scope, f"A2 paired {r.method_a} - {r.method_b} p", pr["p"], r.p_item, 2e-6)
    M2 = pd.read_csv(TAB / "T22_B2_mechanism.csv")
    for t in AGGL + ["MEAN4"]:
        q = M2[(M2.target == t) & (M2.key == "ENQ")].iloc[0]
        tg = AGGL if t == "MEAN4" else [t]
        b = mb(MS, tg, "SS:EN@quota")
        chk(t, "R5-B2 ENQ Macro-F1", b["macro_f1"], q.value)
        chk(t, "R5-B2 ENQ CI low", b["ci"][0], q.ci_lo)
        chk(t, "R5-B2 ENQ CI high", b["ci"][1], q.ci_hi)
    C2 = pd.read_csv(TAB / "T22_B2_decomposition.csv")
    q = C2[(C2.target == "MEAN4") & C2.contrast.str.startswith("ranking at the common quota")].iloc[0]
    pr = pm(MS, AGGL, "A6", "SS:EN@quota")
    chk("MEAN4", "R5-B2 U quota - English quota diff", pr["diff"], q["diff"])
    chk("MEAN4", "R5-B2 U quota - English quota CI low", pr["ci"][0], q.ci_lo)
    chk("MEAN4", "R5-B2 U quota - English quota CI high", pr["ci"][1], q.ci_hi)
    q = C2[(C2.target == "MEAN4") & C2.contrast.str.startswith("plug-in vs quota on English")].iloc[0]
    pr = pm(MS, AGGL, "SS:EN@pibar", "SS:EN@quota")
    chk("MEAN4", "R5-B2 English plug-in - quota diff", pr["diff"], q["diff"])
    chk("MEAN4", "R5-B2 English plug-in - quota CI low", pr["ci"][0], q.ci_lo)
    B6 = pd.read_csv(TAB / "T22_B6_anchor03.csv")
    for _, r in B6.iterrows():
        tg = {"MEAN2 (DE, PL)": EXT2, "MEAN5": EXT}.get(r.scope, [r.scope])
        if r.contrast == "PAME with fixed anchor 0.3":
            b = mb(MS, tg, "A03")
            chk(r.scope, "R5-B6 anchor 0.3 Macro-F1", b["macro_f1"], r.value)
            chk(r.scope, "R5-B6 anchor 0.3 CI low", b["ci"][0], r.ci_lo)
        else:
            pr = pm(MS, tg, "A03", "PAME" if "PAME" in r.contrast else "SS:EN@pibar")
            chk(r.scope, f"R5-B6 {r.contrast} diff", pr["diff"], r.value)
            chk(r.scope, f"R5-B6 {r.contrast} CI high", pr["ci"][1], r.ci_hi)
    E14 = pd.read_csv(TAB / "T18_E14_anchor_labels.csv")
    for t in ["KO", "JA", "FI", "EN", "TR"]:
        e = E14[(E14.target == t) & (E14.N == N_L)]
        chk(t, "E14 N=50 anchor mean", np.mean([TT[t].anchors[sd] for sd in SEEDS]), e.anchor_mean.iloc[0])
    return out


def checks_regret(Rsum):
    out = []
    ref = pd.read_csv(TAB / "T21_A3_regret_summary.csv")
    ref = ref[ref.family == "main"].set_index("method_key")
    mine = Rsum[Rsum.family == "main"].set_index("method_key")
    for k in ["PAME", "DEVSEL+S13", "A1", "A6", "NAIVE@0.5"]:
        for c, c2 in [("mean_regret_nine", "mean_regret"), ("worst_regret_nine", "worst_regret"),
                      ("mean_regret_study4", "mean_regret_study4"), ("mean_regret_ext5", "mean_regret_ext5"),
                      ("mean_regret_nine_ci_lo", "mean_regret_boot_ci_lo"),
                      ("mean_regret_nine_ci_hi", "mean_regret_boot_ci_hi")]:
            v, r = float(mine.at[k, c]), float(ref.at[k, c2])
            out.append(dict(target="nine", check=f"A3 main {k} {c2}", recomputed=v, stored=r, ok=bool(abs(v - r) <= 2e-6)))
    return out


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    a = ap.parse_args(argv)
    B = a.B
    store = P2.load_store(False)
    log("store loaded")
    TS = R4.study_targets(store)
    TE1, _ = R4.external_targets(store, "ext1")
    TE2, _ = R4.external_targets(store, "ext2")
    TE = {**TE1, **TE2}
    TT = {**TS, **TE}
    log("targets built; dev-selected sources:", {t: T.bl for t, T in TT.items()})
    order = sorted(NINE + ["EN", "TR"], key=lambda t: -TT[t].n)
    MS = {}
    with ProcessPoolExecutor(max_workers=min(len(order) + len(EXT), os.cpu_count() or 1)) as ex:
        futs = {t: ex.submit(_worker, TT[t], B) for t in order}
        fb1 = {t: ex.submit(_b1_worker, TE[t], B) for t in EXT}
        for t in NINE + ["EN", "TR"]:
            M = futs[t].result(); M["_T"] = TT[t]; MS[t] = M
            log(f"{t}: {len(M) - 1} methods bootstrapped (n = {TT[t].n})")
        BO, BR = {}, {}
        for t in EXT:
            BO[t], BR[t] = fb1[t].result()
    CH = checks(MS, TT, B)
    # ---- M1
    S1 = m1_study(MS, TT); S1.round(6).to_csv(TAB / "T23_M1_study_panelB.csv", index=False)
    H = holm21(MS); H.round(6).to_csv(TAB / "T23_M1_holm21.csv", index=False)
    SQ = single_source_quota(MS, TT); SQ.round(6).to_csv(TAB / "T23_M1_single_source_quota.csv", index=False)
    BG = best_quota_gain(MS, TT); BG.round(6).to_csv(TAB / "T23_M1_best_quota_gain.csv", index=False)
    LR = pd.concat([lf_ranking(MS, AGGL, "MEAN4 study"), lf_ranking(MS, EXT, "MEAN5 external"),
                    lf_ranking(MS, EXT4, "MEAN4X external without GR")], ignore_index=True)
    LR.round(6).to_csv(TAB / "T23_M1_labelfree_ranking.csv", index=False)
    X1 = m1_external(MS); X1.round(6).to_csv(TAB / "T23_M1_external.csv", index=False)
    RG, RS = regret(MS, TT)
    RG.round(6).to_csv(TAB / "T23_M1_regret.csv", index=False)
    RS.round(6).to_csv(TAB / "T23_M1_regret_summary.csv", index=False)
    CH += checks_regret(RS)
    F4 = []
    for t in STUDY + ["MEAN4"]:
        tg = AGGL if t == "MEAN4" else [t]
        for k in ["PAME", "SS:EN@quota" if t in AGGL + ["MEAN4"] else dsq(TT[t]),
                  "SS:EN@pibar" if t in AGGL + ["MEAN4"] else dss(TT[t])]:
            b = mb(MS, tg, k)
            F4.append(dict(panel="b" if t == "MEAN4" else "a", target=t, method_key=k, macro_f1=b["macro_f1"],
                           ci_lo=b["ci"][0], ci_hi=b["ci"][1], interval="stratified item bootstrap B = 10000"
                           if t == "MEAN4" else "item bootstrap B = 10000 (quota keeps k; plug-in re-run)"))
    pd.DataFrame(F4).round(6).to_csv(TAB / "T23_M1_figure4.csv", index=False)
    log("M1 done")
    # ---- Greek sensitivity
    GS, GP, GA = gr_sensitivity(MS, TT, B)
    GS.round(6).to_csv(TAB / "T23_noGR_summary.csv", index=False)
    GP.round(6).to_csv(TAB / "T23_noGR_paired.csv", index=False)
    GA.round(6).to_csv(TAB / "T23_noGR_label_budget.csv", index=False)
    GD, ch = gr_diagnosis(TE, BO, BR)
    CH += ch
    GD.round(6).to_csv(TAB / "T23_noGR_diagnosis.csv", index=False)
    log("Greek sensitivity done")
    # ---- anchor error, provenance
    AE, AD = anchor_error(store, TT)
    AE.round(6).to_csv(TAB / "T23_anchor_error.csv", index=False)
    AD.round(6).to_csv(TAB / "T23_anchor_error_draws.csv", index=False)
    PV = provenance(); PV.to_csv(TAB / "T23_provenance_counts.csv", index=False)
    C = pd.DataFrame(CH); C.round(8).to_csv(TAB / "T23_reproduction_checks.csv", index=False)
    bad = C[~C.ok]
    if B == 10000:
        assert not len(bad), bad.to_string()
    elif len(bad):
        log(f"B = {B}: {len(bad)} checks off (CIs/p need B = 10000):", sorted(set(bad.check))[:12])
    log(f"reproduction checks: {len(C)} values, all within tolerance")
    write_report(dict(S1=S1, H=H, SQ=SQ, BG=BG, LR=LR, X1=X1, RG=RG, RS=RS, GS=GS, GP=GP, GA=GA, GD=GD, AE=AE, PV=PV, C=C,
                      B=B, TT=TT))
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


NM = {"PAME": "PAME", "PAME-L": "PAME-L (N = 50)", "SS:EN@pibar": "English + Steps 1,3", "SS:EN@quota":
      "English + Step 1, quota at pibar", "A1": "A1 (prior-free naive + Step 3)", "A6": "A6 (U, quota at pibar)",
      "NAIVE@0.5": "naive ensemble at 0.5", "SS:EN@0.5": "English at 0.5", "SS:TR@0.5": "TR zero-shot",
      "A03": "PAME, fixed anchor 0.3", "DEVSEL+S13": "dev-selected source + Steps 1,3",
      "DEVSEL-QUOTA": "dev-selected source, quota at pibar", "EN+S1-L": "English + Step 1 (same 50 labels)",
      "A6-L": "U quota at pi_hat (same labels)", "NAIVEQ-L": "naive quota at pi_hat (same labels)",
      "MAJ@0.5": "majority vote"}


def nm(k):
    if k in NM:
        return NM[k]
    if k.startswith("SS:"):
        s, an = k[3:].split("@")
        return {"0.5": f"{s} at 0.5", "pibar": f"{s} + Steps 1,3", "own": f"{s} + Steps 1,3 (own rate)",
                "quota": f"{s} + Step 1, quota"}[an]
    return k


def write_report(D):
    S1, H, SQ, BG, LR, X1, RG, RS, GS, GP, GA, GD, AE, PV, C, B, TT = (D[k] for k in
        ["S1", "H", "SQ", "BG", "LR", "X1", "RG", "RS", "GS", "GP", "GA", "GD", "AE", "PV", "C", "B", "TT"])
    gp = pd.read_csv(TAB / "T23_greek_provenance.csv")
    L = ["# Greek-sensitivity analyses: data provenance, English-quota comparator, Greek sensitivity, anchor error "
         "(auto-generated by src/analyses_greek_sensitivity.py)\n",
         f"CPU only, saved predictions only. Bootstrap B = {B} item resamples wherever a CI or p-value is given; run "
         f"time {time.time() - T0:.0f} s; master seed {RNG_SEED}. src/pame.py, src/pame_supplementary.py, "
         "src/pame_external.py, src/analyses_robustness.py and src/analyses_external_diagnosis.py are imported, not modified; no existing "
         "file is changed. Every number below is read from the T23_*.csv files written in the same run. Targets, "
         "methods and item-resample streams are those of analyses_robustness, so the stored R4/R5 rows are reproduced (checks "
         "at the end); the new rows use the same resamples. Step 3 is re-run in every replicate for every plug-in row; "
         "quota rows keep k = round(pibar_t n). Means over targets: stratified bootstrap (replicate-wise mean). "
         "p = two-sided bootstrap sign test (count + 1)/(B + 1).\n"]

    # ---------------- Greek gold
    L += ["## 1. Greek test labels (T23_greek_provenance.csv; src/check_greek_labels.py)\n",
          "**The official Greek test gold could not be obtained.** " + gp[gp.item == "official Greek test gold"].source.iloc[0] + ".\n",
          "| item | value | source / note |", "|---|---|---|"]
    for _, r in gp.iterrows():
        if r["item"] == "official Greek test gold":
            continue
        L.append(f"| {r['item']} | {r['value']} | {r['source']}" + (f"; {r['note']}" if isinstance(r['note'], str)
                                                                    and r['note'] else "") + " |")
    L += ["", "The release's own label file (aligned by official id to all 1,544 test items) holds the 242 OFF labels, "
          "so the conversion is faithful; the leaderboard arithmetic shows that the scoring gold had 425 OFF. "
          "Consequence (brief, branch 'gold not obtainable'): Greek is kept and labelled everywhere as: *" + GR_NOTE +
          "*; four-language summaries without Greek are given in Section 3.\n"]

    # ---------------- M1 study
    s = S1.set_index("scope")
    L += ["## 2. English-quota comparator (M1)\n",
          "### 2a. Table 12 Panel B row (T23_M1_study_panelB.csv)\n",
          "Row: the development-selected single source (English on KO, JA, FI, HU; Japanese on EN and TR) with Step 1, "
          "cut as a quota at PAME's anchor pibar_t (top round(pibar_t n) items). Δ = PAME − row; * unadjusted "
          "p < 0.05 (paired item bootstrap).\n",
          "| | KO | JA | FI | HU | EN | TR | Mean (4) [95% CI] | Δ Mean (4) [95% CI], p |", "|---|---|---|---|---|---|---|---|---|"]
    cells = [f"{s.at[t, 'macro_f1']:.3f} ({s.at[t, 'diff_pame_minus_row']:+.3f}{s.at[t, 'mark']})" for t in STUDY]
    m4 = s.loc["MEAN4"]
    L.append("| Development-selected single source, quota at pibar_t | " + " | ".join(cells) +
             f" | {m4.macro_f1:.3f} [{m4.ci_lo:.3f}, {m4.ci_hi:.3f}] | {m4.diff_pame_minus_row:+.3f} "
             f"[{m4.d_ci_lo:+.3f}, {m4.d_ci_hi:+.3f}], {fp(m4.p_item)} |")
    L += ["", "Per target: " + "; ".join(
        f"{t} ({s.at[t, 'dev_selected_source']}) {s.at[t, 'macro_f1']:.3f} [{s.at[t, 'ci_lo']:.3f}, {s.at[t, 'ci_hi']:.3f}], "
        f"PAME − row {s.at[t, 'diff_pame_minus_row']:+.3f} [{s.at[t, 'd_ci_lo']:+.3f}, {s.at[t, 'd_ci_hi']:+.3f}], "
        f"p {fp(s.at[t, 'p_item'])}" for t in STUDY) + ".\n",
          f"Four-target mean: PAME {m4.pame:.3f} vs {m4.macro_f1:.3f}; Δ {m4.diff_pame_minus_row:+.3f} "
          f"[{m4.d_ci_lo:+.3f}, {m4.d_ci_hi:+.3f}], p = {fp(m4.p_item)}. Same source with the plug-in rule minus its "
          f"quota: {m4.plugin_minus_quota_same_source:+.3f} [{m4.pq_ci_lo:+.3f}, {m4.pq_ci_hi:+.3f}] (p {fp(m4.pq_p)}); "
          f"A6 (U, quota) minus the English quota (ranking at the common quota): {m4.a6_minus_row:+.3f} "
          f"[{m4.a6_ci_lo:+.3f}, {m4.a6_ci_hi:+.3f}] (p {fp(m4.a6_p)}).\n"]
    m5 = s.loc["MEAN5 (KO, JA, FI, HU, EN)"]
    L += [f"Five study targets incl. EN (EN: Japanese quota): row {m5.macro_f1:.3f} [{m5.ci_lo:.3f}, {m5.ci_hi:.3f}], "
          f"PAME {m5.pame:.3f}, Δ {m5.diff_pame_minus_row:+.3f} [{m5.d_ci_lo:+.3f}, {m5.d_ci_hi:+.3f}], "
          f"p {fp(m5.p_item)}.\n"]
    L += ["### 2b. Holm over the four-target contrasts (T23_M1_holm21.csv)\n",
          "The 20 contrasts named in the Table 12 caption (15 rows of Table 12 with a Δ Mean (4) interval and the five "
          "own-rate rows of Table E6; p read from T18_E3 / T18_E10 / T18_E11) plus the new row, Holm m = 21.\n",
          "| panel | contrast | Δ [95% CI] | p | p Holm (m = 21) | significant (unadj. / Holm) |", "|---|---|---|---|---|---|"]
    for _, r in H.iterrows():
        L.append(f"| {r.panel} | {r.contrast} | {r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {fp(r.p_item)} | "
                 f"{fp(r.p_holm_m21)} | {'yes' if r.significant_unadjusted else 'no'} / "
                 f"{'yes' if r.significant_holm_m21 else 'no'} |")
    L += ["", f"Decisions changed by Holm (m = 21): {int(H.decision_changed_by_holm.sum())}.\n"]
    L += ["### 2c. Every single source cut as a quota, study targets (T23_M1_single_source_quota.csv)\n",
          "| target | " + " | ".join(f"{x} quota / plug-in" for x in LANGS) + " | best quota source (oracle) |",
          "|---|" + "---|" * (len(LANGS) + 1)]
    for t in STUDY:
        q = SQ[SQ.target == t].set_index("source")
        L.append(f"| {t} | " + " | ".join((f"**{q.at[x, 'quota_macro_f1']:.3f}**" if q.at[x, 'dev_selected'] else
                                           f"{q.at[x, 'quota_macro_f1']:.3f}") + f" / {q.at[x, 'plugin_macro_f1']:.3f}"
                                          if x in q.index else "—" for x in LANGS) +
                 f" | {q[q.best_quota_source_on_target_oracle].index[0]} "
                 f"({q[q.best_quota_source_on_target_oracle].quota_macro_f1.iloc[0]:.3f}) |")
    bq = SQ[SQ.best_quota_source_on_target_oracle & SQ.target.isin(AGGL)]
    L += ["", f"Bold: development-selected source. Oracle-chosen best quota source per target (test labels; analysis "
              f"only), arithmetic Mean (4): {bq.quota_macro_f1.mean():.3f} (PAME {SQ[SQ.target.isin(AGGL)].groupby('target').pame.first().mean():.3f}).\n"]
    L += ["Gain of PAME over the best single source cut as a quota (T23_M1_best_quota_gain.csv):\n",
          "| scope | comparator | sources | comparator Macro-F1 | PAME | Δ [95% CI] | p |", "|---|---|---|---|---|---|---|"]
    for _, r in BG.iterrows():
        L.append(f"| {r.scope} | {r.comparator} | {r.sources} | {f3(r.comparator_macro_f1)} | {r.pame:.3f} | "
                 f"{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {fp(r.p_item)} |")
    L.append("")
    L += ["### 2d. Label-free comparators ranked by the mean (T23_M1_labelfree_ranking.csv)\n"]
    for sc in LR.scope.unique():
        q = LR[LR.scope == sc].head(8)
        L += [f"{sc}: " + "; ".join(f"{int(r['rank'])}. {nm(r.method_key)} {r.macro_f1:.3f}" +
                                   (f" (PAME − row {r.pame_minus_row:+.3f} [{r.d_ci_lo:+.3f}, {r.d_ci_hi:+.3f}], "
                                    f"p {fp(r.p_item)})" if r.method_key != "PAME" else "")
                                   for _, r in q.iterrows()) + ".\n"]
    L += ["### 2e. External sets (T23_M1_external.csv)\n",
          "| scope | English quota [95% CI] | PAME | English + Steps 1,3 | PAME − quota [95% CI], p | English + Steps 1,3 − quota [95% CI], p | PAME-L − quota [95% CI], p |",
          "|---|---|---|---|---|---|---|"]
    for _, r in X1.iterrows():
        pl = (f"{r.pamel_minus_enq:+.3f} [{r.pamel_minus_enq_ci_lo:+.3f}, {r.pamel_minus_enq_ci_hi:+.3f}], "
              f"{fp(r.pamel_minus_enq_p)}") if not pd.isna(r.get("pamel_minus_enq", np.nan)) else "—"
        L.append(f"| {r.scope} | {r.macro_f1:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {r.pame:.3f} | {r.en_s13:.3f} | "
                 f"{r.pame_minus_enq:+.3f} [{r.pame_minus_enq_ci_lo:+.3f}, {r.pame_minus_enq_ci_hi:+.3f}], "
                 f"{fp(r.pame_minus_enq_p)} | {r.ens13_minus_enq:+.3f} [{r.ens13_minus_enq_ci_lo:+.3f}, "
                 f"{r.ens13_minus_enq_ci_hi:+.3f}], {fp(r.ens13_minus_enq_p)} | {pl} |")
    L += ["", "GR rows and every mean containing GR use the " + GR_NOTE + ". PAME-L contrasts are conditional on the "
          "drawn label sets.\n"]
    L += ["### 2f. Regret families (T23_M1_regret*.csv)\n",
          "Families: 'main' = R4-A3 / Table G7 (PAME, A1, A6, naive ensemble at 0.5, every source at 0.5 and with Steps "
          "1,3 at pibar_t); '+ dev-selected quota' adds the development-selected source cut as a quota at pibar_t; "
          "'+ every single-source quota' adds the quota of every source. Regret = best family member on the target − "
          "method (descriptive; CI: replicate-wise family maximum, biased upwards).\n",
          "| family | method | mean regret, 4 study [CI] | worst, 4 study | mean regret, 5 external [CI] | worst, 5 external | mean, 4 external without GR | mean, nine [CI] | best on |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in RS.iterrows():
        if r.method_key not in ("PAME", "DEVSEL+S13", "DEVSEL-QUOTA", "A1", "A6", "NAIVE@0.5"):
            continue
        L.append(f"| {r.family} | {nm(r.method_key)} | {r.mean_regret_study4:.3f} [{r.mean_regret_study4_ci_lo:.3f}, "
                 f"{r.mean_regret_study4_ci_hi:.3f}] | {r.worst_regret_study4:.3f} ({r.worst_target_study4}) | "
                 f"{r.mean_regret_ext5:.3f} [{r.mean_regret_ext5_ci_lo:.3f}, {r.mean_regret_ext5_ci_hi:.3f}] | "
                 f"{r.worst_regret_ext5:.3f} ({r.worst_target_ext5}) | {r.mean_regret_ext4_noGR:.3f} | "
                 f"{r.mean_regret_nine:.3f} [{r.mean_regret_nine_ci_lo:.3f}, {r.mean_regret_nine_ci_hi:.3f}] | "
                 f"{r.best_on_nine or '—'} |")
    L += ["", "Best member per target (PAME rank / family size):\n", "| target | " + " | ".join(FAMILIES) + " |",
          "|---|---|---|---|"]
    for t in NINE:
        cells = []
        for fn in FAMILIES:
            q = RG[(RG.family == fn) & (RG.target == t)]
            p_ = q[q.method_key == "PAME"].iloc[0]
            cells.append(f"{nm(p_.best_method)} {p_.best_macro_f1:.3f}; PAME {int(p_['rank'])}/{int(p_.n_family)}")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    L.append("")

    # ---------------- Greek sensitivity
    L += ["## 3. Sensitivity without Greek (T23_noGR_*.csv)\n",
          "| method | five languages (GR release labels) [95% CI] | four without GR [95% CI] | nine targets [95% CI] | eight without GR [95% CI] |",
          "|---|---|---|---|---|"]
    for k, _ in GR_METHODS:
        cells = []
        for sc in ["MEAN5", "MEAN4X", "MEAN9", "MEAN8X"]:
            q = GS[(GS.scope == sc) & (GS.method_key == k)]
            if k == "PAME-L" and sc in ("MEAN9", "MEAN8X"):
                q = GS[(GS.scope == ("MEAN8_PAMEL" if sc == "MEAN9" else "MEAN7X_PAMEL")) & (GS.method_key == k)]
            cells.append(f"{q.macro_f1.iloc[0]:.3f} [{q.ci_lo.iloc[0]:.3f}, {q.ci_hi.iloc[0]:.3f}]" +
                         (" (PAME-L targets)" if k == "PAME-L" and sc in ("MEAN9", "MEAN8X") else "") if len(q) else "—")
        L.append(f"| {nm(k)} | " + " | ".join(cells) + " |")
    L += ["", "Paired differences (row − column; stratified bootstrap):\n",
          "| contrast | five languages | four without GR | nine targets | eight without GR |", "|---|---|---|---|---|"]
    for (a_, b_), _ in GP.groupby(["method_a", "method_b"], sort=False):
        cells = []
        for sc in ["MEAN5", "MEAN4X", "MEAN9", "MEAN8X"]:
            scx = sc
            if (a_, b_) == ("PAME-L", "PAME") and sc in ("MEAN9", "MEAN8X"):
                scx = "MEAN8_PAMEL" if sc == "MEAN9" else "MEAN7X_PAMEL"
            q = GP[(GP.scope == scx) & (GP.method_a == a_) & (GP.method_b == b_)]
            cells.append(f"{q['diff'].iloc[0]:+.3f} [{q.ci_lo.iloc[0]:+.3f}, {q.ci_hi.iloc[0]:+.3f}], p {fp(q.p_item.iloc[0])}"
                         if len(q) else "—")
        L.append(f"| {nm(a_)} − {nm(b_)} | " + " | ".join(cells) + " |")
    L += ["", "PAME-L − PAME in the nine/eight columns: over the PAME-L targets (eight with GR: KO, JA, FI + five; "
          "seven without GR). PAME-L contrasts conditional on the drawn label sets.\n",
          "Label budget without Greek (T23_noGR_label_budget.csv):\n",
          "| scope | contrast | Δ [95% CI] | p | single-draw wins [Wilson 95%] |", "|---|---|---|---|---|"]
    for _, r in GA.iterrows():
        w = (f"{r.single_draw_wins:.2f} [{r.wilson95_lo:.2f}, {r.wilson95_hi:.2f}]"
             if not pd.isna(r.get("single_draw_wins", np.nan)) else "")
        L.append(f"| {r.scope} | {r.contrast.replace('SS:EN@pibar', 'English + Steps 1,3').replace('SS:EN@quota', 'English quota')} | "
                 f"{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {fp(r.p_item)} | {w} |")
    L += ["", "Diagnosis without Greek (T23_noGR_diagnosis.csv; R5-B1 definitions):\n",
          "| scope | TR gain oracle − 0.5 [CI, descriptive] | TR share of gap to best-source oracle | PAME anchor loss [CI, descriptive] | AUROC U / EN | PAME rate / true rate | cells over / under / within | mean abs rate gap | KS rejections | EM bound hits | BBSE outside [0,1] |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in GD.iterrows():
        L.append(f"| {r.scope} | {r.tr_op_gain:+.3f} [{r.tr_op_gain_ci_lo:+.3f}, {r.tr_op_gain_ci_hi:+.3f}] | "
                 f"{100 * r.tr_share_of_gap_to_best_source_oracle:.1f}% | {r.pame_anchor_loss:+.3f} "
                 f"[{r.pame_anchor_loss_ci_lo:+.3f}, {r.pame_anchor_loss_ci_hi:+.3f}] | {r.auroc_U:.3f} / {r.auroc_EN:.3f} | "
                 f"{r.pame_rate:.3f} / {r.true_rate:.3f} | {r.cells_over} / {r.cells_under} / {r.cells_within} | "
                 f"{r.mean_abs_rate_gap:.3f} | {r.ks_rejections}/{r.e4_tests} | {r.em_bound_hits} | {r.bbse_outside_01} |")
    L.append("")

    # ---------------- anchor error
    L += ["## 4. Anchor error of the 50 labels (T23_anchor_error*.csv)\n",
          "Existing draws only: study targets = the E14 draws of N = 50 development items (20 draws x 3 seeds; same "
          "streams as T18_E14), external targets = the label-budget draws of N = 50 pool items (R4/T19/T20). Error = "
          "pi_hat − test rate. fpc = sqrt((N_pop − 50)/(N_pop − 1)).\n",
          "| target | labels drawn from | N_pop | population rate | test rate | mean anchor | bias | mean abs error | draw SD | binomial SD (iid) | fpc | share abs error > 0.05 | label-free abs error |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in AE[AE.group != "summary"].iterrows():
        L.append(f"| {r.target} | {'dev (same release)' if r.group == 'study' else 'training pool'} | "
                 f"{int(r.n_population)} | {r.population_rate:.3f} | {r.test_rate:.3f} | {r.anchor_mean:.3f} | "
                 f"{r.bias:+.3f} | {r.mean_abs_error:.3f} | {r.draw_sd:.3f} | {r.binomial_sd_iid:.3f} | {r.fpc:.2f} | "
                 f"{r.share_abs_error_gt_005:.2f} | {r.label_free_abs_error:.3f} |")
    L += ["", "| group | draws | mean abs error | RMSE | mean bias | mean abs bias | mean draw SD | mean binomial SD | mean fpc | mean abs population − test gap | share abs error > 0.05 | > 0.10 | label-free abs error |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in AE[AE.group == "summary"].iterrows():
        L.append(f"| {r.target} | {int(r.n_draws)} | {r.mean_abs_error:.3f} | {r.rmse:.3f} | {r.bias:+.3f} | "
                 f"{r.mean_abs_bias:.3f} | {r.draw_sd:.3f} | {r.binomial_sd_iid:.3f} | {r.fpc:.2f} | "
                 f"{r.population_minus_test_mean_abs:.3f} | {r.share_abs_error_gt_005:.2f} | "
                 f"{r.share_abs_error_gt_010:.2f} | {r.label_free_abs_error:.3f} |")
    L += ["", "GR rows use the " + GR_NOTE + ".\n"]

    # ---------------- provenance
    L += ["## 5. Provenance of the AR, DE and PL releases (T23_provenance_counts.csv)\n",
          "Counts only (texts read into memory, never printed or written).\n",
          "| lang | item | value | source | note |", "|---|---|---|---|---|"]
    for _, r in PV.iterrows():
        L.append(f"| {r.lang} | {r['item']} | {r.value} | {r.source} | {r.note if isinstance(r.note, str) else ''} |")
    L.append("")

    # ---------------- checks
    L += ["## Reproduction checks (T23_reproduction_checks.csv)\n",
          f"{len(C)} recomputed values compared with stored tables: every row of T21_A2_summary.csv (Macro-F1 and "
          "CI), the MEAN4/5/8/9 rows of T21_A2_paired.csv, the main regret family of T21_A3_regret_summary.csv "
          "(incl. CI), the English quota rows and two contrasts of T22_B2, the fixed-anchor-0.3 rows of T22_B6, "
          "the R5-B1 Turkish gain and anchor loss, and the E14 anchor means. All within tolerance (2e-6).\n",
          "## Inputs and hashes\n",
          f"- src/analyses_greek_sensitivity.py SHA-256 {sha(Path(__file__))}",
          f"- src/check_greek_labels.py {sha(Path(__file__).parent / 'check_greek_labels.py')}",
          f"- src/pame.py {sha(Path(P2.__file__))}; src/pame_supplementary.py {sha(Path(PX.__file__))}; "
          f"src/pame_external.py {sha(Path(PE.__file__))}; src/analyses_robustness.py {sha(Path(R4.__file__))}; "
          f"src/analyses_external_diagnosis.py {sha(Path(R5.__file__))}",
          "- dev-selected single source: " + ", ".join(f"{t} {T.bl}" for t, T in TT.items())]
    (TAB / "GREEK_SENSITIVITY_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
