"""Build every manuscript table from outputs/predictions + outputs/logs + data, with bootstrap CIs and paired tests.

  python src/build_tables.py

Writes outputs/tables/*.csv, outputs/tables/all_cells.json (every cell present + every contrast and ratio; source for
the manuscript text) and outputs/tables/REPORT.md. Safe on partial outputs (cells without runs print as '—' in the CSV
files and in REPORT.md) and re-runnable unchanged when all runs exist. Model / condition / train_sources strings are
exactly those written by src/train_encoder.py (jobs in run_all.py and run_extra.py), src/translate_test.py,
src/frozen_probe.py and src/import_gemma.py. Runs are identified by run_id only (never by file modification time), so
the single-source runs that run_extra.py retrains under identical run_ids simply replace the earlier ones.
Statistics: see src/tables_utils.py (B bootstrap resamples of test items per language, shared by all cells of a
language -> paired differences; Macro-F1 mean ± sd over seeds with few-shot draws averaged within seed first;
two-level seed x item bootstrap and seed-level paired t-test as sensitivity analyses of every contrast).
T17 (PAME) is produced by src/pame.py and only copied into REPORT.md here.
"""
import json
import re
import time
import warnings

import numpy as np
import pandas as pd

from common import FEWSHOT, LANGS, OUT, load_lang
from tables_utils import Evaluator, macro_f1_counts

warnings.filterwarnings("ignore", category=RuntimeWarning)
t0 = time.time()
T = OUT / "tables"; T.mkdir(parents=True, exist_ok=True)
PRED_DEV = OUT / "predictions_dev"
B = 2000
SEEDS = [42, 123, 456]
AGG = ["KO", "JA", "FI", "HU"]                       # agglutinative targets
TGT5 = AGG + ["EN"]
DASH = "—"
XB, SS = "xlm-roberta-base", "single_source"
ENC = [("xlm-roberta-large", "XLM-R-large"), (XB, "XLM-R-base"),
       ("bert-base-multilingual-cased", "mBERT"), ("glot500-base", "Glot500-base")]
ENC_LANGS = {XB: LANGS}                              # run_all.py: the other encoders are trained on TR and JA only
GEMMA = ("gemma-3-12b-it", "llm_zeroshot_prompt", "none")
FEWSHOT_SIZES = {"JA": [50, 100, 200], "KO": [50, 100, 200], "EN": [50, 100, 200], "FI": [50, 100, 200], "HU": [50, 100]}
BASELINES = [("XLM-R-base zero-shot", XB, SS, "TR"),
             ("XLM-R-large zero-shot", "xlm-roberta-large", SS, "TR"),
             ("Translate-test (NLLB-200 600M to TR + XLM-R-base TR)", "nllb600m+xlm-roberta-base", "translate_test", "TR"),
             ("Frozen XLM-R-base + LR", "frozen_xlm-roberta-base", "feature_probe", "TR"),
             ("LaBSE + LR", "frozen_LaBSE", "feature_probe", "TR"),
             ("MPNet (paraphrase-multilingual) + LR", "frozen_paraphrase-multilingual-mpnet-base-v2", "feature_probe", "TR"),
             ("Gemma 3 12B zero-shot prompt (T2)", *GEMMA)]
# T15 mixtures. run_all.py step 4: six mixtures, each as full concatenation ('joint') and per-language quota
# floor(8000/K) ('joint_sizematched8000'). run_extra.py step 3: leave-target-out (LOTO) joint training on the five
# non-target languages in LANGS order, full concatenation only.
RUN_ALL_MIXES = ["TR+EN", "TR+JA", "TR+KO", "KO+EN", "TR+KO+EN", "TR+KO+JA"]
QUOTA = "joint_sizematched8000"
LOTO = {t: "+".join(l for l in LANGS if l != t) for t in TGT5}
HELD_OUT = {mix: t for t, mix in LOTO.items()}
EXPECTED_MIXES = [(m, c) for m in RUN_ALL_MIXES for c in ("joint", QUOTA)] + [(LOTO[t], "joint") for t in TGT5]

E = Evaluator(B=B)
S, CONTRASTS, RATIOS, MISSING = {}, {}, {}, set()


def K(model, cond, src, tgt, n=0):
    return (model, cond, src, n, tgt)


def summ(key):
    if key not in S:
        S[key] = E.summary(key)
        if S[key] is None and len(key) == 5:
            MISSING.add(key)
    return S[key]


def fmt(key):
    """'mean ± sd' over seeds (mean only for single-run cells); '—' without data."""
    s = summ(key)
    if s is None:
        return DASH
    return f"{s['macro_f1_mean']:.3f}" + (f" ± {s['macro_f1_sd']:.3f}" if s["macro_f1_sd"] is not None else "")


def fci(key):
    s = summ(key)
    return DASH if s is None else "[{:.3f}, {:.3f}]".format(*s["macro_f1_ci95"])


def fnum(key, field, d=3):
    s = summ(key)
    v = None if s is None else s.get(field)
    return DASH if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def nruns(key):
    s = summ(key)
    return 0 if s is None else s["n_runs"]


def contrast(name, terms):
    c = E.lincomb(terms)
    if c is not None:
        CONTRASTS[name] = c
    return c


def ratio(name, num, den):
    r = E.ratio(num, den, scale=100.0)
    if r is not None:
        RATIOS[name] = r
    return r


def fc(c, pp=False, signed=False):
    if c is None:
        return DASH
    k, d, sg = (100, 1, "+") if pp else (1, 3, "+" if signed else "")
    return f"{k * c['est']:{sg}.{d}f} [{k * c['lo']:{sg}.{d}f}, {k * c['hi']:{sg}.{d}f}]"


def fl(c):
    """Linear combination as 'est ± sd over seeds' (sd of the per-seed combination)."""
    if c is None:
        return DASH
    return f"{c['est']:.3f}" + (f" ± {c['sd_seed']:.3f}" if c.get("sd_seed") is not None else "")


def fp(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return DASH
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fpv(c, field="p"):
    """p of a contrast: 'p' (item bootstrap, main), 'p_2lvl' (seed x item bootstrap), 'p_seed_t' (seed t-test)."""
    return DASH if c is None else fp(c.get(field))


def fr(r):
    return (DASH, DASH) if r is None else (round(r["est"], 1), f"[{r['lo']:.1f}, {r['hi']:.1f}]")


def match(a, b):
    """Seed-matched versions of two cells: both restricted to the seeds they share (unchanged if either is missing)."""
    if not (E.has(a) and E.has(b)):
        return a, b
    shared = set(E.seeds(a)) & set(E.seeds(b))
    return E.restrict(a, shared), E.restrict(b, shared)


def save(df, name):
    """CSV with '—' in every empty cell (same convention as REPORT.md)."""
    out = df.copy()
    for c in out.columns:
        if out[c].isna().any():
            out[c] = out[c].astype(object).where(out[c].notna(), DASH)
    out.to_csv(T / name, index=False)


def md(df):
    if df is None or not len(df):
        return "(no data yet)"
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(DASH if v is None or (isinstance(v, float) and np.isnan(v))
                                     else str(v).replace("|", "\\|") for v in r) + " |")
    return "\n".join(out)


report = ["# Tables from outputs (auto-generated by src/build_tables.py)\n",
          f"Prediction files read: {E.n_files}; cells (model, condition, train_sources, n_shot, target): "
          f"{sum(len(k) == 5 for k in E.cells)}. "
          f"Macro-F1 = mean ± sd over seeds (few-shot: 3 draws averaged within seed first; single-run cells show the "
          f"value only). 95% CI = percentile bootstrap over test items, B = {B} resamples per language; resamples are "
          f"shared within a language, so differences are paired bootstraps; p = two-sided bootstrap p (H0: difference = 0). "
          f"Decision threshold 0.5.\n",
          "Sources of variance: the 95% CIs and p values cover test-set sampling (test items resampled, trained models "
          "fixed), while ± sd covers training variance (spread over seeds). Sensitivity columns for paired contrasts: "
          "p_2lvl = two-level bootstrap that resamples seeds (with replacement; one shared draw for cells with the same "
          "seed set) and test items jointly, so it covers both sources; p_seed_t = paired t-test over the seeds shared "
          "by the cells of the contrast (df = n_seeds − 1; '—' with fewer than two shared seeds, e.g. single-run Gemma).\n"]

# ------------------------------------------------------------------ T4 data
part, naive = [], []
rng = np.random.default_rng(20261207)
for l in LANGS:
    d = load_lang(l)
    r = {"lang": l}
    for s in ["train", "dev", "test"]:
        g = d[d["split"] == s]
        r[f"{s}_n"], r[f"{s}_pos"] = len(g), int(g["label"].sum())
    part.append(r)
    y = E.y[l]; N = len(y); n1 = int(y.sum()); n0 = N - n1
    R = rng.integers(0, 2, (1000, N))
    tp = R @ y; fp_ = R.sum(1) - tp
    naive.append({"lang": l, "test_n": N, "pos_pct": f"{100 * n1 / N:.2f}", "all0": round(n0 / (N + n0), 3),
                  "all1": round(n1 / (N + n1), 3),
                  "random_mean": round(float(macro_f1_counts(tp, fp_, n1 - tp, n0 - fp_).mean()), 3)})
part, naive = pd.DataFrame(part), pd.DataFrame(naive)
save(part, "T4a_partitions.csv"); save(naive, "T4b_naive.csv")
report += ["## T4a partitions\n", md(part), "\n## T4b naive baselines (Macro-F1)\n", md(naive)]

# ------------------------------------------------------------------ T10 in-language
t10 = []
for m, name in ENC:
    for l in ENC_LANGS.get(m, ["TR", "JA"]):
        k = K(m, SS, l, l)
        t10.append({"model": name, "lang": l, "n_runs": nruns(k), "macro_f1": fmt(k), "ci95": fci(k),
                    "auroc": fnum(k, "auroc"), "ap": fnum(k, "ap"), "dev_macro_f1": fnum(k, "dev_macro_f1_mean")})
t10 = pd.DataFrame(t10); save(t10, "T10_inlanguage.csv")
report += ["\n## T10 in-language (train = test language)\n", md(t10)]

# ------------------------------------------------------------------ T11 / T11b zero-shot from TR
ZS = [(name, (lambda t, m=m: K(m, SS, "TR", t))) for m, name in ENC] + \
     [("Gemma 3 12B (prompt T2)", lambda t: K(*GEMMA, t))]
t11, t11ci, t11b = [], [], []
for name, kf in ZS:
    r, rc, rb = {"model": name, "n_runs": nruns(kf("KO"))}, {"model": name}, {"model": name}
    for t in LANGS:
        r[t], rc[t], rb[t] = fmt(kf(t)), fci(kf(t)), fnum(kf(t), "auroc")
    agg = contrast(f"T11|{name}|agg4_mean", [(0.25, kf(t)) for t in AGG])
    dlt = contrast(f"T11|{name}|agg4_minus_EN", [(0.25, kf(t)) for t in AGG] + [(-1.0, kf("EN"))])
    r["agg4_mean"] = DASH if agg is None else f"{agg['est']:.3f}"
    r["delta_agg4_EN_pp"] = DASH if dlt is None else f"{100 * dlt['est']:+.1f}"
    rc["agg4_mean"], rc["delta_agg4_EN_pp"], rc["p_delta"] = fc(agg), fc(dlt, pp=True), fpv(dlt)
    rc["p_delta_2lvl"], rc["p_delta_seed_t"] = fpv(dlt, "p_2lvl"), fpv(dlt, "p_seed_t")
    au = [summ(kf(t))["auroc"] if summ(kf(t)) else np.nan for t in AGG]
    en = summ(kf("EN"))["auroc"] if summ(kf("EN")) else np.nan
    rb["agg4_mean"] = DASH if np.isnan(au).any() else f"{np.mean(au):.3f}"
    rb["delta_agg4_EN"] = DASH if np.isnan(au).any() or np.isnan(en) else f"{np.mean(au) - en:+.3f}"
    t11.append(r); t11ci.append(rc); t11b.append(rb)
t11, t11ci, t11b = pd.DataFrame(t11), pd.DataFrame(t11ci), pd.DataFrame(t11b)
save(t11, "T11_zeroshot.csv"); save(t11ci, "T11_ci.csv"); save(t11b, "T11b_auroc.csv")
report += ["\n## T11 zero-shot from TR (Macro-F1 mean ± sd; agg4 = mean of KO, JA, FI, HU; delta = agg4 − EN, pp)\n", md(t11),
           "\n## T11 95% bootstrap CIs (agg4 and delta CIs resample the four/five test sets independently; "
           "p_delta_2lvl / p_delta_seed_t = sensitivity p values of the delta)\n", md(t11ci),
           "\n## T11b zero-shot from TR, AUROC (mean over seeds)\n", md(t11b)]

# ------------------------------------------------------------------ T12 baselines
t12 = []
ref = [K(XB, SS, "TR", t) for t in TGT5]
for label, m, cond, src in BASELINES:
    keys = [K(m, cond, src, t) for t in TGT5]
    r = {"method": label, "n_runs": nruns(keys[0])}
    for t in LANGS:
        r[t] = fmt(K(m, cond, src, t))
    mean5 = contrast(f"T12|{label}|mean5", [(0.2, k) for k in keys])
    r["mean5_targets"] = fc(mean5)
    if m == XB and cond == SS:
        r["delta5_vs_XLMR_base"], r["p"] = DASH, DASH
    else:
        dd = contrast(f"T12|{label}|mean5_minus_XLMR_base_zeroshot", [(0.2, k) for k in keys] + [(-0.2, k) for k in ref])
        r["delta5_vs_XLMR_base"], r["p"] = fc(dd, signed=True), fpv(dd)
    t12.append(r)
t12 = pd.DataFrame(t12); save(t12, "T12_baselines.csv")
report += ["\n## T12 transfer baselines, source TR (mean5 = mean over KO, JA, FI, HU, EN with 95% CI; translate-test "
           "has no TR column because TR needs no translation)\n", md(t12)]

# ------------------------------------------------------------------ T13 few-shot
t13 = []
trk0 = K(XB, SS, "TR", "TR")
for t, sizes in FEWSHOT_SIZES.items():
    zk0, ik = K(XB, SS, "TR", t), K(XB, SS, t, t)
    for n in sizes:
        fk0, fTR0 = K(XB, f"fewshot_N{n}", f"TR+{t}{n}", t, n), K(XB, f"fewshot_N{n}", f"TR+{t}{n}", "TR", n)
        fk, zk = match(fk0, zk0)                  # zero-shot reference on the seeds of the few-shot cell
        fTR, trk = match(fTR0, trk0)              # TR-before reference on the same seeds
        tag = f"T13|{t}|N{n}"
        g = contrast(f"{tag}|fewshot_minus_zeroshot", [(1, fk), (-1, zk)])
        rd = contrast(f"{tag}|TR_after_minus_TR_before", [(1, fTR), (-1, trk)])
        gap = ratio(f"{tag}|gap_closed_pct", [(1, fk), (-1, zk)], [(1, ik), (-1, zk)])
        ret = ratio(f"{tag}|TR_retention_pct", [(1, fTR)], [(1, trk)])
        (gap_v, gap_ci), (ret_v, ret_ci) = fr(gap), fr(ret)
        t13.append({"target": t, "N": n, "n_runs": nruns(fk), "seeds": " ".join(map(str, E.seeds(fk))) or DASH,
                    "zero_shot": fmt(zk), "few_shot": fmt(fk),
                    "gain [95% CI]": fc(g, signed=True), "p": fpv(g), "p_2lvl": fpv(g, "p_2lvl"),
                    "p_seed_t": fpv(g, "p_seed_t"), "in_language": fmt(ik),
                    "gap_closed_pct": gap_v, "gap_closed_ci95": gap_ci,
                    "TR_before": fmt(trk), "TR_after": fmt(fTR), "TR_retention_pct": ret_v, "TR_retention_ci95": ret_ci,
                    "TR_change [95% CI]": fc(rd, signed=True), "p_TR": fpv(rd), "p_TR_2lvl": fpv(rd, "p_2lvl"),
                    "p_TR_seed_t": fpv(rd, "p_seed_t")})
t13 = pd.DataFrame(t13); save(t13, "T13_fewshot.csv")
unstable = [f"{k.split('|')[1]} {k.split('|')[2]} {k.split('|')[3]} ({100 * v['share_den_nonpositive']:.1f}% of "
            f"resamples)" for k, v in RATIOS.items() if k.startswith("T13|") and v["share_den_nonpositive"] > 0]
report += ["\n## T13 few-shot adaptation from the seed-matched TR model (XLM-R-base; all seed x draw runs, draws "
           "averaged within seed; zero-shot and TR-before references restricted to the seeds of the few-shot cell; "
           "gain = few-shot − zero-shot, paired bootstrap; gap_closed = gain / (in-language − zero-shot); TR retention = "
           "TR test Macro-F1 after adaptation / before; ci95 of both ratios = item bootstrap of the ratio of "
           "seed-averaged Macro-F1)\n", md(t13),
           ("\nRatio CIs whose bootstrap denominator is ≤ 0 in part of the resamples (ratio unstable, CI wide): "
            + "; ".join(unstable) + ".") if unstable else ""]

# ------------------------------------------------------------------ T14 matrix
t14, t14ci = [], []
for s_ in LANGS:
    r, rc = {"source": s_}, {"source": s_}
    for t in LANGS:
        r[t], rc[t] = fmt(K(XB, SS, s_, t)), fci(K(XB, SS, s_, t))
    t14.append(r); t14ci.append(rc)
t14, t14ci = pd.DataFrame(t14), pd.DataFrame(t14ci)
save(t14, "T14_matrix.csv"); save(t14ci, "T14_ci.csv")
report += ["\n## T14 source x target matrix (XLM-R-base, Macro-F1 mean ± sd)\n", md(t14), "\n## T14 95% CIs\n", md(t14ci)]


# ------------------------------------------------------------------ T15 joint training
def strategy(cond):
    return "full concatenation" if cond == "joint" else "quota " + cond.replace("joint_sizematched", "") + " (floor(total/K) per language)"


found = {(k[2], k[1]) for k in E.cells if len(k) == 5 and k[0] == XB and k[1].startswith("joint")}
extra = sorted(found - set(EXPECTED_MIXES), key=lambda x: (len(x[0].split("+")), x[0], x[1] != "joint"))
mixes = EXPECTED_MIXES + extra
t15, t15p = [], []
for mix, cond in mixes:
    langs_in = mix.split("+")
    held = HELD_OUT.get(mix) if cond == "joint" else None
    s_any = next((summ(K(XB, cond, mix, t)) for t in LANGS if summ(K(XB, cond, mix, t))), None)
    per = s_any["n_train_per_source"] if s_any else None
    dm, dsd = (s_any["dev_macro_f1_mean"], s_any["dev_macro_f1_sd"]) if s_any else (None, None)
    r = {"mixture": mix, "strategy": strategy(cond), "held_out_target": held or DASH,
         "n_runs": s_any["n_runs"] if s_any else 0,
         "train_n": s_any["n_train"] if s_any and s_any["n_train"] is not None else DASH,
         "train_n_per_lang": ", ".join(f"{k} {v}" for k, v in per.items()) if per else DASH,
         "dev_macro_f1": DASH if dm is None else f"{dm:.3f}" + (f" ± {dsd:.3f}" if dsd is not None else "")}
    for t in LANGS:
        r[t] = fmt(K(XB, cond, mix, t))
    t15.append(r)
    for t in LANGS:
        jk = K(XB, cond, mix, t)
        comps = []
        if t in langs_in:
            comps.append((f"vs in-language {t}", K(XB, SS, t, t)))
        if "TR" in langs_in and t != "TR":
            comps.append(("vs TR-only", K(XB, SS, "TR", t)))
        if cond != "joint":
            comps.append(("vs full concatenation", K(XB, "joint", mix, t)))
        for cname, rk in comps:
            c = contrast(f"T15|{mix}|{cond}|{t}|{cname}", [(1, jk), (-1, rk)])
            t15p.append({"mixture": mix, "strategy": strategy(cond), "target": t, "target_in_mixture": t in langs_in,
                         "comparison": cname, "joint": fmt(jk), "reference": fmt(rk),
                         "diff [95% CI]": fc(c, signed=True), "p": fpv(c), "p_2lvl": fpv(c, "p_2lvl"),
                         "p_seed_t": fpv(c, "p_seed_t"), "_has_joint": E.has(jk)})
t15, t15p = pd.DataFrame(t15), pd.DataFrame(t15p)
save(t15, "T15_joint.csv"); save(t15p.drop(columns="_has_joint"), "T15_paired.csv")
inmix = t15p[t15p["target_in_mixture"]]
n_pending = int((~inmix["_has_joint"]).sum())
report += ["\n## T15 joint training (XLM-R-base; mixtures of run_all.py as full concatenation and quota, plus the "
           "leave-target-out mixtures of run_extra.py (all five non-target languages, full concatenation); train counts "
           "from the run logs; dev = best Macro-F1 on the concatenated dev sets of the sources, mean ± sd over seeds; "
           "test Macro-F1 mean ± sd; '—' = runs not available yet)\n", md(t15),
           "\n## T15 paired differences for targets inside the mixture (all targets: T15_paired.csv)\n",
           md(inmix[inmix["_has_joint"]].drop(columns=["target_in_mixture", "_has_joint"])),
           f"\n{n_pending} further in-mixture contrasts are pending (joint runs not available yet; listed with '—' in "
           f"T15_paired.csv)." if n_pending else ""]

# ------------------------------------------------------------------ T15b leave-target-out joint training
t15b = []
for t in TGT5 + ["agg4"]:
    if t == "agg4":
        tl = AGG
        lk = [(0.25, K(XB, "joint", LOTO[a], a)) for a in AGG]
        zk_ = [(0.25, K(XB, SS, "TR", a)) for a in AGG]
        ik_ = [(0.25, K(XB, SS, a, a)) for a in AGG]
        lo_c = contrast("T15b|agg4|LOTO_mean", lk)
        zs_c = contrast("T15b|agg4|TR_zeroshot_mean", zk_)
        in_c = contrast("T15b|agg4|in_language_mean", ik_)
        row = {"target": "agg4 (mean KO, JA, FI, HU)", "held_out_mixture": "per target",
               "n_runs": min(nruns(k) for _, k in lk), "LOTO_joint": fl(lo_c),
               "LOTO_ci95": DASH if lo_c is None else f"[{lo_c['lo']:.3f}, {lo_c['hi']:.3f}]",
               "TR_zero_shot": fl(zs_c), "in_language": fl(in_c)}
        dz = contrast("T15b|agg4|LOTO_minus_TR_zeroshot", lk + [(-c, k) for c, k in zk_])
        di = contrast("T15b|agg4|LOTO_minus_in_language", lk + [(-c, k) for c, k in ik_])
    else:
        lkey, zkey, ikey = K(XB, "joint", LOTO[t], t), K(XB, SS, "TR", t), K(XB, SS, t, t)
        row = {"target": t, "held_out_mixture": LOTO[t], "n_runs": nruns(lkey), "LOTO_joint": fmt(lkey),
               "LOTO_ci95": fci(lkey), "TR_zero_shot": fmt(zkey), "in_language": fmt(ikey)}
        dz = contrast(f"T15b|{t}|LOTO_minus_TR_zeroshot", [(1, lkey), (-1, zkey)])
        di = contrast(f"T15b|{t}|LOTO_minus_in_language", [(1, lkey), (-1, ikey)])
    row.update({"diff_vs_TR_zero_shot [95% CI]": fc(dz, signed=True), "p_vs_TR": fpv(dz),
                "p_vs_TR_2lvl": fpv(dz, "p_2lvl"), "p_vs_TR_seed_t": fpv(dz, "p_seed_t"),
                "diff_vs_in_language [95% CI]": fc(di, signed=True), "p_vs_inlang": fpv(di),
                "p_vs_inlang_2lvl": fpv(di, "p_2lvl"), "p_vs_inlang_seed_t": fpv(di, "p_seed_t")})
    t15b.append(row)
t15b = pd.DataFrame(t15b)
t15b = t15b[["target", "held_out_mixture", "n_runs", "LOTO_joint", "LOTO_ci95", "TR_zero_shot",
             "diff_vs_TR_zero_shot [95% CI]", "p_vs_TR", "p_vs_TR_2lvl", "p_vs_TR_seed_t", "in_language",
             "diff_vs_in_language [95% CI]", "p_vs_inlang", "p_vs_inlang_2lvl", "p_vs_inlang_seed_t"]]
save(t15b, "T15b_loto.csv")
report += ["\n## T15b leave-target-out joint training (XLM-R-base trained on the concatenation of the five non-target "
           "languages, full concatenation; target Macro-F1 mean ± sd over seeds with 95% CI; paired contrasts vs the "
           "TR-only zero-shot model and vs in-language training on the target; agg4 row = mean over KO, JA, FI, HU, "
           "sd of the per-seed mean, CI resampling the four test sets independently)\n", md(t15b)]

# ------------------------------------------------------------------ T16 error rates
t16 = []
for label, kf, kin in [("XLM-R-base (TR-trained)", lambda t: K(XB, SS, "TR", t), lambda t: K(XB, SS, t, t)),
                       ("Gemma 3 12B (prompt T2)", lambda t: K(*GEMMA, t), None)]:
    for t in LANGS:
        k = kf(t)
        if summ(k) is None:
            continue
        r = {"model": label, "target": t, "macro_f1": fmt(k), "FPR": fnum(k, "fpr"), "FNR": fnum(k, "fnr"),
             "pred_pos_rate": fnum(k, "pred_pos_rate"), "gold_pos_rate": fnum(k, "gold_pos_rate")}
        if kin is not None:
            r.update({"inlang_FPR": fnum(kin(t), "fpr"), "inlang_FNR": fnum(kin(t), "fnr"),
                      "inlang_pred_pos_rate": fnum(kin(t), "pred_pos_rate")})
        else:                                     # no in-language counterpart (prompted LLM)
            r.update({"inlang_FPR": DASH, "inlang_FNR": DASH, "inlang_pred_pos_rate": DASH})
        t16.append(r)
t16 = pd.DataFrame(t16); save(t16, "T16_errors.csv")
report += ["\n## T16 error rates at threshold 0.5 (mean over seeds; inlang_* = XLM-R-base trained on the target "
           "itself; '—' for Gemma, which has no in-language counterpart)\n", md(t16)]

# ------------------------------------------------------------------ T17 PAME (produced by src/pame.py)
p17 = T / "T17_pame.csv"
if p17.exists():
    try:
        report += ["\n## T17 PAME (outputs/tables/T17_pame.csv from src/pame.py, included verbatim)\n",
                   md(pd.read_csv(p17, dtype=str, keep_default_na=False))]
    except Exception as e:
        report += ["\n## T17 PAME\n", f"outputs/tables/T17_pame.csv present but unreadable ({type(e).__name__}); "
                                      f"re-run src/build_tables.py after src/pame.py has finished."]
else:
    report += ["\n## T17 PAME\n", "Pending: outputs/tables/T17_pame.csv (written by src/pame.py) does not exist yet."]

# ------------------------------------------------------------------ few-shot draw leakage check
fsc = []
lang_cache = {}
for f in sorted(FEWSHOT.glob("*_N*_d*.csv")):
    mt = re.match(r"([A-Z]+)_N(\d+)_d(\d+)$", f.stem)
    if not mt:
        continue
    lang, n, dr = mt.group(1), int(mt.group(2)), int(mt.group(3))
    if lang not in lang_cache:
        lang_cache[lang] = load_lang(lang)
    d = lang_cache[lang]
    ids = pd.read_csv(f, dtype={"id": str})["id"]
    sp = d.set_index("id")["split"].reindex(ids)
    picked = d[d["id"].isin(set(ids))]
    norm = lambda s: set(s.astype(str).str.strip())
    fsc.append({"file": f.name, "lang": lang, "N": n, "draw": dr, "n_ids": len(ids), "n_unique": ids.nunique(),
                "in_train": int((sp == "train").sum()), "in_dev": int((sp == "dev").sum()),
                "in_test": int((sp == "test").sum()), "not_in_data": int(sp.isna().sum()),
                "other_split": int((~sp.isna() & ~sp.isin(["train", "dev", "test"])).sum()),
                "n_pos": int(picked["label"].sum()),
                "text_overlap_test": len(norm(picked["text"]) & norm(d.loc[d["split"] == "test", "text"])),
                "text_overlap_dev": len(norm(picked["text"]) & norm(d.loc[d["split"] == "dev", "text"]))})
fsc = pd.DataFrame(fsc); save(fsc, "fewshot_draw_check.csv")
ok = len(fsc) and (fsc["in_train"] == fsc["N"]).all() and (fsc["n_unique"] == fsc["N"]).all() and \
     (fsc[["in_dev", "in_test", "not_in_data", "other_split", "text_overlap_test", "text_overlap_dev"]] == 0).all().all()
report += ["\n## Few-shot draw check (ids vs target splits; exact-text overlap with target dev/test)\n",
           f"{len(fsc)} draw files; all ids unique, inside the target TRAIN split, no dev/test id or text overlap: "
           f"{'YES' if ok else 'NO — see fewshot_draw_check.csv'}\n", md(fsc)]

# ------------------------------------------------------------------ coverage, provenance, data issues
cov = {}
for k, runs in E.cells.items():
    if len(k) != 5:                                # derived seed-matched sub-cells
        continue
    c = cov.setdefault(k[:4], {"targets": set(), "runs": 0, "seeds": set()})
    c["targets"].add(k[4]); c["runs"] = max(c["runs"], len(runs)); c["seeds"] |= {r["seed"] for r in runs}
cov = pd.DataFrame([{"model": k[0], "condition": k[1], "train_sources": k[2], "n_shot": k[3], "n_runs": v["runs"],
                     "seeds": " ".join(map(str, sorted(v["seeds"]))), "n_targets": len(v["targets"])}
                    for k, v in sorted(cov.items(), key=lambda kv: tuple(map(str, kv[0])))])
save(cov, "coverage.csv")
gem = [f"{t}: {summ(K(*GEMMA, t))['n_items']}/{len(E.y[t])} items ({summ(K(*GEMMA, t))['n_missing']} missing)"
       for t in LANGS if summ(K(*GEMMA, t))]

# single-source XLM-R-base runs: test predictions (by run_id) and their paired dev predictions (same model, sources,
# seed). TR dev predictions come from the saved run_all.py models (eval-only, run_id suffix __devpred); KO/JA/FI/HU/EN
# are retrained by run_extra.py under the same run_id with --dev_preds (recorded in the run log).
all_rids = {r["run_id"] for k, runs in E.cells.items() if len(k) == 5 for r in runs}
prov = []
for l in LANGS:
    for s in SEEDS:
        rid = f"{XB}__{l}__single_source__s{s}"
        drid = rid + "__devpred" if l == "TR" else rid
        f = PRED_DEV / f"{drid}.csv"
        dev = "missing"
        if f.exists():
            try:
                d = pd.read_csv(f, usecols=["run_id", "model", "train_sources", "target_lang", "split", "seed"], dtype=str)
                good = (set(d["run_id"]) == {drid} and set(d["model"]) == {XB} and set(d["train_sources"]) == {l}
                        and set(d["seed"]) == {str(s)} and set(d["split"]) == {"dev"} and set(LANGS) <= set(d["target_lang"]))
                dev = "paired" if good else "MISMATCH"
            except Exception as e:
                dev = f"unreadable ({type(e).__name__})"
        lg = E.logs.get(rid) or {}
        if l == "TR":
            model_src = "run_all.py model (saved; dev via --eval_only)"
        else:
            model_src = ("retrained by run_extra.py" if (lg.get("args") or {}).get("dev_preds")
                         else "run_all.py model (before retraining)" if lg else "no log")
        prov.append({"lang": l, "seed": s, "test_predictions": "yes" if rid in all_rids else "missing",
                     "dev_predictions": dev, "test_model": model_src})
prov = pd.DataFrame(prov); save(prov, "single_source_provenance.csv")
report += ["\n## Coverage (runs per configuration)\n", md(cov),
           "\nGemma coverage (evaluated on the intersection of predicted and test ids): " + ("; ".join(gem) or "no Gemma runs"),
           "\n## Single-source XLM-R-base provenance (test predictions identified by run_id; dev predictions from "
           "outputs/predictions_dev checked for the same model, train_sources and seed)\n", md(prov),
           "\n## Data issues found while loading\n", "\n".join(f"- {x}" for x in E.issues) or "none"]


# ------------------------------------------------------------------ all_cells.json
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else round(float(o), 6)
    return o


cells = {"|".join(map(str, k)): summ(k) for k in sorted(E.cells, key=lambda k: tuple(map(str, k)))}
meta = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "n_prediction_files": E.n_files,
        "n_cells": sum(len(k) == 5 for k in E.cells), "n_derived_cells": sum(len(k) > 5 for k in E.cells),
        "key": "model|condition|train_sources|n_shot|target (derived seed-matched sub-cells add |seeds=a+b)",
        "bootstrap_B": B,
        "macro_f1": "mean/sd over seeds; few-shot draws averaged within seed first; ci95 = percentile bootstrap over test items",
        "variance": "ci95 / p cover test-set sampling (items resampled, trained models fixed); sd covers training "
                    "variance (seeds); *_2lvl = two-level seed x item bootstrap; p_seed_t = paired t-test over the "
                    "seeds shared by all cells of a contrast",
        "rates": "fpr, fnr, recall_tpr, precision, f1_pos, pred_pos_rate at threshold 0.5, averaged like macro_f1; "
                 "gold_pos_rate = share of positives in the evaluated test items",
        "contrasts": "est = linear combination of cell Macro-F1 means; same-language cells paired on shared resamples",
        "ratios": "est = 100 * ratio of seed-averaged linear combinations; lo/hi = item-bootstrap percentile CI",
        "t15_expected_mixtures": [f"{m}|{c}" for m, c in EXPECTED_MIXES],
        "loto_mixtures": LOTO,
        "expected_cells_missing": sorted("|".join(map(str, k)) for k in MISSING),
        "single_source_provenance": prov.to_dict(orient="records"),
        "t17_pamev2_present": p17.exists(),
        "data_issues": E.issues}
(T / "all_cells.json").write_text(json.dumps(clean({"meta": meta, "cells": cells, "contrasts": CONTRASTS,
                                                    "ratios": RATIOS}), indent=1, ensure_ascii=False), encoding="utf-8")

report.append(f"\nRuntime: {time.time() - t0:.1f} s")
(T / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print("\n".join(report))
