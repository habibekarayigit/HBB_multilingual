"""Evaluation core for build_tables.py.

A *cell* is (model, condition, train_sources, n_shot, target); it holds every run (seed x draw) that predicted the
target's test set. For each cell:
  * Macro-F1 comes from confusion counts (identical to sklearn f1_score(average='macro', zero_division=0) on binary
    labels with both classes present); runs of the same seed (few-shot draws) are averaged first, then mean / sd over
    seeds;
  * the 95% CI is a percentile bootstrap over test items (B resamples per language). All cells of a language share
    the same resamples, so a difference between two cells is a paired bootstrap on identical items;
  * AUROC / AP use prob_pos; FPR, FNR, recall, precision and predicted-positive rate use pred (threshold 0.5).
Runs that miss test ids are evaluated on the ids common to every run involved (count reported as n_missing).

Variance sources: the 95% CI and p of a cell or contrast cover TEST-SET sampling of the fixed trained models (item
bootstrap); `± sd` covers TRAINING variance (seeds). Every contrast (lincomb) also carries two sensitivity analyses:
  * p_2lvl / lo_2lvl, hi_2lvl: two-level bootstrap, seeds resampled with replacement (one shared draw for all cells
    with the same seed set, i.e. paired at seed level) on top of the shared item resamples;
  * p_seed_t: paired t-test over the seeds common to every cell of the contrast (df = n_seeds - 1; None below 2 seeds).
ratio() gives item-bootstrap percentile CIs of a ratio of seed-averaged linear combinations (e.g. gap closed).
restrict() derives a sub-cell holding only some seeds (6-element key, last element 'seeds=...'), used for
seed-matched references. Nothing depends on file modification times: runs are identified by run_id only.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from common import LANGS, LOGS, PRED, PRED_COLUMNS, load_split


def macro_f1_counts(tp, fp, fn, tn):
    """Binary Macro-F1 from confusion counts (arrays broadcast); a class whose F1 denominator is 0 scores 0."""
    tp, fp, fn, tn = (np.asarray(x, dtype=float) for x in (tp, fp, fn, tn))
    d1, d0 = 2 * tp + fp + fn, 2 * tn + fp + fn
    f1p = np.divide(2 * tp, d1, out=np.zeros(np.broadcast(tp, d1).shape), where=d1 > 0)
    f1n = np.divide(2 * tn, d0, out=np.zeros(np.broadcast(tn, d0).shape), where=d0 > 0)
    return 0.5 * (f1p + f1n)


def _nanmean(v):
    v = [x for x in v if x is not None and not np.isnan(x)]
    return float(np.mean(v)) if v else None


class Evaluator:
    def __init__(self, B=2000, seed=20261207, pred_dir=PRED, log_dir=LOGS):
        self.B, self.seed = B, seed
        self.test = {l: load_split(l, "test")[["id", "label"]].reset_index(drop=True) for l in LANGS}
        self.y = {l: self.test[l]["label"].to_numpy().astype(np.int64) for l in LANGS}
        self.issues, self.cells, self._W, self._boot, self._D, self._obs = [], {}, {}, {}, {}, {}
        self._load(Path(pred_dir))
        self.logs = {}
        for f in glob.glob(str(Path(log_dir) / "*.json")):
            try:
                self.logs[Path(f).stem] = json.loads(Path(f).read_text(encoding="utf-8"))
            except Exception as e:  # a log being written right now
                self.issues.append(f"unreadable log {Path(f).name}: {type(e).__name__}")

    # ------------------------------------------------------------------ loading
    def _load(self, pred_dir):
        frames = []
        for f in sorted(glob.glob(str(pred_dir / "*.csv"))):
            try:
                d = pd.read_csv(f, dtype={"id": str, "run_id": str, "model": str, "condition": str,
                                          "train_sources": str, "target_lang": str, "split": str})
            except Exception as e:  # e.g. a file that is being written by the running chain
                self.issues.append(f"unreadable prediction file {Path(f).name}: {type(e).__name__}")
                continue
            miss = [c for c in PRED_COLUMNS if c not in d.columns]
            if miss:
                self.issues.append(f"{Path(f).name}: missing columns {miss}")
                continue
            frames.append(d)
        self.n_files = len(frames)
        P = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PRED_COLUMNS)
        P["train_sources"] = P["train_sources"].fillna("none")
        P = P[(P["split"] == "test") & P["target_lang"].isin(LANGS)]
        for (rid, tgt), g in P.groupby(["run_id", "target_lang"], sort=False):
            n_dup = int(g["id"].duplicated().sum())
            g = g.drop_duplicates("id")
            pos = pd.Index(self.test[tgt]["id"]).get_indexer(g["id"])
            n_extra = int((pos < 0).sum())
            g, pos = g[pos >= 0], pos[pos >= 0]
            n = len(self.test[tgt])
            pred = np.full(n, -1, dtype=np.int64)
            prob = np.full(n, np.nan)
            pred[pos] = pd.to_numeric(g["pred"], errors="coerce").fillna(-1).astype(int).to_numpy()
            prob[pos] = pd.to_numeric(g["prob_pos"], errors="coerce").to_numpy(dtype=float)
            mask = (pred == 0) | (pred == 1)
            n_gold_bad = int((pd.to_numeric(g["gold"], errors="coerce").to_numpy() != self.y[tgt][pos]).sum())
            m0 = g.iloc[0]
            key = (str(m0["model"]), str(m0["condition"]), str(m0["train_sources"]), int(m0["n_shot"]), tgt)
            self.cells.setdefault(key, []).append(
                dict(run_id=rid, seed=int(m0["seed"]), draw=int(m0["draw"]), pred=pred, prob=prob, mask=mask))
            n_missing = int(n - mask.sum())
            if n_missing or n_extra or n_dup or n_gold_bad:
                self.issues.append(f"{rid} -> {tgt}: {n_missing} test ids missing, {n_extra} non-test ids, "
                                   f"{n_dup} duplicate ids, {n_gold_bad} gold labels differing from the split file "
                                   f"(split-file labels used)")
        for runs in self.cells.values():
            runs.sort(key=lambda r: (r["seed"], r["draw"], r["run_id"]))

    # ------------------------------------------------------------------ helpers
    def has(self, key):
        return key in self.cells

    def mask(self, key):
        m = np.ones(len(self.y[key[4]]), dtype=bool)
        for r in self.cells[key]:
            m &= r["mask"]
        return m

    def _weights(self, lang, mask):
        """(B, m) multinomial counts of a bootstrap over the m retained test items; deterministic per (lang, mask)."""
        k = (lang, mask.tobytes())
        if k not in self._W:
            m = int(mask.sum())
            rng = np.random.default_rng([self.seed, LANGS.index(lang), m])
            flat = (rng.integers(0, m, (self.B, m)) + np.arange(self.B)[:, None] * m).ravel()
            self._W[k] = np.bincount(flat, minlength=self.B * m).reshape(self.B, m).astype(float)
        return self._W[k]

    def _f1(self, runs, lang, mask, W=None):
        """Macro-F1 per run: shape (R,) observed, or (B, R) under bootstrap weights W."""
        y = self.y[lang][mask].astype(float)
        Pm = np.stack([r["pred"][mask] for r in runs], 1).astype(float)
        TPm = Pm * y[:, None]
        if W is None:
            npos, n, tp, pp = y.sum(), float(len(y)), TPm.sum(0), Pm.sum(0)
        else:
            npos, n, tp, pp = (W @ y)[:, None], W.sum(1)[:, None], W @ TPm, W @ Pm
        fp = pp - tp
        fn = npos - tp
        return macro_f1_counts(tp, fp, fn, n - npos - fp)

    @staticmethod
    def _by_seed(runs, vals):
        """Average the last axis within seed -> (..., S), seeds sorted."""
        seeds = sorted({r["seed"] for r in runs})
        cols = [vals[..., [i for i, r in enumerate(runs) if r["seed"] == s]].mean(-1) for s in seeds]
        return np.stack(cols, -1), seeds

    def observed(self, key, mask=None):
        return float(self.seed_obs(key, mask)[0].mean())

    def seed_obs(self, key, mask=None):
        """Observed Macro-F1 per seed (draws averaged within seed): ((S,) array, seeds)."""
        runs = self.cells[key]
        mask = self.mask(key) if mask is None else mask
        ck = (key, mask.tobytes())
        if ck not in self._obs:
            self._obs[ck] = self._by_seed(runs, self._f1(runs, key[4], mask))
        return self._obs[ck]

    def boot_seed(self, key, mask=None):
        """Item-bootstrap Macro-F1 per seed: ((B, S) array, seeds); item resamples shared within the language."""
        runs = self.cells[key]
        mask = self.mask(key) if mask is None else mask
        ck = (key, mask.tobytes())
        if ck not in self._boot:
            f = self._f1(runs, key[4], mask, self._weights(key[4], mask))
            self._boot[ck] = self._by_seed(runs, f)
        return self._boot[ck]

    def boot(self, key, mask=None):
        """Item-bootstrap distribution (B,) of the seed-averaged Macro-F1."""
        return self.boot_seed(key, mask)[0].mean(-1)

    def _seed_draws(self, S, g):
        """(B, S) seed indices drawn with replacement; deterministic per (number of seeds, seed-group ordinal)."""
        if (S, g) not in self._D:
            self._D[(S, g)] = np.random.default_rng([self.seed, 7919, S, g]).integers(0, S, (self.B, S))
        return self._D[(S, g)]

    def seeds(self, key):
        return sorted({r["seed"] for r in self.cells[key]}) if key in self.cells else []

    def restrict(self, key, seeds):
        """Key of the sub-cell of `key` that keeps only the runs of `seeds` (seed matching). Returns `key` itself when it
        is missing or already uses only those seeds; otherwise a 6-element key (..., 'seeds=a+b') registered in
        self.cells (absent from self.cells when no seed is shared, so it then evaluates as missing)."""
        if key not in self.cells:
            return key
        seeds = {int(s) for s in seeds}
        have = {r["seed"] for r in self.cells[key]}
        if have <= seeds:
            return key
        sub = tuple(key[:5]) + ("seeds=" + "+".join(map(str, sorted(have & seeds))),)
        runs = [r for r in self.cells[key] if r["seed"] in seeds]
        if runs and sub not in self.cells:
            self.cells[sub] = runs
        return sub

    # ------------------------------------------------------------------ public
    def summary(self, key):
        """All metrics of one cell (None if no run)."""
        if key not in self.cells:
            return None
        runs, lang = self.cells[key], key[4]
        mask = self.mask(key)
        y = self.y[lang][mask]
        per_seed, seeds = self.seed_obs(key, mask)
        b = self.boot(key, mask)
        per_run = []
        for r in runs:
            p, pr = r["pred"][mask], r["prob"][mask]
            ok = ~np.isnan(pr)
            tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
            fn = int(((y == 1) & (p == 0)).sum())
            two = len(np.unique(y[ok])) == 2
            per_run.append(dict(
                auroc=roc_auc_score(y[ok], pr[ok]) if two else np.nan,
                ap=average_precision_score(y[ok], pr[ok]) if two else np.nan,
                fpr=fp / max(int((y == 0).sum()), 1), fnr=fn / max(int((y == 1).sum()), 1),
                recall=tp / max(int((y == 1).sum()), 1), precision=tp / (tp + fp) if tp + fp else 0.0,
                f1_pos=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0, pred_pos_rate=float(p.mean())))

        def agg(name):
            v = np.array([[d[name] for d in per_run]])
            return float(np.nanmean(self._by_seed(runs, v)[0]))

        logs = [self.logs.get(r["run_id"]) for r in runs]
        logs = [g for g in logs if g]
        dev = [g["best_dev_macro_f1"] for g in logs if (g.get("best_dev_macro_f1") is not None and g["best_dev_macro_f1"] >= 0)]
        sd = float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else None
        return dict(
            model=key[0], condition=key[1], train_sources=key[2], n_shot=key[3], target=lang,
            seed_subset=key[5] if len(key) > 5 else None, n_runs=len(runs), n_seeds=len(seeds), seeds=seeds, run_ids=[r["run_id"] for r in runs],
            n_items=int(mask.sum()), n_missing=int(len(mask) - mask.sum()),
            macro_f1_mean=float(per_seed.mean()), macro_f1_sd=sd,
            macro_f1_ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            macro_f1_per_seed={str(s): float(v) for s, v in zip(seeds, per_seed)},
            auroc=agg("auroc"), ap=agg("ap"), fpr=agg("fpr"), fnr=agg("fnr"), recall_tpr=agg("recall"),
            precision=agg("precision"), f1_pos=agg("f1_pos"), pred_pos_rate=agg("pred_pos_rate"),
            gold_pos_rate=float(y.mean()),
            n_train=logs[0].get("n_train") if logs else None,
            n_train_per_source=(logs[0].get("n_train_per_source") or None) if logs else None,
            dev_macro_f1_mean=float(np.mean(dev)) if dev else None,
            dev_macro_f1_sd=float(np.std(dev, ddof=1)) if len(dev) > 1 else None)

    def _masks(self, keys):
        """Common evaluation mask per language over the given cells."""
        masks = {}
        for k in keys:
            masks[k[4]] = masks[k[4]] & self.mask(k) if k[4] in masks else self.mask(k)
        return masks

    @staticmethod
    def _p(bt):
        return float(min(1.0, 2 * min((bt <= 0).mean(), (bt >= 0).mean())))

    def lincomb(self, terms):
        """Linear combination sum(c * MacroF1(cell)) over (c, key) terms with a bootstrap CI and two-sided p (H0: 0).
        Cells of the same language are evaluated on their common items with shared resamples (paired);
        different languages are resampled independently. None if any cell is missing.
        Sensitivity: *_2lvl = two-level (seed x item) bootstrap; p_seed_t = paired t-test over the common seeds."""
        if not terms or any(k not in self.cells for _, k in terms):
            return None
        masks = self._masks([k for _, k in terms])
        est = sum(c * self.observed(k, masks[k[4]]) for c, k in terms)
        bt = sum(c * self.boot(k, masks[k[4]]) for c, k in terms)
        # two-level bootstrap: per-seed item-bootstrap values; seeds resampled with one shared draw per seed set
        groups, bt2 = {}, 0.0
        for c, k in terms:
            M, sk = self.boot_seed(k, masks[k[4]])
            g = groups.setdefault(tuple(sk), len(groups))
            bt2 = bt2 + c * np.take_along_axis(M, self._seed_draws(len(sk), g), 1).mean(1)
        # seed-level paired t-test of the per-seed contrast over the seeds shared by every cell
        per = []
        for c, k in terms:
            v, sk = self.seed_obs(k, masks[k[4]])
            per.append((c, dict(zip(sk, v))))
        common = sorted(set.intersection(*[set(d) for _, d in per]))
        dseed = {s: float(sum(c * d[s] for c, d in per)) for s in common}
        p_t, sd_t = None, None
        if len(common) >= 2:
            v = np.array([dseed[s] for s in common])
            sd_t = float(np.std(v, ddof=1))
            p_t = float(stats.ttest_1samp(v, 0.0).pvalue) if sd_t > 0 else (1.0 if np.all(v == 0) else 0.0)
        return dict(est=float(est), lo=float(np.percentile(bt, 2.5)), hi=float(np.percentile(bt, 97.5)),
                    p=self._p(bt), n_items={l: int(m.sum()) for l, m in masks.items()},
                    lo_2lvl=float(np.percentile(bt2, 2.5)), hi_2lvl=float(np.percentile(bt2, 97.5)),
                    p_2lvl=self._p(bt2), p_seed_t=p_t, n_seeds_t=len(common), sd_seed=sd_t,
                    per_seed={str(s): v for s, v in dseed.items()})

    def ratio(self, num, den, scale=1.0):
        """scale * lincomb(num) / lincomb(den) with an item-bootstrap percentile CI of the ratio (seed-averaged cells,
        resamples shared within a language). None if a cell is missing or the observed denominator is 0."""
        keys = [k for _, k in num + den]
        if not num or not den or any(k not in self.cells for k in keys):
            return None
        masks = self._masks(keys)
        on = sum(c * self.observed(k, masks[k[4]]) for c, k in num)
        od = sum(c * self.observed(k, masks[k[4]]) for c, k in den)
        if od == 0:
            return None
        bn = sum(c * self.boot(k, masks[k[4]]) for c, k in num)
        bd = sum(c * self.boot(k, masks[k[4]]) for c, k in den)
        r = np.divide(bn, bd, out=np.full(np.shape(bd), np.nan), where=bd != 0)
        r = r[np.isfinite(r)]
        return dict(est=float(scale * on / od), lo=float(scale * np.percentile(r, 2.5)),
                    hi=float(scale * np.percentile(r, 97.5)), share_den_nonpositive=float((bd <= 0).mean()),
                    n_items={l: int(m.sum()) for l, m in masks.items()})
