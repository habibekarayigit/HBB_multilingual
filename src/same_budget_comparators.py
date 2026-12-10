"""Rank-preserving calibration and paired draw sensitivity for PAME (final version).

Changes against the first version of this analysis:
1. The unrestricted pooled logistic calibration (PLC) is solved with the same exact profiled
   solver as the monotone variant (intercept profiled out, slope root found with brentq, xtol 1e-12),
   instead of scikit-learn lbfgs at its default tolerance. Both minimise the same L2-penalised
   logistic loss on the standardised pooled score (C = 1, intercept unpenalised).
2. When the non-negative slope of the monotone PLC is zero, the constant probability is
   tie-broken by the pooled score u (perturbation of 1e-10 times the standardised score), so that
   the flagged set follows PAME's ranking instead of file or resample order.
3. Fixed-capacity precision and recall use each method's own ranking: u for PAME-L and the
   monotone PLC, sign(slope) * u for the unrestricted PLC, the learned score for stacking.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import roc_auc_score

import same_budget_core as r7

METHODS = ("PAME-L", "Pooled logistic", "Logistic stacking", "Monotone pooled logistic")
TARGETS = r7.STUDY + r7.EXTERNAL + ("GR", "ES", "FR")


def fit_pooled(x, y, test, monotone):
    """Exact L2-penalised (C = 1) logistic fit on the standardised pooled score.
    monotone=True constrains the slope to be non-negative."""
    centre, scale = x.mean(), x.std()
    scale = scale if scale else 1.0
    z = (x - centre) / scale
    zt = (test - centre) / scale
    rate = (y.sum() + 0.5) / (len(y) + 1)
    intercept = np.log(rate / (1 - rate))
    if y.min() == y.max():
        return np.full(len(test), rate), 0.0

    def fit_intercept(a):
        az = a * z
        span = np.max(np.abs(az)) + abs(intercept) + 10
        return brentq(lambda b: np.sum(expit(b + az) - y), -span, span, xtol=1e-12)

    def slope_gradient(a):
        return (expit(fit_intercept(a) + a*z)-y) @ z + a

    # The intercept is profiled out. The profiled objective is convex in the slope.
    bound = np.abs(z).sum() + 1
    g0 = slope_gradient(0.0)
    if monotone:
        a = 0.0 if g0 >= 0 else brentq(slope_gradient, 0.0, bound, xtol=1e-12)
    elif g0 == 0:
        a = 0.0
    elif g0 < 0:
        a = brentq(slope_gradient, 0.0, bound, xtol=1e-12)
    else:
        a = brentq(slope_gradient, -bound, 0.0, xtol=1e-12)
    b = fit_intercept(a)
    q = expit(b + a * zt)
    if a == 0.0:
        # constant map: break ties by the pooled score (still monotone non-decreasing in u)
        zs = zt / max(np.max(np.abs(zt)), 1e-12)
        q = q + 1e-10 * zs
    return q, float(a)


def fit_monotone(x, y, test):
    return fit_pooled(x, y, test, monotone=True)


def prepare_fresh(path):
    data = np.load(path)
    target = str(data["target"].item())
    support = data["y_support"]
    features = list(zip(data["test"], data["support"]))
    draws = np.array([[rng.choice(len(support), 50, replace=False) for _ in range(20)]
                      for rng in [np.random.default_rng([20261210, 91, int(sd)]) for sd in data["seeds"]]])
    return target, data["y_test"], support, features, draws, np.zeros(len(data["y_test"]), dtype=bool)


def examine(pipeline, case, replicates, fresh_anchor=None):
    pame, ext, _ = r7.pipeline_modules(pipeline)
    name, y, ys, features, draws, matches = case
    assert not matches.any(), "R8 requires support–test separation after cleaning"
    specs, points, records = {}, {}, []
    capacity = int(np.floor(0.2 * len(y) + 0.5))
    for i, ((test, support), selections) in enumerate(zip(features, draws)):
        u, us = test.mean(axis=1), support.mean(axis=1)
        for j, subset in enumerate(selections):
            labels = ys[subset]
            anchor = float(pame.logit(labels.mean()))
            qm, slope = fit_monotone(us[subset], labels, u)
            qp, slope_p = fit_pooled(us[subset], labels, u, monotone=False)
            scores = (expit(u + anchor), qp,
                      r7.fit_logistic(support[subset], labels, test), qm)
            for m, (method, q) in enumerate(zip(METHODS, scores)):
                key = (m, i, j)
                pred, _ = pame.plugin_decision(q)
                points[key] = pame.mf1(y, pred)
                specs[key] = ("plugin_shift", u, anchor) if m == 0 else ("plugin", q)
                if method == "Logistic stacking":
                    rank = q
                elif method == "Pooled logistic":
                    rank = -u if slope_p < 0 else u
                else:
                    rank = u
                top = np.argsort(-rank, kind="stable")[:capacity]
                tp = y[top].sum()
                records.append(dict(target=name, method=method, seed=pame.SEEDS[i], draw=j + 1,
                                    n_test=len(y), n_support=len(ys), macro_f1=points[key],
                                    auroc=roc_auc_score(y, q), brier=np.mean((q-y)**2),
                                    precision_at_20=tp/capacity, recall_at_20=tp/y.sum(),
                                    slope=slope if m == 3 else (slope_p if m == 1 else np.nan)))
    id_res = ext.eval_idx(y, np.arange(len(y))[None, :], specs)
    np.testing.assert_allclose([v[0] for v in id_res.values()], [points[k] for k in id_res],
                               atol=1e-12, rtol=0)
    label_free = []
    if fresh_anchor is not None:
        anchor = float(pame.logit(fresh_anchor))
        for seed, (data, _) in zip(pame.SEEDS, features):
            for method, score in (("PAME", data.mean(axis=1)),
                                  ("Calibrated English", data[:, pame.LANGS.index("EN")])):
                pred, _ = pame.plugin_decision(expit(score + anchor))
                label_free.append(dict(method=method, seed=seed, anchor=fresh_anchor,
                                       macro_f1=pame.mf1(y, pred), auroc=roc_auc_score(y, score)))
    return run_bootstrap(pipeline, name, y, specs, records, replicates), label_free


def run_bootstrap(pipeline, name, y, specs, records, replicates):
    _, ext, _ = r7.pipeline_modules(pipeline)
    rng = np.random.default_rng([20261210, TARGETS.index(name)])
    draw_rng = np.random.default_rng([20261210, 92, TARGETS.index(name)])
    boot = np.empty((2, len(METHODS), replicates))
    ranks = {}
    for key, spec in specs.items():
        _, rank = np.unique(-spec[1], return_inverse=True)
        rank = rank.astype(np.int32)
        group = ranks.setdefault(rank.tobytes(), (rank, {}))
        group[1][key] = spec
    for start in range(0, replicates, 100):
        stop = min(start + 100, replicates)
        idx = rng.integers(0, len(y), (stop-start, len(y)))
        results = evaluate_by_rank(ext, y, idx, ranks)
        if start == 0:
            reference = ext.eval_idx(y, idx[:4], specs)
            np.testing.assert_allclose([results[k][:4] for k in reference], list(reference.values()), rtol=0, atol=1e-12)
        scores = np.empty((len(METHODS), 3, 20, stop-start))
        for k, vals in results.items():
            scores[k] = vals
        selected = draw_rng.integers(0, 20, (3, stop-start))
        boot[0, :, start:stop] = scores.mean(axis=(1, 2))
        boot[1, :, start:stop] = scores[:, np.arange(3)[:, None], selected, np.arange(stop-start)].mean(axis=1)
    return name, pd.DataFrame(records), boot


def evaluate_by_rank(ext, y, idx, rank_groups):
    """Reuse the same stable bootstrap order across monotone probability maps."""
    positives = y[idx].sum(axis=1)
    rows = np.arange(len(idx))
    results = {}
    for rank, specs in rank_groups.values():
        order = np.argsort(rank[idx], axis=1, kind="stable")
        ordered_ids = np.take_along_axis(idx, order, axis=1)
        tp = np.column_stack((np.zeros(len(idx)), np.cumsum(y[ordered_ids], axis=1)))
        for key, spec in specs.items():
            sorted_scores = spec[1][ordered_ids]
            if spec[0] == "plugin_shift":
                sorted_scores = expit(sorted_scores+spec[2])
            k = ext.plugin_k_rows(sorted_scores)
            results[key] = ext.mf1_counts(tp[rows, k], k, positives, idx.shape[1])
    return results


def summary(frame, boots):
    keys = {name: (name,) for name in TARGETS if name in boots}
    for label, members in {"Study mean": r7.STUDY, "External mean without GR": r7.EXTERNAL,
                           "External release sensitivity": r7.EXTERNAL + ("GR",)}.items():
        if all(t in boots for t in members):
            keys[label] = members
    metrics = ("macro_f1", "auroc", "brier", "precision_at_20", "recall_at_20")
    observed = frame.groupby(["target", "method"])[list(metrics)].mean()
    rows = []
    for scope, targets in keys.items():
        b = np.mean([boots[t] for t in targets], axis=0)
        for i, method in enumerate(METHODS):
            est = observed.loc[[(t, method) for t in targets]].mean()
            ref = observed.loc[[(t, METHODS[0]) for t in targets]].mean()
            conditional, joint = np.percentile(b[:, 0]-b[:, i], [2.5, 97.5], axis=1).T
            rows.append(dict(scope=scope, method=method, **est.to_dict(),
                             pame_minus=ref.macro_f1-est.macro_f1,
                             conditional_lo=conditional[0], conditional_hi=conditional[1],
                             joint_lo=joint[0], joint_hi=joint[1]))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fresh", type=Path)
    parser.add_argument("--fresh-only", action="store_true")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.pipeline.resolve(strict=True)
    boots, frames = {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [] if args.fresh_only else [pool.submit(examine, path, case, args.replicates)
                                            for case in r7.prepare(path)]
        if args.fresh:
            with np.load(args.fresh) as data:
                fresh_anchor = float(data["source_anchor"])
            tasks.append(pool.submit(examine, path, prepare_fresh(args.fresh), args.replicates, fresh_anchor))
        for task in tasks:
            (name, table, boot), lf = task.result()
            print(name, "finished", flush=True)
            frames.append(table)
            boots[name] = boot
            if lf:
                pd.DataFrame(lf).to_csv(args.out/f"{name.lower()}_label_free.csv", index=False, float_format="%.8f")
    frame = pd.concat(frames, ignore_index=True)
    if not args.fresh_only:
        previous_targets = r7.STUDY + r7.EXTERNAL + ("GR",)
        r7.verify_reproduction(frame.loc[frame.target.isin(previous_targets)], path)
    frame.to_csv(args.out/"comparators_draws.csv", index=False, float_format="%.8f")
    summary(frame, boots).to_csv(args.out/"comparators_summary.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
