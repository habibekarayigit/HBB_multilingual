"""Run the frozen R7 protocol using an existing local PAME pipeline checkout."""
import argparse
import copy
import importlib
import os
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

STUDY = ("KO", "JA", "FI", "EN")
EXTERNAL = ("AR", "DA", "DE", "PL")
METHODS = ("PAME-L", "Pooled logistic", "Logistic stacking")
N = 50
DRAWS = 20


OVERLAP = None


def read_texts(path):
    """Texts for the exact-duplicate screen, or None when only the public label files are present."""
    if not path.exists() or "text" not in pd.read_csv(path, nrows=0).columns:
        return None
    return pd.read_csv(path, usecols=["id", "text"], dtype={"id": str}).set_index("id")["text"]


def pipeline_modules(path):
    global OVERLAP
    OVERLAP = path / "data" / "overlap_flags"
    sys.path.insert(0, str(path / "src"))
    return tuple(importlib.import_module(name) for name in ("pame", "pame_external", "analyses_robustness"))


def normalized(values):
    return [" ".join(unicodedata.normalize("NFKC", value).casefold().split())
            for value in values.fillna("").astype(str)]


def assemble(target, test_ids, support_ids, y_test, y_support, text, features, draw_rng, priors=None):
    assert len(set(test_ids)) == len(test_ids)
    assert len(set(support_ids)) == len(support_ids)
    assert not set(test_ids).intersection(support_ids), target
    if text is None:   # public copy: precomputed flags (data/overlap_flags), no texts
        flags = pd.read_csv(OVERLAP / f"{target}.csv", dtype={"id": str}).set_index("id")["overlap"]
        assert flags.index.is_unique and set(test_ids) <= set(flags.index), target
        overlap = flags.reindex(list(test_ids)).astype(bool).to_numpy()
    else:
        aligned = text.reindex(list(test_ids) + list(support_ids))
        assert aligned.notna().all(), target
        test_text, support_text = normalized(aligned.iloc[:len(test_ids)]), set(normalized(aligned.iloc[len(test_ids):]))
        overlap = np.array([bool(value) and value in support_text for value in test_text])
    draws = []
    for seed in features:
        rng = draw_rng(seed)
        selection = np.array([rng.choice(len(y_support), N, replace=False) for _ in range(DRAWS)])
        if priors is not None:
            np.testing.assert_array_equal(y_support[selection].mean(axis=1), priors[seed])
        draws.append(selection)
    return target, y_test, y_support, list(features.values()), np.asarray(draws), overlap


def prepare(pipeline):
    pame, ext, r4 = pipeline_modules(pipeline)
    original = pame.load_store(False)
    study = r4.study_targets(original)
    for name in STUDY:
        target = study[name]
        text = read_texts(pipeline / "data/processed" / f"{name}.csv")
        features = {}
        for seed in pame.SEEDS:
            run = target.seed[seed]
            support = {s: original.run(s, seed).dev_prob[name] for s in target.S}
            features[seed] = calibrated_features(run["ab"], run["p"], support, pame.logit)
        def rng(seed):
            return np.random.default_rng([r4.RNG_SEED, 8, pame.LANGS.index(name), N, seed])
        yield assemble(name, original.test_ids[name], original.dev_ids[name], target.y, original.dev_y[name],
                       text, features, rng, target.anchors)
    for release in ("ext1", "ext2"):
        ext.configure(release)
        store = copy.copy(original)
        store.src = dict(original.src)
        scores, gold, _ = ext.load_ext_inputs()
        missing, rejected = ext.load_ext_predictions(store, scores, gold)
        assert not missing and not rejected, (missing, rejected)
        pools = ext.load_pool_labels()
        text = read_texts(ext.EXT_FILE)
        calibrators = {seed: {s: ext.calib_ext(store, s, seed)[:2] for s in pame.LANGS}
                       for seed in pame.SEEDS}
        for name in ext.EXT_TARGETS:
            test_ids, support_ids = scores.ids[name, "test"], scores.ids[name, "pool"]
            features = {}
            for seed in pame.SEEDS:
                test = {s: scores.prob[s, seed][name, "test"] for s in pame.LANGS}
                support = {s: scores.prob[s, seed][name, "pool"] for s in pame.LANGS}
                features[seed] = calibrated_features(calibrators[seed], test, support, pame.logit)
            def rng(seed):
                return np.random.default_rng([r4.RNG_SEED, 8, 100 + ext.RNG_IDX[name], N, seed])
            yield assemble(name, test_ids, support_ids, gold.y[name], pools[name].loc[support_ids].to_numpy(int),
                           text, features, rng)


def calibrated_features(calibrators, test, support, logit):
    def transform(split):
        return np.column_stack([a * logit(split[source]) + b
                                for source, (a, b) in calibrators.items()])
    return transform(test), transform(support)


def fit_logistic(x, y, x_test):
    if y.min() == y.max():
        q = (y.sum() + 0.5) / (len(y) + 1)
        return np.full(len(x_test), q)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1, solver="lbfgs", max_iter=1000)
    model.fit(scaler.transform(x), y)
    return model.predict_proba(scaler.transform(x_test))[:, 1]


def score_target(pipeline, case, replicates):
    pame, ext, _ = pipeline_modules(pipeline)
    name, y, y_support, feature_pairs, draws, overlap = case
    specs = {}
    rows = []
    for seed, (test, support), selections in zip(pame.SEEDS, feature_pairs, draws):
        pool_test, pool_support = test.mean(axis=1), support.mean(axis=1)
        for draw, ids in enumerate(selections):
            labels = y_support[ids]
            anchor_logit = float(pame.logit(labels.mean()))
            scores = (
                expit(pool_test + anchor_logit),
                fit_logistic(pool_support[ids, None], labels, pool_test[:, None]),
                fit_logistic(support[ids], labels, test),
            )
            for method, q in zip(METHODS, scores):
                pred, _ = pame.plugin_decision(q)
                reduced_pred, _ = pame.plugin_decision(q[~overlap])
                key = method, seed, draw
                rows.append(dict(target=name, method=method, seed=seed, draw=draw + 1,
                                 macro_f1=pame.mf1(y, pred), auroc=roc_auc_score(y, q),
                                 macro_f1_no_overlap=pame.mf1(y[~overlap], reduced_pred),
                                 n_test=len(y), n_support=len(y_support), n_overlap=int(overlap.sum()),
                                 support_positives=int(labels.sum())))
                specs[key] = ("plugin_shift", pool_test, anchor_logit) if method == METHODS[0] else ("plugin", q)
    frame = pd.DataFrame(rows)
    identity = ext.eval_idx(y, np.arange(len(y))[None, :], specs)
    points = {(r.method, r.seed, r.draw - 1): r.macro_f1 for r in frame.itertuples()}
    np.testing.assert_allclose([value[0] for value in identity.values()],
                               [points[k] for k in identity], rtol=0, atol=1e-12)
    rng = np.random.default_rng([20261210, (STUDY + EXTERNAL + ("GR",)).index(name)])
    boot = np.empty((len(METHODS), replicates))
    for start in range(0, replicates, 100):
        stop = min(start + 100, replicates)
        idx = rng.integers(0, len(y), (stop - start, len(y)))
        results = ext.eval_idx(y, idx, specs)
        for i, method in enumerate(METHODS):
            boot[i, start:stop] = np.mean([v for k, v in results.items() if k[0] == method], axis=0)
    return name, frame, boot


def verify_reproduction(frame, pipeline):
    tables = pipeline / "outputs/tables"
    study = pd.read_csv(tables / "T22_B3_methods.csv").query("N == 50 and method == 'PAME-L'")
    external = pd.read_csv(tables / "T21_A4_label_budget_methods.csv").query("method_key == 'PAME-L'")
    reference = pd.concat([study, external]).set_index("target")["macro_f1"]
    observed = frame[frame.method == METHODS[0]].groupby("target")["macro_f1"].mean()
    np.testing.assert_allclose(observed, reference.loc[observed.index], atol=5.1e-7, rtol=0)
    return observed


def summarize(frame, boots):
    scopes = {target: (target,) for target in STUDY + EXTERNAL + ("GR",)}
    scopes["Study mean"] = STUDY
    scopes["External mean (excluding GR)"] = EXTERNAL
    scopes["External mean (including GR)"] = EXTERNAL + ("GR",)
    point = frame.groupby(["target", "method"])[["macro_f1", "auroc", "macro_f1_no_overlap"]].mean()
    rows = []
    for scope, targets in scopes.items():
        boot = np.mean([boots[t] for t in targets], axis=0)
        for i, method in enumerate(METHODS):
            estimates = point.loc[[(t, method) for t in targets]].mean()
            baseline = point.loc[[(t, METHODS[0]) for t in targets]].mean()
            low, high = np.percentile(boot[i], [2.5, 97.5])
            diff_low, diff_high = np.percentile(boot[0] - boot[i], [2.5, 97.5])
            rows.append(dict(scope=scope, method=method, **estimates.to_dict(), ci_lo=low, ci_hi=high,
                             pame_minus_method=baseline.macro_f1 - estimates.macro_f1,
                             diff_lo=diff_low, diff_hi=diff_high))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.pipeline = args.pipeline.resolve(strict=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args.out.mkdir(parents=True, exist_ok=True)
    boots, frames = {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        tasks = [executor.submit(score_target, args.pipeline, case, args.replicates)
                 for case in prepare(args.pipeline)]
        for task in tasks:
            name, frame, boot = task.result()
            print(f"{name}: {len(frame)} method/seed/draw rows, {frame.n_overlap.iloc[0]} matched test texts", flush=True)
            frames.append(frame)
            boots[name] = boot
    frame = pd.concat(frames, ignore_index=True)
    verify_reproduction(frame, args.pipeline)
    frame.to_csv(args.out / "same_budget_draws.csv", index=False, float_format="%.8f")
    summarize(frame, boots).to_csv(args.out / "same_budget_summary.csv", index=False, float_format="%.8f")
    print("PAME-L reproduced on all nine targets.", flush=True)


if __name__ == "__main__":
    main()
