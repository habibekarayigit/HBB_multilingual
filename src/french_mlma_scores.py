"""Score a text-only held-out partition of the authors' public French MLMA data."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import same_budget_core as r7


def partition(archive, archive_meta, load_split, languages):
    assert sha256(archive.read_bytes()).hexdigest() == archive_meta["sha256"]
    with ZipFile(archive) as z:
        members = [n for n in z.namelist() if Path(n).name == "fr_dataset.csv" and "__MACOSX" not in n]
        assert len(members) == 1, members
        member = members[0]
        with z.open(member) as f:
            texts = pd.read_csv(f, usecols=["tweet"], keep_default_na=False)
    n_original = len(texts)
    texts["norm"] = r7.normalized(texts.tweet)
    clean = texts.loc[texts.norm.ne("")].drop_duplicates("norm")
    normalized_sources = set()
    for language in languages:
        for split in ("train", "dev"):
            normalized_sources.update(r7.normalized(load_split(language, split).text))
    eligible = clean.loc[~clean.norm.isin(normalized_sources)]
    support_ids = np.random.default_rng(20261210).permutation(eligible.index.to_numpy())[:500]
    support = eligible.loc[eligible.index.isin(support_ids)]
    test = eligible.loc[~eligible.index.isin(support_ids)]
    assert len(support) == 500 and len(test) > 1000 and not set(support.norm).intersection(test.norm)
    stats = dict(release_rows=n_original, after_duplicate_empty_removal=len(clean),
                 excluded_source_matches=len(clean)-len(eligible), support=len(support), test=len(test))
    return member, test, support, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.pipeline.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pame, external, _ = r7.pipeline_modules(root)
    from train_encoder import predict
    from common import load_split

    archive = args.inputs/"MLMA.zip"
    archive_meta = json.loads((args.inputs/"source.json").read_text(encoding="utf8"))
    member, test, support, stats = partition(archive, archive_meta, load_split, pame.LANGS)
    print("French text-only partition:", stats, flush=True)
    store = pame.load_store(False)
    external.configure("ext2")
    matched = copy.copy(store)
    matched.src = dict(store.src)
    ext, ext_gold, _ = external.load_ext_inputs()
    missing, rejected = external.load_ext_predictions(matched, ext, ext_gold)
    assert not missing and not rejected, (missing, rejected)
    control = pd.read_csv(external.EXT_FILE, dtype={"id": str}, keep_default_na=False, nrows=64)
    target = pd.concat([test.tweet, support.tweet]).str.strip()
    unlabelled = pd.DataFrame({"text": target.tolist(), "label": 0})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checks, test_scores, support_scores = [], [], []
    for seed in pame.SEEDS:
        batch_test, batch_support = [], []
        for lang in pame.LANGS:
            checkpoint = root/"outputs/models"/f"xlm-roberta-base__{lang}__s{seed}"
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
            observed, _ = predict(model, tokenizer, control, 64, 128, device)
            ref_file = external.EXT_DIR / f"{external.ext_rid(lang, seed)}.csv"
            expected = pd.read_csv(ref_file, dtype={"id": str}).set_index("id").loc[control.id, "prob_pos"]
            error = float(np.max(np.abs(observed-expected.to_numpy(float))))
            assert error <= 1.1e-6, (lang, seed, error)
            checks.append(dict(language=lang, seed=seed, max_abs_probability_error=error))
            probabilities, _ = predict(model, tokenizer, unlabelled, 64, 128, device)
            a, b, _ = external.calib_ext(matched, lang, seed)
            transformed = a*pame.logit(np.round(probabilities.astype(float), 6))+b
            batch_test.append(transformed[:len(test)])
            batch_support.append(transformed[len(test):])
            print(f"{lang} seed {seed}: checkpoint verified, French inference complete", flush=True)
            del model, tokenizer
        test_scores.append(np.column_stack(batch_test))
        support_scores.append(np.column_stack(batch_support))
    # Preserve the frozen score arrays before reading test labels.
    np.savez_compressed(args.out/"fr_unlabelled_scores.npz", test=np.asarray(test_scores), support=np.asarray(support_scores))
    with ZipFile(archive) as z, z.open(member) as f:
        labels = pd.read_csv(f, usecols=["sentiment"], keep_default_na=False).sentiment.str.strip().str.casefold()
    assert len(labels) == stats["release_rows"] and labels.str.len().gt(0).all()
    gold = labels.ne("normal").astype(int)
    true_test = gold.loc[test.index].to_numpy(int)
    true_support = gold.loc[support.index].to_numpy(int)
    assert set(true_test) == set(true_support) == {0, 1}
    np.savez_compressed(args.out/"fr_scores.npz", target="FR", test=np.asarray(test_scores),
                        support=np.asarray(support_scores), y_test=true_test, y_support=true_support,
                        seeds=np.asarray(pame.SEEDS), source_anchor=np.mean([store.train_prior[s] for s in pame.LANGS]))
    pd.DataFrame(checks).to_csv(args.out/"fr_checkpoint_checks.csv", index=False)
    metadata = dict(release="MLMA French", **archive_meta, **stats, positives=int(true_test.sum()),
                    support_positives=int(true_support.sum()), device=str(device), torch=torch.__version__)
    (args.out/"fr_provenance.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
