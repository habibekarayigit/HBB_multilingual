"""Greek (OffensEval 2020, sub-task A) test labels: provenance check and, if an official gold file is supplied, the
aligned evaluation file (the analysis plan, 'Data provenance', item 1).

The external analyses use the Greek test labels of the HuggingFace release strombergnlp/offenseval_2020
(data/external/offenseval2020/gr_test.parquet; 242 OFF of 1,544). The official statistics give 425 OFF of 1,544
(Zampieri et al., 2020, Table 1; Pitenis et al., 2020, Table 8). This script

  1. aligns the release's raw label file (data/external/grgold/offenseval-gr-labela-v1.csv, ids and labels only,
     downloaded from the same release at a pinned commit) with the parquet by official id (original_id) and checks
     that the parquet conversion reproduces it;
  2. checks the official counts arithmetically against the official leaderboard: the all-NOT majority baseline has
     Macro-F1 = N0 / (2 N0 + N1); the official Greek table reports 0.4202 (Zampieri et al., 2020, Table 10), which
     identifies the scoring gold's class counts;
  3. with --gold PATH (an official gold file with lines '<id>,<OFF|NOT>' or '<id>\t<OFF|NOT>'), aligns it to the
     1,544 items by official id and writes data/external/ext_eval_grgold.csv (id, label, lang, split; Greek test
     rows replaced, all other rows copied) for a re-run with suffix _grgold. Without --gold nothing is written to
     data/.

No text is read: only the id, original_id and label columns are loaded.
Output   outputs/tables/T23_greek_provenance.csv
Usage    (from the repository root)  python src/check_greek_labels.py [--gold PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
GRGOLD = EXT / "grgold"
TAB = ROOT / "outputs" / "tables"
RELEASE_LABELS = GRGOLD / "offenseval-gr-labela-v1.csv"
RELEASE_URL = ("https://huggingface.co/datasets/strombergnlp/offenseval_2020/resolve/"
               "0594adab4ce7680af4dd0f8df7471d4acd6594c6/offenseval-gr-labela-v1.csv")
OFFICIAL = dict(test_n=1544, test_off=425, test_not=1119, train_n=8743, train_off=2486, train_not=6257,
                leaderboard_majority_baseline=0.4202)
OFFICIAL_SRC = ("Zampieri et al. (2020), SemEval-2020 Task 12, Table 1 (Greek test OFF 425 / NOT 1,119; training 2,486 / "
                "6,257) and Table 10 (Greek majority baseline 0.4202); Pitenis et al. (2020), LREC, Table 8 (OGTD v2.0: "
                "training 8,743, test 1,544, offensive 2,486 / 425)")
SEARCHED = ("official site sites.google.com/site/offensevalsharedtask (now sign-in only; the archived results page of "
            "13 Jun 2020 lists 'OffensEvalGoldLabels.zip' (M. Zampieri, 6 Apr 2020), not captured by the Internet "
            "Archive); CodaLab competition 23258 'OffensEval 2020 - Greek' (data behind sign-in); OGTD author page "
            "zpitenis.com/resources/ogtd (download /downloads/offenseval2020-greek.zip no longer served, not archived); "
            "github.com/TharinduDR/Aggression-Detection-Greek (code only, no data); Zenodo record 3950379 (English only)")


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def majority_mf1(n0, n1):
    """Macro-F1 of predicting NOT for every item: F1_NOT = 2 n0 / (2 n0 + n1), F1_OFF = 0."""
    return n0 / (2 * n0 + n1)


def read_label_file(p):
    rows = []
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.replace("\t", ",").split(",")
        rows.append((parts[0].strip(), parts[1].strip()))
    d = pd.DataFrame(rows, columns=["original_id", "lab"])
    assert d.original_id.is_unique, "duplicate ids in the label file"
    assert set(d.lab) <= {"OFF", "NOT"}, set(d.lab)
    d["label"] = (d.lab == "OFF").astype(int)
    return d


def align(te, lab):
    m = te.merge(lab, on="original_id", how="left", validate="one_to_one")
    return m, float(m.label.notna().mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="")
    a = ap.parse_args(argv)
    te = pd.read_parquet(EXT / "offenseval2020" / "gr_test.parquet", columns=["id", "original_id", "subtask_a"])
    tr = pd.read_parquet(EXT / "offenseval2020" / "gr_train.parquet", columns=["id", "original_id", "subtask_a"])
    te["original_id"] = te.original_id.astype(str).str.strip()
    ev = pd.read_csv(EXT / "ext_eval.csv", usecols=["id", "label", "lang", "split"], dtype={"id": str})
    evg = ev[(ev.lang == "GR") & (ev.split == "test")]
    rows = []

    def add(item, value, source, note=""):
        rows.append(dict(item=item, value=value, source=source, note=note))

    add("official test items", OFFICIAL["test_n"], OFFICIAL_SRC)
    add("official test OFF", OFFICIAL["test_off"], OFFICIAL_SRC, f"rate {OFFICIAL['test_off'] / OFFICIAL['test_n']:.4f}")
    add("official training OFF / items", f"{OFFICIAL['train_off']} / {OFFICIAL['train_n']}", OFFICIAL_SRC,
        f"rate {OFFICIAL['train_off'] / OFFICIAL['train_n']:.4f}")
    add("release test items (parquet)", len(te), "strombergnlp/offenseval_2020, gr_test.parquet")
    add("release test OFF (parquet)", int(te.subtask_a.sum()), "strombergnlp/offenseval_2020, gr_test.parquet",
        f"rate {te.subtask_a.mean():.4f}")
    add("release training OFF / items (parquet)", f"{int(tr.subtask_a.sum())} / {len(tr)}",
        "strombergnlp/offenseval_2020, gr_train.parquet", "equals the official training counts"
        if (int(tr.subtask_a.sum()), len(tr)) == (OFFICIAL["train_off"], OFFICIAL["train_n"]) else "differs")
    add("ext_eval.csv GR test items / OFF", f"{len(evg)} / {int(evg.label.sum())}", "data/external/ext_eval.csv",
        "labels used by every external analysis")
    # 1. raw release label file
    if RELEASE_LABELS.exists():
        rl = read_label_file(RELEASE_LABELS)
        m, rate = align(te, rl)
        agree = float((m.label == m.subtask_a).mean())
        add("release raw label file: lines / OFF", f"{len(rl)} / {int(rl.label.sum())}", RELEASE_URL,
            f"sha256 {sha256(RELEASE_LABELS)}")
        add("release raw label file aligned to the 1,544 test items by official id", f"{100 * rate:.1f}%", RELEASE_URL)
        add("release raw label file = parquet labels (aligned items)", f"{100 * agree:.1f}%", RELEASE_URL,
            "the conversion reproduces the release file; the 242 OFF are in the release's own label file")
    # 2. leaderboard arithmetic
    mb_off = majority_mf1(OFFICIAL["test_not"], OFFICIAL["test_off"])
    n1 = int(te.subtask_a.sum()); n0 = len(te) - n1
    mb_rel = majority_mf1(n0, n1)
    add("majority-baseline Macro-F1 implied by the official counts (1,119 NOT / 425 OFF)", round(mb_off, 4),
        "arithmetic", "equals the official leaderboard value 0.4202 (Zampieri et al., 2020, Table 10)")
    add("majority-baseline Macro-F1 implied by the release labels (1,302 NOT / 242 OFF)", round(mb_rel, 4),
        "arithmetic", "does not equal 0.4202: the release labels are not the scoring gold")
    add("minimum number of items whose release label differs from the gold", OFFICIAL["test_off"] - n1, "arithmetic",
        "425 - 242 (more if OFF items were also relabelled NOT and vice versa)")
    # 3. official gold
    status = "not obtained"
    if a.gold:
        g = read_label_file(a.gold)
        m, rate = align(te, g)
        add("official gold file: lines / OFF", f"{len(g)} / {int(g.label.sum())}", a.gold, f"sha256 {sha256(a.gold)}")
        add("official gold aligned to the 1,544 test items by official id", f"{100 * rate:.1f}%", a.gold)
        if rate == 1.0:
            status = "obtained and aligned"
            gid = dict(zip(m.id.astype(str), m.label.astype(int)))
            ev2 = pd.read_csv(EXT / "ext_eval.csv", dtype={"id": str})
            sel = (ev2.lang == "GR") & (ev2.split == "test")
            raw = ev2.loc[sel, "id"].str.replace("GR_test_", "", regex=False)
            ev2.loc[sel, "label"] = raw.map(gid).astype(int).to_numpy()
            ev2[["id", "label", "lang", "split"]].to_csv(EXT / "ext_eval_grgold.csv", index=False)
            add("written", "data/external/ext_eval_grgold.csv", "this script")
    add("official Greek test gold", status, SEARCHED)
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "T23_greek_provenance.csv", index=False)
    print(out.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
