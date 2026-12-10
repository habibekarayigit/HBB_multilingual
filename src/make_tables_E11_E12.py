# -*- coding: utf-8 -*-
"""Generate Appendix Tables E11 and E12 from outputs/same_budget/comparators_summary.csv and print them as Markdown."""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S = pd.read_csv(ROOT / "outputs/same_budget/comparators_summary.csv").set_index(["scope", "method"])
M = {"PL": "PAME-L", "MO": "Monotone pooled logistic", "PO": "Pooled logistic", "ST": "Logistic stacking"}
ROWS = [("KO", "KO"), ("JA", "JA"), ("FI", "FI"), ("EN", "EN"), ("Study mean", "Study mean (KO, JA, FI, EN)"),
        ("AR", "AR"), ("DA", "DA"), ("DE", "DE"), ("PL", "PL"),
        ("External mean without GR", "External mean (AR, DA, DE, PL)"),
        ("GR", "GR†"), ("External release sensitivity", "External mean with GR†")]


def v(x):
    return f"{x:.3f}"


def d(x):
    s = f"{x:+.3f}"
    if s in ("+0.000", "-0.000"):
        s = "−0.000" if x < 0 else "+0.000"
    return s.replace("-", "−")


def ci(row, kind):
    return f"{d(row['pame_minus'])} [{d(row[kind + '_lo'])}, {d(row[kind + '_hi'])}]"


def e11():
    out = ["| Target | PAME-L | Monotone PLC | PLC | Stacking | Δ vs monotone PLC [95% CI] | Δ vs PLC [95% CI] | Δ vs stacking [95% CI] | AUROC PAME-L / PLC / stacking |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, lab in ROWS:
        r = {k: S.loc[(key, m)] for k, m in M.items()}
        out.append(f"| {lab} | {v(r['PL'].macro_f1)} | {v(r['MO'].macro_f1)} | {v(r['PO'].macro_f1)} | {v(r['ST'].macro_f1)} | "
                   f"{ci(r['MO'], 'conditional')} | {ci(r['PO'], 'conditional')} | {ci(r['ST'], 'conditional')} | "
                   f"{v(r['PL'].auroc)} / {v(r['PO'].auroc)} / {v(r['ST'].auroc)} |")
    return "\n".join(out)


def e12a():
    out = ["| Target | Δ vs monotone PLC [95% CI] | Δ vs PLC [95% CI] | Δ vs stacking [95% CI] |",
           "|---|---:|---:|---:|"]
    for key, lab in ROWS:
        r = {k: S.loc[(key, m)] for k, m in M.items()}
        out.append(f"| {lab} | {ci(r['MO'], 'joint')} | {ci(r['PO'], 'joint')} | {ci(r['ST'], 'joint')} |")
    return "\n".join(out)


def e12b():
    out = ["| Target | Precision, PAME-L and monotone PLC | Recall, PAME-L and monotone PLC | Precision, PLC | Recall, PLC | Precision, stacking | Recall, stacking | Brier, PAME-L | Brier, monotone PLC | Brier, PLC | Brier, stacking |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, lab in ROWS:
        r = {k: S.loc[(key, m)] for k, m in M.items()}
        assert abs(r['PL'].precision_at_20 - r['MO'].precision_at_20) < 1e-12
        out.append(f"| {lab} | {v(r['PL'].precision_at_20)} | {v(r['PL'].recall_at_20)} | {v(r['PO'].precision_at_20)} | {v(r['PO'].recall_at_20)} | "
                   f"{v(r['ST'].precision_at_20)} | {v(r['ST'].recall_at_20)} | {v(r['PL'].brier)} | {v(r['MO'].brier)} | {v(r['PO'].brier)} | {v(r['ST'].brier)} |")
    return "\n".join(out)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    print({"e11": e11, "e12a": e12a, "e12b": e12b}.get(which, lambda: "\n\n".join([e11(), e12a(), e12b()]))())
