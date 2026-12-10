"""Reference points for the French MLMA test: all-positive Macro-F1 and the predicted
positive rate of label-free PAME and calibrated English. Reads score arrays only (no texts)."""
import sys, numpy as np, pandas as pd
from scipy.special import expit
sys.path.insert(0, sys.argv[1] + "/src")
import pame as pame
d = np.load(sys.argv[2])
y = d["y_test"]; anchor = float(d["source_anchor"])
rows = []
prev = y.mean()
allpos = pame.mf1(y, np.ones_like(y))
rows.append(dict(quantity="test prevalence", value=prev))
rows.append(dict(quantity="Macro-F1 all-positive prediction", value=allpos))
for i, seed in enumerate(pame.SEEDS):
    test = d["test"][i]
    for name, score in (("PAME", test.mean(axis=1)), ("Calibrated English", test[:, pame.LANGS.index("EN")])):
        pred, k = pame.plugin_decision(expit(score + pame.logit(anchor)))
        rows.append(dict(quantity=f"predicted positive rate {name} seed {seed}", value=pred.mean()))
        rows.append(dict(quantity=f"Macro-F1 {name} seed {seed}", value=pame.mf1(y, pred)))
df = pd.DataFrame(rows)
for name in ("PAME", "Calibrated English"):
    for q in ("predicted positive rate", "Macro-F1"):
        v = df[df.quantity.str.startswith(f"{q} {name} seed")].value.mean()
        df.loc[len(df)] = dict(quantity=f"{q} {name} mean", value=v)
df.to_csv(sys.argv[3], index=False, float_format="%.8f")
print(df.to_string())
