"""Mean and worst regret over AR, DA, DE, PL (main family) from T21_A3_regret.csv."""
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); d = d[(d.family == "main") & d.target.isin(["AR", "DA", "DE", "PL"])]
g = d.groupby("method_key").agg(mean_regret=("regret", "mean"), worst_regret=("regret", "max"), n=("regret", "size"))
g["worst_target"] = d.loc[d.groupby("method_key").regret.idxmax(), ["method_key", "target"]].set_index("method_key").target
g.sort_values("mean_regret").to_csv(sys.argv[2], float_format="%.6f"); print(g.sort_values("mean_regret").head(6))
