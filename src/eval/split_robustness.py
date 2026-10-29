"""Robustness check: rerun key baselines over 10 different trial-grouped split seeds.

Reporting only the best of many configurations on one split overstates it; this shows
how much accuracy moves when only the fold assignment changes.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from src.eval import baselines as B
from src.data.splits import make_splits
from src.eval.metrics import scores
from src.utils.io import load_config, path
cfg = load_config(); df = pd.read_csv(path(cfg["paths"]["manifest"])).set_index("clip_id"); y = df["label"]
ac = pd.DataFrame({c: B.acoustic_features(c, cfg) for c in df.index}).T.astype(float)
vi = pd.DataFrame({c: B.visual_features(c, cfg) for c in df.index}).T.astype(float)
ge = B.gesture_features(cfg).loc[df.index]
cfgs = {"majority": None, "acoustic|svm_rbf": (ac, "svm_rbf"), "visual|gboost": (vi, "gboost"), "visual|logreg": (vi, "logreg"),
        "av|gboost": (ac.join(vi), "gboost"), "text|logreg": ("text", "logreg"), "gestures|logreg": (ge, "logreg")}
res = {k: [] for k in cfgs}
for s in range(10):
    folds = make_splits(df.reset_index(), 5, 4, seed=s)
    for k, v in cfgs.items():
        if v is None: p = B.majority(y, folds)
        elif isinstance(v[0], str): p = B.run_cv(None, y, None, folds, lambda: B.models(0)["logreg"].steps[-1][1], text=df["transcript"])
        else: p = B.run_cv(v[0], y, None, folds, lambda m=v[1]: B.models(0)[m])
        res[k].append(scores(y, p)["acc"])
print("| config | mean ACC over 10 split seeds | std | min | max |\n|---|---|---|---|---|")
for k, a in res.items(): print(f"| {k} | {np.mean(a):.3f} | {np.std(a):.3f} | {min(a):.3f} | {max(a):.3f} |")
