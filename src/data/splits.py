"""Trial-independent k-fold splits (manual R6, §7.3).

Outer: StratifiedGroupKFold on group_id -> each fold's test set.
Inner: the remaining clips are split again by group -> validation (for prompt/hyper-
parameter choices) and train. No group ever appears in two parts of one fold.
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils.io import ROOT, load_config, path, save_json


def make_splits(df: pd.DataFrame, n_folds: int, n_val_folds: int, seed: int) -> list[dict]:
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for k, (trval_idx, test_idx) in enumerate(outer.split(df, df["label"], df["group_id"])):
        trval = df.iloc[trval_idx]
        inner = StratifiedGroupKFold(n_splits=n_val_folds, shuffle=True, random_state=seed + k)
        tr_idx, val_idx = next(inner.split(trval, trval["label"], trval["group_id"]))
        folds.append({
            "fold": k,
            "train": sorted(trval.iloc[tr_idx]["clip_id"]),
            "val": sorted(trval.iloc[val_idx]["clip_id"]),
            "test": sorted(df.iloc[test_idx]["clip_id"]),
        })
    return folds


def describe(df: pd.DataFrame, folds: list[dict]) -> str:
    lab = df.set_index("clip_id")["label"]
    lines = ["| fold | part | clips | deceptive | truthful | groups |", "|---|---|---|---|---|---|"]
    grp = df.set_index("clip_id")["group_id"]
    for f in folds:
        for part in ("train", "val", "test"):
            ids = f[part]
            d = int(lab[ids].sum())
            lines.append(f"| {f['fold']} | {part} | {len(ids)} | {d} | {len(ids) - d} | {grp[ids].nunique()} |")
    return "\n".join(lines)


if __name__ == "__main__":
    cfg = load_config()
    df = pd.read_csv(path(cfg["paths"]["manifest"]))
    folds = make_splits(df, cfg["splits"]["n_folds"], cfg["splits"]["n_val_folds"], cfg["seed"])
    save_json(folds, path(cfg["paths"]["splits"]))
    # manifest 'split' column records the outer test fold of each clip
    test_fold = {cid: f["fold"] for f in folds for cid in f["test"]}
    df["split"] = df["clip_id"].map(lambda c: f"test_fold{test_fold[c]}")
    df.to_csv(path(cfg["paths"]["manifest"]), index=False)
    print(f"[splits] wrote {len(folds)} folds -> {path(cfg['paths']['splits']).relative_to(ROOT)}")
    print(describe(df, folds))
