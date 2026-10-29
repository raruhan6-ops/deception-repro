"""No trial (group) may appear in more than one part of a fold; every clip is tested exactly once."""
import pandas as pd
import pytest

from src.data.loaders import group_from_role
from src.data.splits import make_splits
from src.utils.io import load_config, path

cfg = load_config()
MANIFEST = path(cfg["paths"]["manifest"])


def test_group_from_role():
    assert group_from_role("Defendant /  Mitchelle Blair") == ("defendant", "mitchelle_blair")
    assert group_from_role("Kelly Burke") == ("unknown", "kelly_burke")


def toy_df():
    rows = []
    for g in range(10):
        for i in range(4):
            rows.append({"clip_id": f"c{g}_{i}", "group_id": f"g{g}", "label": (g + i) % 2})
    return pd.DataFrame(rows)


def check_folds(df, folds):
    grp = df.set_index("clip_id")["group_id"]
    tested = []
    for f in folds:
        parts = {p: set(grp[f[p]]) for p in ("train", "val", "test")}
        assert not parts["train"] & parts["val"]
        assert not parts["train"] & parts["test"]
        assert not parts["val"] & parts["test"]
        assert len(f["train"]) + len(f["val"]) + len(f["test"]) == len(df)
        tested += f["test"]
    assert sorted(tested) == sorted(df["clip_id"])


def test_toy_splits_no_leakage():
    df = toy_df()
    check_folds(df, make_splits(df, n_folds=5, n_val_folds=4, seed=0))


@pytest.mark.skipif(not MANIFEST.exists(), reason="manifest not built")
def test_rltd_splits_no_leakage():
    df = pd.read_csv(MANIFEST)
    check_folds(df, make_splits(df, cfg["splits"]["n_folds"], cfg["splits"]["n_val_folds"], cfg["seed"]))
