"""Write outputs/data_summary.md: dataset size, label balance, trial groups, fold table."""
import pandas as pd

from src.data.splits import describe
from src.utils.io import load_config, load_json, path

if __name__ == "__main__":
    cfg = load_config()
    df = pd.read_csv(path(cfg["paths"]["manifest"]))
    folds = load_json(path(cfg["paths"]["splits"]))
    g = df.groupby("group_id")["label"].agg(["count", "sum"])
    mixed = (g["sum"] > 0) & (g["sum"] < g["count"])
    largest = g["count"].idxmax()
    text = f"""# Data summary (RLTD)

- Clips: {len(df)} (deceptive {df.label.sum()}, truthful {(df.label == 0).sum()}); transcripts: {df.transcript.notna().sum()}/{len(df)}
- Duration: mean {df.duration_s.mean():.1f} s, min {df.duration_s.min():.1f}, max {df.duration_s.max():.1f}; total {df.duration_s.sum() / 60:.1f} min
- Groups (trials, from README "Role / trial name"): {len(g)}; largest = {largest} ({g.loc[largest, "count"]} clips)
- Single-label trials: {(~mixed).sum()}/{len(g)}. Clips in mixed-label trials: {g[mixed]["count"].sum()}
  -> a random clip-level split would let a model learn trial/identity instead of deception.

## Trial-independent {len(folds)}-fold splits (seed {cfg["seed"]})
{describe(df, folds)}
"""
    out = path(cfg["paths"]["outputs"]) / "data_summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
