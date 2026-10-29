"""Pool per-fold SFT test predictions into one 121-clip evaluation and compare with zero-shot.

Each clip is a test clip in exactly one fold, so pooling the 5 test files gives out-of-fold
predictions for the whole dataset, evaluated exactly like the zero-shot runs.
"""
import json

import pandas as pd

from src.eval.zero_shot import summarize
from src.utils.io import load_config, load_json, path, save_json


def load_preds(p) -> pd.DataFrame:
    return pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8")])


def main():
    cfg = load_config()
    out = path(cfg["paths"]["outputs"])
    folds = load_json(path(cfg["paths"]["splits"]))
    sft = pd.concat([load_preds(out / "sft" / f"fold{f['fold']}" / "test" / "predictions.jsonl") for f in folds])
    assert sorted(sft.clip_id) == sorted(c for f in folds for c in f["test"]), "pooled test set incomplete"
    res = {"sft_pooled": summarize(sft, cfg["seed"])}
    for name in ("qwen1.5b", "qwen3b"):
        p = out / "zero_shot" / name / "metrics.json"
        if p.exists():
            res[f"zero_shot_{name}"] = load_json(p)
    save_json(res, out / "sft" / "pooled_metrics.json")

    lines = ["| system | ACC (unparseable = wrong) | 95% CI | macro-F1 | format OK | unparseable | pred. Deceptive |",
             "|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        s = r["strict_all"]
        lines.append(f"| {k} | {s['acc']:.3f} | [{s['acc_ci'][0]:.2f}, {s['acc_ci'][1]:.2f}] | {s['macro_f1']:.3f} | "
                     f"{r['format_ok_rate']:.0%} | {r['unparseable_rate']:.0%} | "
                     f"{r['pred_deceptive_rate'] if r['pred_deceptive_rate'] is None else round(r['pred_deceptive_rate'], 2)} |")
    table = "\n".join(lines)
    (out / "sft" / "table.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
