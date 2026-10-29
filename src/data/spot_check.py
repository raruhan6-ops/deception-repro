"""Export a human spot-check sheet for generated CoTs (manual §9.4) and a CoT validation report.

The sheet has the cue sheet next to the chain so a reviewer can score factual consistency 1-5.
Scores come only from real human review; never fill them in automatically.
"""
import json
import random

import pandas as pd

from src.utils.io import load_config, load_json, path


def main(n: int = 30):
    cfg = load_config()
    rows = [json.loads(l) for l in open(path("data/cot/all.jsonl"), encoding="utf-8")]
    sheets = load_json(path(cfg["paths"]["processed"]) / "cue_sheets.json")
    kept = [r for r in rows if r["cot"]]

    # validation report
    rej = [p for r in rows for attempt in r["rejected"] for p in attempt]
    reasons = pd.Series([p.split(":")[0] for p in rej]).value_counts().to_dict() if rej else {}
    diff = pd.Series([r.get("difficulty") for r in kept]).value_counts(dropna=False).to_dict()
    report = {
        "clips": len(rows), "kept": len(kept), "failed": len(rows) - len(kept),
        "first_try_pass_rate": sum(r.get("tries") == 1 for r in kept) / len(rows),
        "rejection_reasons_all_attempts": reasons,
        "difficulty_counts": {str(k): int(v) for k, v in diff.items()},
        "Ic_rate": sum(r["Ic"] for r in kept) / max(len(kept), 1),
        "teacher": kept[0]["teacher"] if kept else None, "label_given_to_teacher_step4": True,
    }
    out = path(cfg["paths"]["outputs"]) / "cot"
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    random.seed(cfg["seed"])
    sample = random.sample(kept, min(n, len(kept)))
    pd.DataFrame([{"clip_id": r["clip_id"], "cue_sheet": sheets[r["clip_id"]], "generated_cot": r["cot"],
                   "factual_consistency_1to5": "", "reviewer_notes": ""} for r in sample]
                 ).to_csv(out / "spot_check.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(report, indent=1))
    print(f"[spot_check] {len(sample)} rows -> {out / 'spot_check.csv'}")


if __name__ == "__main__":
    main()
