"""Build the CoT dataset (manual Phase 5).

Steps 2-3: deterministic, grounded text from cot_templates.
Steps 1 and 4: written by a local teacher LLM in two separate plain-text calls (small models
do not reliably emit several tagged sections at once):
  Step 1 sees the transcript only, WITHOUT the label.
  Step 4 sees transcript + steps 1-3 AND THE GROUND-TRUTH LABEL (the paper's chains lead to the
  correct answer). This risks post-hoc rationalisation; recorded in DEVIATIONS.md, stated in the report.

Each candidate is validated (format, numbers grounded in the cue sheet, no label leakage
phrases, length); failures are resampled up to `max_tries` times and logged, never kept silently.
Ic (cross-modal conflict, for the curriculum) = Step 4 matches a documented keyword rule.

Output: data/cot/all.jsonl (one row per clip). Per-fold files are written by write_fold_files().
"""
import argparse
import glob
import json
import re

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.cot_templates import acoustic_step, difficulty, visual_step
from src.data.validate_cot import validate
from src.utils.io import ROOT, load_config, load_json, path
from src.utils.llm import generate, load_model
from src.utils.seed import set_seed

LEAK_RE = re.compile(r"\b(ground[- ]truth|label(?:ed|led)?|verdict (?:is|was) given|we are told|i was told|given verdict)\b", re.I)
CONFLICT_RE = re.compile(r"\b(conflict\w*|contradict\w*|inconsisten\w*|mismatch\w*|at odds|incongru\w*|does not match|do not match|masking|camouflag\w*)\b", re.I)
NEGATED_CONFLICT_RE = re.compile(r"\bno (?:clear |real |obvious )?(?:conflict|contradiction|inconsistenc\w*|mismatch)", re.I)
VERDICT = {0: "Truthful", 1: "Deceptive"}
# Step 4 must not argue for the opposite verdict (checked against the label it must reach)
OPPOSITE_RE = {
    1: re.compile(r"\b(?:is|be|appears?|seems?|likely|probably) (?:being )?(?:truthful|honest)\b|\bruled out\b|"
                  r"\bnot deceptive\b|\bno (?:clear )?(?:signs?|evidence|indications?) of (?:deception|deceit|lying)\b", re.I),
    0: re.compile(r"\b(?:is|be|appears?|seems?|likely|probably) (?:being )?(?:deceptive|lying|dishonest)\b|"
                  r"\bdeceiv\w*|\bdeceit\w*|\bpoints? (?:to|towards) deception\b|\bdeception is likely\b", re.I),
}
META_RE = re.compile(r"\bsteps? ?\d\b|\bthe (?:first|second|third) (?:analysis|step)\b", re.I)
# modalities the cue sheet does not contain
UNSEEN_RE = re.compile(r"\b(?:body language|eye contact|hand\w*|gestur\w*|posture|fidget\w*|blink\w*|sweat\w*)\b", re.I)


def has_conflict(step4: str) -> int:
    """Ic rule: a conflict keyword appears and Step 4 does not only deny conflict."""
    return int(bool(CONFLICT_RE.search(step4)) and not (NEGATED_CONFLICT_RE.search(step4)
                                                       and len(CONFLICT_RE.findall(step4)) <= 1))


def clean(text: str) -> str:
    """Drop markdown, tags and step headings the teacher sometimes adds; join lines."""
    text = re.sub(r"</?[A-Za-z0-9]+>", " ", text)
    text = re.sub(r"(?im)^\s*(?:#+|\*\*|step\s*\d\W*|textual semantic anchoring:|cross-modal conflict reflection:)\s*", "", text)
    return re.sub(r"\s+", " ", text.replace("**", "")).strip()


def assemble(s1: str, s2: str, s3: str, s4: str, label: int) -> str:
    s1 = s1 if s1.lower().startswith("textual semantic anchoring") else f"Textual Semantic Anchoring: {s1}"
    s4 = s4 if s4.lower().startswith("cross-modal conflict reflection") else f"Cross-Modal Conflict Reflection: {s4}"
    return (f"<Think>\n<Step1>{s1}</Step1>\n<Step2>{s2}</Step2>\n<Step3>{s3}</Step3>\n"
            f"<Step4>{s4}</Step4>\n</Think>\n<Answer>{VERDICT[label]}</Answer>")


def check(cot: str, s1: str, s4: str, label: int, duration: float, sheet: str, s23: str) -> list[str]:
    problems = []
    v = validate(cot, label, duration, sheet)
    if not v["format_ok"]:
        problems.append("format")
    if not v["length_ok"]:
        problems.append("length")
    if v.get("timestamps_ok") is False:
        problems.append("timestamps")
    if LEAK_RE.search(s1 + " " + s4):
        problems.append("label_leak")
    new_nums = [n for n in re.findall(r"\d+(?:\.\d+)?", s1 + " " + s4) if n not in sheet and n not in s23]
    if new_nums:
        problems.append(f"ungrounded_numbers:{new_nums[:3]}")
    if len(s1) < 40 or len(s4) < 80:
        problems.append("too_short")
    if OPPOSITE_RE[label].search(s4):
        problems.append("argues_opposite_verdict")
    if META_RE.search(s1 + " " + s4):
        problems.append("meta_step_reference")
    if UNSEEN_RE.search(s1 + " " + s4):
        problems.append("unseen_modality")
    return problems


def main(model_key: str, max_tries: int, limit: int | None):
    cfg, llm_cfg = load_config(), load_config("llm")
    set_seed(cfg["seed"])
    df = pd.read_csv(path(cfg["paths"]["manifest"]))
    df = df.head(limit) if limit else df
    sheets = load_json(path(cfg["paths"]["processed"]) / "cue_sheets.json")
    thr = load_json(path(cfg["paths"]["processed"]) / "cue_thresholds.json")
    acos = {p: load_json(p) for p in glob.glob(str(path(cfg["paths"]["acoustic_dir"]) / "*.json"))}
    pause_p75 = float(np.percentile([a["clip"]["n_pauses"] / a["duration_s"] for a in acos.values()], 75))
    prompt1 = (ROOT / "configs/prompts/teacher_step1.txt").read_text(encoding="utf-8").strip()
    prompt4 = (ROOT / "configs/prompts/teacher_step4.txt").read_text(encoding="utf-8").strip()
    mcfg, cot_cfg = llm_cfg["models"][model_key], llm_cfg["cot"]
    model, tok = load_model(mcfg["id"], mcfg["load_4bit"])

    out = path("data/cot/all.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = {"kept": 0, "failed": 0, "tries": []}
    with open(out, "w", encoding="utf-8") as f:
        for r in tqdm(list(df.itertuples()), desc="cot"):
            vis = load_json(path(cfg["paths"]["visual_dir"]) / f"{r.clip_id}.json")
            aco = load_json(path(cfg["paths"]["acoustic_dir"]) / f"{r.clip_id}.json")
            s2, iv = visual_step(vis, thr)
            s3, ia = acoustic_step(aco, pause_p75)
            ask = lambda sys_p, user, n: generate(model, tok, [[{"role": "system", "content": sys_p},
                                                                {"role": "user", "content": user}]],
                                                   n, do_sample=True, temperature=cot_cfg["temperature"])[0].strip()
            row, problems_log = None, []
            for t in range(max_tries):
                s1 = clean(ask(prompt1, f'TRANSCRIPT: "{r.transcript}"', 200))
                s4 = clean(ask(prompt4, (f'TRANSCRIPT: "{r.transcript}"\n\nStep 1 (wording): {s1}\n\n'
                                         f"Step 2 (face): {s2}\n\nStep 3 (voice): {s3}\n\n"
                                         f"CONCLUSION TO REACH: {VERDICT[r.label]}"), cot_cfg["max_new_tokens"]))
                cot = assemble(s1, s2, s3, s4, r.label)
                problems = check(cot, s1, s4, r.label, r.duration_s, sheets[r.clip_id], s2 + s3)
                if problems:
                    problems_log.append(problems)
                    continue
                ic = has_conflict(s4)
                row = {"clip_id": r.clip_id, "label": int(r.label), "cot": cot, "Iv": iv["Iv"], "Ia": ia["Ia"],
                       "Ic": ic, "difficulty": difficulty(r.label, iv["Iv"], ia["Ia"], ic),
                       "tries": t + 1, "rejected": problems_log, "teacher": mcfg["id"], "label_given_to_teacher": True}
                break
            if row is None:
                row = {"clip_id": r.clip_id, "label": int(r.label), "cot": None, "rejected": problems_log,
                       "Iv": iv["Iv"], "Ia": ia["Ia"]}
                stats["failed"] += 1
            else:
                stats["kept"] += 1
                stats["tries"].append(row["tries"])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[build_cot] kept {stats['kept']}, failed {stats['failed']}, "
          f"mean tries {np.mean(stats['tries']) if stats['tries'] else 0:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3b")
    ap.add_argument("--max-tries", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    main(a.model, a.max_tries, a.limit)
