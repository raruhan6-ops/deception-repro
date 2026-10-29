"""Zero-shot LLM baseline over cue sheets (manual §8.3), also reused to evaluate fine-tuned adapters.

Usage: python -m src.eval.zero_shot --model qwen1.5b [--adapter outputs/sft/fold0/adapter --clips test:0]
Writes every raw generation to outputs/<tag>/predictions.jsonl. Unparseable outputs are
counted separately and scored as wrong in the main ACC; never mapped to a label.
"""
import argparse
import json
import time

import pandas as pd
import torch
from tqdm import tqdm

from src.data.validate_cot import parse_answer, parse_answer_lenient, validate
from src.eval.metrics import report
from src.utils.io import load_config, load_json, path, save_json
from src.utils.llm import chat_messages, generate, load_model, system_prompt
from src.utils.seed import set_seed


def summarize(rows: pd.DataFrame, seed: int) -> dict:
    y, g = rows["label"], rows["group_id"]
    strict = rows["pred"].fillna(-1).astype(int)          # unparseable -> -1 -> always wrong
    parsed = rows[rows["pred"].notna()]
    out = {
        "n": len(rows),
        "unparseable_rate": float(rows["pred"].isna().mean()),
        "format_ok_rate": float(rows["format_ok"].mean()),
        "strict_all": report(y, strict, g, seed),
        "pred_deceptive_rate": float((parsed["pred"] == 1).mean()) if len(parsed) else None,
        "lenient_all": report(y, rows["pred_lenient"].fillna(-1).astype(int), g, seed),
    }
    if len(parsed):
        out["parsed_only"] = report(parsed["label"], parsed["pred"].astype(int), parsed["group_id"], seed)
    grounded = rows["numbers_grounded_frac"].dropna()
    out["numbers_grounded_mean"] = float(grounded.mean()) if len(grounded) else None
    return out


def run(model_key: str, clip_ids: list[str], tag: str, adapter: str | None = None) -> dict:
    cfg, llm_cfg = load_config(), load_config("llm")
    set_seed(cfg["seed"])
    df = pd.read_csv(path(cfg["paths"]["manifest"])).set_index("clip_id").loc[clip_ids]
    sheets = load_json(path(cfg["paths"]["processed"]) / "cue_sheets.json")
    mcfg, gen = llm_cfg["models"][model_key], llm_cfg["generation"]
    model, tok = load_model(mcfg["id"], mcfg["load_4bit"], adapter)
    system = system_prompt(llm_cfg)

    out_dir = path(cfg["paths"]["outputs"]) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, t_start = [], time.time()
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for i in tqdm(range(0, len(clip_ids), gen["batch_size"]), desc=tag):
            batch = clip_ids[i:i + gen["batch_size"]]
            texts = generate(model, tok, [chat_messages(system, sheets[c]) for c in batch],
                             gen["max_new_tokens"], gen["do_sample"])
            for cid, text in zip(batch, texts):
                r = df.loc[cid]
                v = validate(text, int(r["label"]), float(r["duration_s"]), sheets[cid])
                row = {"clip_id": cid, "label": int(r["label"]), "group_id": r["group_id"],
                       "pred": parse_answer(text), "pred_lenient": parse_answer_lenient(text),
                       "format_ok": v["format_ok"], "numbers_grounded_frac": v.get("numbers_grounded_frac"),
                       "output": text}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
    res = summarize(pd.DataFrame(rows), cfg["seed"])
    res.update({"model": mcfg["id"], "adapter": adapter, "load_4bit": mcfg["load_4bit"], "generation": gen,
                "minutes": round((time.time() - t_start) / 60, 1),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    save_json(res, out_dir / "metrics.json")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen1.5b")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--clips", default="all", help="'all', or 'test:K' / 'val:K' for fold K")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N clips only (smoke test)")
    a = ap.parse_args()
    cfg = load_config()
    if a.clips == "all":
        ids = pd.read_csv(path(cfg["paths"]["manifest"]))["clip_id"].tolist()
    else:
        part, k = a.clips.split(":")
        ids = load_json(path(cfg["paths"]["splits"]))[int(k)][part]
    ids = ids[:a.limit] if a.limit else ids
    res = run(a.model, ids, a.tag or f"zero_shot/{a.model}", a.adapter)
    print(json.dumps({k: v for k, v in res.items() if k != "generation"}, indent=1))
