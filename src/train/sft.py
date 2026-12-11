"""QLoRA SFT on the CoT dataset, one run per trial-grouped fold (manual Phase 6).

Train = fold's train clips with a valid CoT; eval loss on the fold's val clips each epoch;
the best epoch by val loss is kept (early-stopping guard, manual §10.7). Loss is computed
only on the assistant completion (CoT + answer), not on the prompt (manual §10.4).
The fold's test clips are never used here; evaluate them afterwards with
  python -m src.eval.zero_shot --model qwen1.5b-4bit --adapter outputs/sft/foldK/adapter --clips test:K
"""
import argparse
import json
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from src.utils.io import load_config, load_json, path, save_json
from src.utils.llm import chat_messages, system_prompt
from src.utils.seed import set_seed


def load_cot() -> dict[str, dict]:
    with open(path("data/cot/all.jsonl"), encoding="utf-8") as f:
        return {r["clip_id"]: r for r in map(json.loads, f)}


def make_dataset(ids, cots, sheets, system) -> tuple[Dataset, int]:
    rows, skipped = [], 0
    for cid in ids:
        if cots.get(cid, {}).get("cot") is None:
            skipped += 1
            continue
        rows.append({"prompt": chat_messages(system, sheets[cid]),
                     "completion": [{"role": "assistant", "content": cots[cid]["cot"]}]})
    return Dataset.from_list(rows), skipped


def check_lengths(datasets, tok, max_length: int) -> None:
    """Fail instead of letting the trainer cut the completion (and its <Answer>) off the end."""
    for ds in datasets:
        for r in ds:
            text = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False)
            n = len(tok(text)["input_ids"])
            if n > max_length:
                raise ValueError(f"example of {n} tokens exceeds max_length {max_length}; raise it in configs/sft.yaml")


def main(fold: int):
    cfg, llm_cfg, sft = load_config(), load_config("llm"), load_config("sft")
    set_seed(cfg["seed"])
    split = load_json(path(cfg["paths"]["splits"]))[fold]
    sheets = load_json(path(cfg["paths"]["processed"]) / "cue_sheets.json")
    cots, system = load_cot(), system_prompt(llm_cfg)
    train_ds, skip_tr = make_dataset(split["train"], cots, sheets, system)
    val_ds, skip_va = make_dataset(split["val"], cots, sheets, system)
    model_id = llm_cfg["models"][sft["model"]]["id"]
    out_dir = path(cfg["paths"]["outputs"]) / "sft" / f"fold{fold}"

    tok = AutoTokenizer.from_pretrained(model_id)
    check_lengths([train_ds, val_ds], tok, sft["train"]["max_length"])
    model =AutoModelForCausalLM.from_pretrained(
        model_id, device_map="cuda", dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16,
                                               bnb_4bit_use_double_quant=True))
    t = sft["train"]
    args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=t["epochs"], learning_rate=t["lr"],
        per_device_train_batch_size=t["per_device_batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=t["grad_accum"],
        warmup_steps=t["warmup_ratio"],  # transformers 5: a float in [0, 1) is a ratio of total steps
        weight_decay=t["weight_decay"], lr_scheduler_type=t["lr_scheduler"],
        max_length=t["max_length"], completion_only_loss=True, gradient_checkpointing=True,
        bf16=True, logging_steps=2, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", seed=cfg["seed"],
    )
    lora = LoraConfig(r=sft["lora"]["r"], lora_alpha=sft["lora"]["alpha"], lora_dropout=sft["lora"]["dropout"],
                      target_modules=sft["lora"]["target_modules"], task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tok, peft_config=lora)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    trainer.save_model(str(out_dir / "adapter"))
    save_json({"fold": fold, "model": model_id, "n_train": len(train_ds), "n_val": len(val_ds),
               "skipped_no_cot": {"train": skip_tr, "val": skip_va},
               "best_eval_loss": trainer.state.best_metric, "best_checkpoint": trainer.state.best_model_checkpoint,
               "minutes": round((time.time() - t0) / 60, 1),
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "log_history": trainer.state.log_history, "config": sft}, out_dir / "train_log.json")
    print(f"[sft] fold {fold}: n_train {len(train_ds)}, best eval_loss {trainer.state.best_metric}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    main(ap.parse_args().fold)
