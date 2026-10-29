"""Load a Qwen2.5 instruct model (bf16 or 4-bit NF4) and run batched chat generation."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.utils.io import ROOT


def load_model(model_id: str, load_4bit: bool, adapter: str | None = None):
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"  # decoder-only batched generation
    kwargs = {"device_map": "cuda", "dtype": torch.bfloat16}
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def system_prompt(llm_cfg: dict) -> str:
    return (ROOT / llm_cfg["system_prompt"]).read_text(encoding="utf-8").strip()


def chat_messages(system: str, cue_sheet: str) -> list[dict]:
    return [{"role": "system", "content": system},
            {"role": "user", "content": cue_sheet + "\n\nAnalyse this clip in the required format."}]


@torch.no_grad()
def generate(model, tok, message_lists: list[list[dict]], max_new_tokens: int, do_sample: bool = False,
             temperature: float = 1.0) -> list[str]:
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in message_lists]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                         temperature=temperature if do_sample else None, top_p=None, top_k=None,
                         pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
