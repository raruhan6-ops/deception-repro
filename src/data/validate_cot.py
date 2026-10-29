"""CoT format: parsing and validation (manual §9.1, §9.3). Shared by eval, data building and rewards.

Tag scheme (chosen by us; the paper's exact spelling is unspecified, see DEVIATIONS.md):
  <Think>
  <Step1>Textual Semantic Anchoring: ...</Step1>
  <Step2>Visual Cue Decoding: ...</Step2>
  <Step3>Acoustic Feature Mapping: ...</Step3>
  <Step4>Cross-Modal Conflict Reflection: ...</Step4>
  </Think>
  <Answer>Truthful|Deceptive</Answer>
"""
import re

LABELS = {"truthful": 0, "deceptive": 1}
STEP_NAMES = ["Textual Semantic Anchoring", "Visual Cue Decoding",
              "Acoustic Feature Mapping", "Cross-Modal Conflict Reflection"]

ANSWER_RE = re.compile(r"<Answer>\s*(Truthful|Deceptive)\s*</Answer>", re.IGNORECASE)
LENIENT_RE = re.compile(r"(?:answer|verdict|final)\W{0,5}\s*(truthful|deceptive)\b", re.IGNORECASE)
FULL_RE = re.compile(
    r"^\s*<Think>\s*"
    + r"\s*".join(rf"<Step{i}>(.+?)</Step{i}>" for i in range(1, 5))
    + r"\s*</Think>\s*<Answer>\s*(Truthful|Deceptive)\s*</Answer>\s*$",
    re.IGNORECASE | re.DOTALL,
)
TIME_RE = re.compile(r"\[(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*s\]")


def parse_answer(text: str) -> int | None:
    """Strict: the LAST well-formed <Answer> tag. None if absent (never mapped to a label)."""
    found = ANSWER_RE.findall(text or "")
    return LABELS[found[-1].lower()] if found else None


def parse_answer_lenient(text: str) -> int | None:
    """Fallback reported SEPARATELY from strict parsing, e.g. 'Answer: Deceptive'."""
    strict = parse_answer(text)
    if strict is not None:
        return strict
    found = LENIENT_RE.findall(text or "")
    return LABELS[found[-1].lower()] if found else None


def parse_steps(text: str) -> list[str] | None:
    m = FULL_RE.match(text or "")
    return [m.group(i).strip() for i in range(1, 5)] if m else None


def format_ok(text: str) -> bool:
    """All four steps in order inside <Think>, one valid <Answer>, nothing else around them."""
    return parse_steps(text) is not None


def validate(text: str, label: int | None = None, duration_s: float | None = None,
             cue_text: str | None = None, max_chars: int = 4000) -> dict:
    """Checks from manual §9.3. Numeric check: decimals cited in steps 2-3 must appear in the cue sheet."""
    steps = parse_steps(text)
    pred = parse_answer(text)
    out = {"format_ok": steps is not None, "answer": pred,
           "answer_matches_label": None if label is None or pred is None else pred == label,
           "length_ok": len(text or "") <= max_chars}
    if steps and duration_s is not None:
        spans = [(float(a), float(b)) for s in steps for a, b in TIME_RE.findall(s)]
        out["timestamps_ok"] = all(0 <= a <= b <= duration_s + 2.0 for a, b in spans)
    if steps and cue_text is not None:
        nums = re.findall(r"\d+\.\d+", steps[1] + " " + steps[2])
        out["n_numbers"] = len(nums)
        out["numbers_grounded_frac"] = (sum(n in cue_text for n in nums) / len(nums)) if nums else None
    return out
