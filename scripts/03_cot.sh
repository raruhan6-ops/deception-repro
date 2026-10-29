#!/usr/bin/env bash
# Cue sheets -> zero-shot LLM baselines -> CoT dataset (teacher LLM) -> validation report + spot-check sheet.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python
export HF_HUB_OFFLINE=1   # models must already be downloaded (src.utils.download_weights)

"$PY" -m src.data.cue_sheet
"$PY" -m src.eval.zero_shot --model qwen1.5b   # ~20 min
"$PY" -m src.eval.zero_shot --model qwen3b     # ~1.5 h
"$PY" -m src.data.build_cot --model qwen3b     # several hours (sequential generation)
"$PY" -m src.data.spot_check
