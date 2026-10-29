#!/usr/bin/env bash
# QLoRA SFT on each trial-grouped fold, evaluate on that fold's test clips, then pool.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python
export HF_HUB_OFFLINE=1

for k in 0 1 2 3 4; do
  "$PY" -m src.train.sft --fold "$k"
  "$PY" -m src.eval.zero_shot --model qwen1.5b-4bit --adapter "outputs/sft/fold$k/adapter" \
        --clips "test:$k" --tag "sft/fold$k/test"
done
"$PY" -m src.eval.summarize
