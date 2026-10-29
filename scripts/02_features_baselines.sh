#!/usr/bin/env bash
# Acoustic + OpenFace 3.0 visual cues, then classical baselines and split-seed robustness.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python

"$PY" -m src.data.extract_acoustic
"$PY" -m src.data.extract_visual          # GPU recommended; ~35 min for 121 clips on an RTX 3060 Laptop
"$PY" -m src.eval.baselines
"$PY" -m src.eval.split_robustness | tee outputs/baselines/split_seed_robustness.md
