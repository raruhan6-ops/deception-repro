#!/usr/bin/env bash
# Manifest -> trial-independent splits -> 16 kHz mono audio.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python

"$PY" -m src.data.loaders
"$PY" -m src.data.splits
"$PY" -m src.data.extract_audio
"$PY" -m src.data.summary
