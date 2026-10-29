#!/usr/bin/env bash
# Print GPU, CUDA, library versions, ffmpeg presence and free disk (manual §2.3).
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "nvidia-smi not found"

echo "== Python / libraries =="
"$PY" - <<'EOF'
import importlib, platform, sys
print("python", sys.version.split()[0], platform.platform())
try:
    import torch
    print("torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available())
except ImportError:
    print("torch NOT INSTALLED")
for name in ["transformers", "peft", "trl", "accelerate", "datasets", "bitsandbytes",
             "sklearn", "librosa", "parselmouth", "mediapipe", "cv2"]:
    try:
        m = importlib.import_module(name)
        print(name, getattr(m, "__version__", "?"))
    except Exception as e:
        print(name, "NOT AVAILABLE", type(e).__name__)
EOF

echo "== ffmpeg =="
if command -v ffmpeg >/dev/null; then ffmpeg -version | head -1
elif [ -x "$LOCALAPPDATA/Microsoft/WinGet/Links/ffmpeg.exe" ]; then
    "$LOCALAPPDATA/Microsoft/WinGet/Links/ffmpeg.exe" -version | head -1
else echo "ffmpeg NOT FOUND"; fi

echo "== Disk =="
df -h . | tail -1
