# PROGRESS

## 2026-10-29 — Phase 0 started
- Read PROJECT_MANUAL_ThinkDeception_Repro.txt (v1.0) in full.
- Created repository skeleton (Section 4) and initialized git.
- Environment observed (not yet a project env):
  - GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM
  - System Python: 3.13.7 (manual recommends 3.10–3.11 → separate env needed)
  - git 2.51.2; ffmpeg NOT installed
  - OS: Windows 11 Pro
- Gate 0 questions (Section 2) sent to user — answers pending.

### Gate 0 answers
- Q1 Compute / budget: _pending_
- Q2 Dataset access: _pending_
- Q3 Deadline: _pending_
- Q4 Paid API acceptable: _pending_
- Q5 OS / Python: Windows 11, Python 3.13.7 system (observed)

### Next step
- Phase 1 discovery (paper summary, code/data search) → docs/paper_summary.md, docs/discovery.md

## 2026-10-29 — Gate 0 (partial) / Gate 1
- User: wants a scaled-down project runnable entirely on the laptop (no cloud).
- Phase 1 first pass: no official code/weights/data found (docs/discovery.md).
- Decision: build our own. Laptop plan in docs/LAPTOP_PLAN.md. A text LLM over
  extracted cues replaces Qwen2.5-Omni-7B on raw video.
- Still pending: RLTD download status, deadline, other datasets.

## 2026-10-30 — Phase 2 (environment)
- .venv with Python 3.11.4; torch 2.14.1+cu126 sees the RTX 3060 (CUDA 12.6).
- transformers 5.22.0, peft 0.21.2, trl 1.17.0, bitsandbytes 0.50.2 (4-bit NF4 layer tested on GPU: OK),
  librosa, parselmouth, mediapipe, opencv, scikit-learn. Pinned in requirements.txt.
- ffmpeg 9.0.2 installed via winget (Gyan.FFmpeg).
- Not yet done: LLM smoke test (manual §2.4), OpenFace 3.0 install check.
- Waiting on: user downloading RLTD into data/raw/rltd/.

## 2026-10-30 — Phase 3 (data pipeline, part 1)
- RLTD extracted to data/raw/rltd/ (from user's Downloads zip; __MACOSX skipped).
- manifest.csv: 121 clips (61 D / 60 T), all transcripts present. README typo handled.
- Splits: 5-fold trial-grouped (32 trials). 25/32 trials are single-label -> grouping is essential.
- Audio: 121 wav (16 kHz mono), 0 failures. tests/test_splits.py passes.
- Summary: outputs/data_summary.md
- Next: acoustic + visual features, then classical baselines.
