# Laptop-scale plan ("Tier 0+1-lite")

Hardware: RTX 3060 Laptop 6 GB VRAM, i5-11400H, 16 GB RAM, Windows 11, Python 3.11.

## The core idea
The paper feeds raw video + audio into Qwen2.5-Omni-7B. That does not fit in
6 GB. Instead we keep the paper's *pipeline* and swap only the model:

    video ──► face cues (AUs/blendshapes + 8-class emotion probabilities, per 1 s window)
    audio ──► acoustic cues (F0, intensity, pauses, speech rate, per window)
    text  ──► transcript
                    │
                    ▼
            "cue sheet" (timestamped text/JSON)
                    │
                    ▼
    small text LLM (Qwen2.5-1.5B/0.5B-Instruct, LoRA)  ──► <Think><Step1..4></Think><Answer>

The 4-step CoT format, cue-conditioned CoT generation, SFT then optional GRPO
with format + accuracy rewards, and the curriculum sampler are all kept.
The LLM reads *extracted cues as text* rather than raw video. This is the
main deviation. The manual allows it (Section 11.2a), and it is recorded in
DEVIATIONS.md.

## Phases (all local)
| Phase | What | Where it runs | Rough time |
|---|---|---|---|
| A | Paper summary, discovery | — | 0.5 day |
| B | venv (Python 3.11), torch CUDA, ffmpeg | — | 0.5 day |
| C | RLTD loader, trial-independent k-fold splits | CPU | 0.5 day |
| D | Feature extraction: audio (parselmouth/librosa), face (OpenFace 3.0 if it installs on Windows, else MediaPipe blendshapes + an 8-class emotion model; to verify) | CPU/GPU | 1 day |
| E | Baselines: majority, LogReg/SVM/GBM on aggregated cues, k-fold CV, bootstrap CI | CPU, minutes | 0.5 day |
| F | Zero-shot: Qwen2.5-1.5B/3B-Instruct (4-bit) reasoning over the cue sheet | GPU | 0.5 day |
| G | CoT dataset: local teacher LLM writes 4-step CoT from cues; validator; spot-check CSV | GPU, ~hours | 1–2 days |
| H | QLoRA SFT of Qwen2.5-1.5B (or 0.5B) on CoT; eval with the same harness | GPU, ~1 h per fold | 1–2 days |
| I (stretch) | GRPO, LoRA on 0.5B, K=8, format + accuracy reward, curriculum sampler | GPU, slow | 2+ days |
| J | REPORT.md, PROFESSOR_BRIEF.md | — | 1 day |

## Expected results
RLTD has ~121 clips, so expect wide confidence intervals and accuracy
anywhere from roughly 50% to the 70s. Any differences of a few points
will not be meaningful. The value of the project is the full, honest pipeline, not the number.

## Blocking inputs
- RLTD downloaded into data/raw/rltd/ (we do not redistribute it).
