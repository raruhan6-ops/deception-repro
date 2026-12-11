# deception-repro

A scaled-down, laptop-runnable reproduction of **ThinkDeception** (arXiv [2606.18988](https://arxiv.org/abs/2606.18988)), which reframes
multimodal deception detection as step-by-step chain-of-thought (CoT) reasoning by a language model.

> **Research use only.** Automated lie detection is unreliable. Accuracies in this project
> and in the paper (roughly 50–77%) are far from good enough for any real decision about a person.
> Do not use this for legal, employment, security or any other decisions about people.

**Status (2026-12-11):** Tier 0 (data, features, classical baselines) complete. Zero-shot LLM
baselines, CoT dataset (119/121 clips) and 5-fold QLoRA fine-tuning complete (re-run on 2026-12-11
after fixing a training-length bug, see PROGRESS.md). Human
spot-check done (30 chains, mean 2.3/5, one non-expert reviewer). Write-up: [REPORT.md](REPORT.md),
one-page summary: [PROFESSOR_BRIEF.md](PROFESSOR_BRIEF.md). Live log: [PROGRESS.md](PROGRESS.md).

---

## 1. What this reproduces, and what it changes

The paper feeds raw video, audio and text into Qwen2.5-Omni-7B, fine-tunes it on ~10,000
reasoning chains ("Deception-10K"), then trains it further with reinforcement learning (GRPO).
Neither code, weights nor data were released, and the model does not fit a 6 GB laptop GPU.

This project keeps the paper's **pipeline** and swaps only the model:

```
video ─► OpenFace 3.0: 8-class emotion probabilities, 8 AU outputs, gaze   ┐
audio ─► Praat: pitch (F0), loudness, pauses, speech rate                   ├─► timestamped "cue sheet" (text, 2 s segments)
text  ─► dataset transcript                                                 ┘          │
                                                                                       ▼
                         small text LLM (Qwen2.5-1.5B-Instruct, QLoRA) ─► <Think> 4 steps </Think> <Answer>Truthful|Deceptive</Answer>
```

Kept from the paper: the 4-step reasoning format (Textual Semantic Anchoring → Visual Cue
Decoding → Acoustic Feature Mapping → Cross-Modal Conflict Reflection), cue-conditioned CoT
generation, emotion *distributions* rather than hard labels, supervised fine-tuning, and the
four difficulty tiers for the curriculum.

Changed: text-only LLM over extracted cues; one small dataset (RLTD, 121 clips); trial-grouped
cross-validation instead of cross-dataset testing; a 3B local teacher instead of Qwen3-Omni-30B;
QLoRA instead of full fine-tuning. Every difference and its reason: [DEVIATIONS.md](DEVIATIONS.md).

## 2. Results so far

All numbers are **ours** unless marked paper-reported. Chance level is **50%** (61 deceptive / 60 truthful).
Evaluation: 5-fold cross-validation with folds **grouped by trial**, so no person or courtroom appears in both
training and test. 95% confidence intervals use a cluster bootstrap over trials.

### Classical baselines (`outputs/baselines.md`)

| Features | Accuracy, main split (seed 42) | Mean over 10 other split seeds |
|---|---|---|
| Majority class | 0.413 | 0.413 |
| Acoustic (pitch, pauses, loudness) | 0.496–0.537 | ≈0.49 (chance) |
| Visual (OpenFace 3.0) | 0.488–0.661 | 0.51–0.59 |
| Acoustic + visual | 0.529–0.579 | ≈0.54 |
| Transcript (TF-IDF) | 0.587–0.620 | ≈0.62 |
| Human gesture annotations (reference) | 0.711–0.769 | ≈0.75 |

Main-split ranges span logistic regression, RBF SVM and gradient boosting. The robustness column reruns
one or two models per feature set: acoustic SVM; visual logistic regression and gradient boosting;
A+V gradient boosting; text and gestures logistic regression. Points to note:

- The best single number (visual + gradient boosting, 0.661) comes from a lucky split. Over 10
  other split seeds it averages 0.586.
- Confidence intervals are about ±10–15 points and most include 50%.
- The majority-class baseline sits *below* 50% because of how balanced data interacts with
  grouped folds. 50% is the meaningful chance line.
- The human gesture labels are manual annotations shipped with the dataset, not automatic
  features. They serve as an upper reference.

### Zero-shot LLM over cue sheets (`outputs/zero_shot/`)

All LLM runs: greedy decoding, `max_new_tokens` 1024, all 121 clips.

| Model | Format valid | Unparseable | Accuracy (unparseable = wrong) | Accuracy on parsed outputs |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 0% | 76% | 0.116 [0.08, 0.18] | 0.48 (n = 29) |
| Qwen2.5-3B-Instruct (4-bit) | 32% | 4% | 0.537 [0.45, 0.67] | 0.560 (n = 116) |
| Paper: zero-shot Qwen2.5-Omni-7B (paper-reported, different data) | | | avg 49.17% | |

The 3B model follows the format far more often, but its accuracy is not distinguishable from chance
(the CI includes 0.5) and it is biased towards "Truthful" (predicts Deceptive 21% of the time; caught
16 of 59 parsed deceptive clips). Every decimal it cited in format-valid outputs appears in the cue sheet.
An earlier run with a 700-token cap truncated many outputs; those numbers are superseded (see PROGRESS.md).

### CoT dataset (`outputs/cot/validation_report.json`)

119 of 121 clips have a chain that passed all automatic checks (73% on the first attempt; mean 1.36 attempts).
Rejected attempts: 43 mentioned unmeasured modalities (e.g. "eye contact"), 7 argued for the opposite
verdict, 4 cited numbers not in the cues. Difficulty tiers: 59 truthful, 25 / 25 / 7 deceptive at
levels 1 / 2 / 3, and 3 deceptive clips that fit no tier. Known weaknesses that the automatic checks miss:
Step 1 is sometimes cut off by the 200-token limit; Step 4 sometimes links evidence the cues do not link
(e.g. ties a facial emotion to a moment in the story). The "conflict" keyword rule fires on 81% of chains,
so tier 3 is likely over-assigned.

### Fine-tuned (SFT) model

Qwen2.5-1.5B-Instruct + QLoRA, one adapter per trial-grouped fold, each evaluated only on its own
held-out test trials; predictions pooled over all 121 clips (`outputs/sft/table.md`).

| System | Format valid | Unparseable | Accuracy (unparseable = wrong) | macro-F1 | Accuracy on parsed outputs |
|---|---|---|---|---|---|
| SFT, Qwen2.5-1.5B (pooled, 5 folds) | 91% | 9% | 0.529 [0.44, 0.68] | 0.537 | 0.582 (n = 110) |
| Zero-shot Qwen2.5-1.5B (same base) | 0% | 76% | 0.116 [0.08, 0.18] | 0.181 | 0.48 (n = 29) |
| Zero-shot Qwen2.5-3B | 32% | 4% | 0.537 [0.45, 0.67] | 0.511 | 0.560 (n = 116) |

| Fold | Test clips | Train CoTs | Best val loss | ACC | Format valid | Pred. Deceptive | Minutes | Peak VRAM |
|---|---|---|---|---|---|---|---|---|
| 0 | 33 | 64 | 0.962 | 0.364 | 88% | 21% | 12.0 | 5.9 GB |
| 1 | 23 | 64 | 0.945 | 0.522 | 91% | 29% | 12.5 | 5.9 GB |
| 2 | 22 | 78 | 0.899 | 0.545 | 95% | 52% | 13.5 | 5.5 GB |
| 3 | 23 | 77 | 0.900 | 0.652 | 96% | 32% | 10.5 | 5.9 GB |
| 4 | 20 | 67 | 0.909 | 0.650 | 85% | 18% | 11.9 | 5.9 GB |

What this shows, honestly:
- Fine-tuning **taught the output format** (0% -> 91% format-valid for the same 1.5B base) and kept
  the reasoning grounded (on average 95.5% of decimals cited in steps 2-3 appear in the cue sheet).
- It did **not** reliably teach deception detection: pooled accuracy 0.529 has a CI that includes chance,
  is below the TF-IDF transcript baseline (~0.62) and matches zero-shot 3B. The predicted-Deceptive rate
  varies from 18% to 52% between folds, i.e. the model picks up a fold-dependent bias, not a stable signal.
- Unparseable outputs (11/121) come from three patterns: a verdict in prose (often bolded) with no `<Answer>` tag (6),
  enumerating time windows or z-scores until the 1024-token cap (4), and refusing to decide (1). The strict scorer
  was not changed after seeing test outputs; the lenient parser (fixed beforehand) recovers none of them.
- The first SFT run (pooled ACC 0.471, 87% format-valid) trained with `max_length` 3072, which cut 6 of the
  119 training examples before their `<Answer>` tag. The fixed run uses 4352; the old outputs are kept in
  `outputs/sft_maxlen3072/` for comparison. The gain (57 -> 64 of 121 correct) is within the CI.
- Paper-reported ThinkDeception numbers (7B omni-model, raw audio/video, larger data) are not
  comparable to these; this repo reproduces the pipeline, not the result.

## 3. Requirements

- Windows 11 or Linux, Python **3.11**
- NVIDIA GPU with a CUDA 12.x driver. Tested on an RTX 3060 Laptop (6 GB VRAM), i5-11400H, 16 GB RAM.
  Feature extraction and the baselines also run on CPU, only slower. The LLM steps need the GPU.
- [ffmpeg](https://ffmpeg.org/) on PATH (Windows: `winget install Gyan.FFmpeg`)
- Disk: about 20 GB (Python environment ~6 GB, models ~10 GB, data ~0.5 GB)
- Git Bash (Windows) or any POSIX shell to run the `scripts/*.sh` files

## 4. Setup

```bash
git clone <this repo> deception-repro && cd deception-repro

# 1. environment
py -3.11 -m venv .venv                          # Linux: python3.11 -m venv .venv
.venv/Scripts/python -m pip install --upgrade pip   # Linux: .venv/bin/python
.venv/Scripts/python -m pip install -r requirements.txt

# 2. OpenFace 3.0, WITHOUT its dependencies
#    (its hard pins numpy==1.26.4 / huggingface_hub==0.21.0 would break transformers)
.venv/Scripts/python -m pip install --no-deps openface-test==0.1.26

# 3. weights: OpenFace (~105 MB) + Qwen2.5-1.5B (~3 GB) + Qwen2.5-3B (~6 GB)
.venv/Scripts/python -m src.utils.download_weights

# 4. check the environment
bash scripts/00_check_env.sh
```

`requirements.txt` pins the packages the code uses directly. `requirements-lock.txt` is the full
`pip freeze` of the environment that produced the results.

## 5. Data

The project uses the **Real-life Trial** deception dataset (Pérez-Rosas et al., ICMI 2015):
121 courtroom clips (61 deceptive, 60 truthful) with transcripts and gesture annotations.
It is **not redistributed** here. Obtain it from the authors at the University of Michigan (Mohamed Abouelenien's
[resources page](https://public.websites.umich.edu/~zmohamed/resources.html)), and follow their terms.

Unzip so that this path exists:

```
data/raw/rltd/Real-life_Deception_Detection_2016/
    Clips/{Deceptive,Truthful}/*.mp4
    Transcription/{Deceptive,Truthful}/*.txt
    Annotation/All_Gestures_Deceptive and Truthful.csv
    README.txt
```

Skip the `__MACOSX/` folder in the zip.

## 6. Running the pipeline

Run every command from the repo root. On Linux, replace `.venv/Scripts/python` with `.venv/bin/python`.
Approximate times are for the RTX 3060 Laptop.

| Step | Command | Produces | Time |
|---|---|---|---|
| 1. Manifest, splits, audio | `bash scripts/01_prepare_data.sh` | `data/processed/manifest.csv`, `splits.json`, `audio/*.wav`, `outputs/data_summary.md` | ~1 min |
| 2. Features + classical baselines | `bash scripts/02_features_baselines.sh` | `data/processed/{acoustic,visual}/*.json`, `outputs/baselines/` | ~40 min |
| 3. Cue sheets, zero-shot, CoT dataset | `bash scripts/03_cot.sh` | `data/processed/cue_sheets.json`, `outputs/zero_shot/`, `data/cot/all.jsonl`, `outputs/cot/` | several hours |
| 4. QLoRA SFT per fold + evaluation | `bash scripts/04_sft.sh` | `outputs/sft/fold*/`, `outputs/sft/table.md` | ~1.5–2 h |

Individual steps can be run on their own, for example:

```bash
.venv/Scripts/python -m src.eval.zero_shot --model qwen1.5b --limit 4          # smoke test on 4 clips
.venv/Scripts/python -m src.data.build_cot --model qwen3b --limit 6           # try the CoT teacher on 6 clips
.venv/Scripts/python -m src.train.sft --fold 0                                # fine-tune one fold
.venv/Scripts/python -m src.eval.zero_shot --model qwen1.5b-4bit \
    --adapter outputs/sft/fold0/adapter --clips test:0 --tag sft/fold0/test    # evaluate it
```

### Human spot-check

`src.data.spot_check` writes `outputs/cot/spot_check.csv`: 30 random generated chains next to
their cue sheets. A person scores each chain's factual consistency from 1 to 5. The report may claim
human review only if this is actually done. The automatic checks cannot catch every error, such as
a pitch *rise* described as a *drop*.

### Tests

```bash
.venv/Scripts/python -m pytest -q tests
```

The tests cover: no trial leakage across splits; the cluster bootstrap; the CoT format parser (an
unparseable output is never mapped to a label); number grounding; difficulty tiers; and the CoT
quality filters (label leaks, arguing the opposite verdict, modalities that were never measured).

## 7. How the main pieces work

- **Splits** (`src/data/splits.py`). RLTD has no speaker IDs, so clips are grouped by the trial name in
  its README. 25 of 32 trials contain only one label, so a random clip-level split would let a model
  learn *who* or *which courtroom* instead of deception. A README typo (`trial_truth_008` listed twice)
  is corrected by position.
- **Visual cues** (`src/data/extract_visual.py`). OpenFace 3.0 at 5 fps: RetinaFace detection, then the
  multitask model's emotion softmax, AU outputs and gaze. These are averaged over 2 s windows. The release
  does not document which AUs its 8 outputs are, so they are reported as `au_0`…`au_7` and never named.
- **Acoustic cues** (`src/data/extract_acoustic.py`). Praat F0 (75–500 Hz), intensity, voiced
  fraction and pauses (≥0.25 s and 25 dB below the clip maximum) per 2 s window. Speech rate is
  measured per clip, because RLTD has no word timings.
- **Cue sheet** (`src/data/cue_sheet.py`). Per segment: the top 3 emotion probabilities, AU channels in the
  dataset's top 10% (a label-free threshold), gaze shifts, and pitch/loudness with z-scores relative to
  the speaker's own clip average.
- **CoT dataset** (`src/data/build_cot.py`). Steps 2–3 are generated by code from the cue values, so every
  number is real. Steps 1 and 4 come from a local teacher LLM in two plain-text calls. Step 1 does
  **not** see the label. Step 4 **does** see it, because SFT targets must reach the correct answer,
  which risks after-the-fact rationalisation. Candidates are resampled when they fail format,
  number-grounding, label-leak, opposite-verdict, "Step N" meta-reference or unmeasured-modality checks.
  Prompts are in `configs/prompts/`.
- **Format** (`src/data/validate_cot.py`). `<Think><Step1>…</Step1>…<Step4>…</Step4></Think><Answer>Truthful|Deceptive</Answer>`.
  The answer is parsed strictly; a lenient parse is reported separately.
- **SFT** (`src/train/sft.py`). QLoRA (4-bit NF4 base, LoRA r=16 on all attention and MLP projections),
  loss on the completion only, up to 3 epochs, and the best epoch chosen by validation loss. Test clips of a
  fold are never used in its training or model selection. Per-fold test predictions are pooled into one
  121-clip evaluation (`src/eval/summarize.py`).

Configuration: `configs/base.yaml` (paths, seed, windows), `configs/llm.yaml` (models, decoding),
`configs/sft.yaml` (LoRA and training). The seed is 42 throughout. Zero-shot decoding is greedy.

## 8. Repository layout

```
configs/            base.yaml, llm.yaml, sft.yaml, prompts/ (system, teacher_step1, teacher_step4)
src/data/           loaders, splits, extract_{audio,acoustic,visual}, cue_sheet, cot_templates,
                    build_cot, validate_cot, spot_check, summary
src/eval/           metrics, baselines, split_robustness, zero_shot, summarize
src/train/          sft
src/utils/          io, seed, llm, download_weights
scripts/            00_check_env … 04_sft (pipeline entry points)
tests/              pytest unit tests
REPORT.md  PROFESSOR_BRIEF.md   # final write-up; one-page summary
data/  weights/  outputs/   generated locally, not committed (dataset licence, size)
PROGRESS.md  DEVIATIONS.md  # running log; every difference from the paper
```

## 9. Known limitations

- 121 clips from 32 trials, with one trial holding 33 clips: wide confidence intervals and uneven folds.
- Labels come from court verdicts and exonerations, not from ground truth about each statement.
- Courtroom audio is noisy. F0 maxima often hit the 500 Hz ceiling.
- The text LLM sees summarised cues, not the video. Anything OpenFace or Praat misses is invisible to it.
- The teacher sees the label for Step 4 (see above). The chains have not been reviewed by experts.
- Not implemented: GRPO / VAC-GRPO reinforcement learning (manual Tiers 2–3).

## 10. References

- ThinkDeception: A Progressive Reinforcement Learning Framework for Interpretable Multimodal Deception Detection. arXiv:2606.18988.
- V. Pérez-Rosas, M. Abouelenien, R. Mihalcea, M. Burzo. *Deception Detection using Real-life Trial Data.* ICMI 2015.
- OpenFace 3.0: A Lightweight Multitask System for Comprehensive Facial Behavior Analysis. arXiv:2506.02891.
- Qwen2.5 models: huggingface.co/Qwen.
