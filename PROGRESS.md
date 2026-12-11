# PROGRESS

## 2026-10-29 — Phase 0 started
- Read the project manual (v1.0; not included in the repo) in full.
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
- Phase 1 discovery (paper summary, code/data search) (working notes; not included in the repo)

## 2026-10-29 — Gate 0 (partial) / Gate 1
- User: wants a scaled-down project runnable entirely on the laptop (no cloud).
- Phase 1 first pass: no official code/weights/data found.
- Decision: build our own. A text LLM over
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

## 2026-10-30 — Phase 3 part 2 + Phase 4 (baselines)
- Acoustic cues (parselmouth): 121/121, 0 failures. Caveat: f0_max often at the 500 Hz ceiling (noisy courtroom audio).
- OpenFace 3.0: package read before install; installed --no-deps (its hard pins would downgrade numpy/hf-hub).
  Weights from the HF repo linked in the official README. First run failed on all clips (float64 bug in my
  wrapper, caught by the error log); fixed. 121/121, mean face fraction 0.99, min 0.62.
- Baselines: outputs/baselines.md. Text ~0.62, visual ~0.59, acoustic ~chance, human gestures ~0.75.
  Best seed-42 number (visual gboost 0.661) is a lucky split: 0.586 averaged over 10 split seeds.
- DECISION GATE 2: show baselines to user; confirm moving on to zero-shot LLM + CoT + SFT.

## 2026-10-30 — Phase 4b (zero-shot LLM over cue sheets)
- Qwen2.5-1.5B-Instruct (bf16, greedy, fixed prompt configs/prompts/system.txt), all 121 clips, 19.4 min:
  format_ok 0/121; unparseable 83%; strict ACC 0.083 (unparseable = wrong); on the 20 parsed: ACC 0.50,
  80% "Truthful". Smoke test showed invented values (AU channels not in cues). Raw outputs: outputs/zero_shot/qwen1.5b/.
- Qwen2.5-3B-Instruct (4-bit): first attempt failed (network error reaching huggingface.co); retrying.
- Pending after 3B: rebuild cue sheets with zip_longest fix (lie_021 had 1 dropped visual window), then build CoT.
- (later) Qwen2.5-3B zero-shot (4-bit, greedy), 121 clips, 58 min: format_ok 31%, unparseable 9%, strict ACC 0.496
  [0.40, 0.63]; parsed-only 0.545 (n=110); predicts Deceptive 21%. NOTE: 1.5B run used cue sheets before the
  zip_longest fix (differs only for trial_lie_021, one visual window); 3B used the fixed sheets.

## 2026-10-30 — Phase 5 (CoT dataset)
- 1.5B as teacher rejected: ignored tags; misread evidence ("drop" for a rise), invented eye contact/body
  language, argued against its own answer. Teacher split into two plain-text calls + quality filters.
- 3B teacher (4-bit, T=0.7, up to 4 tries): 119/121 kept, 73% first try. Failed: trial_lie_014 (unseen modality),
  trial_truth_022 (ungrounded number). Tiers: d0 59, d1 25, d2 25, d3 7, none 3. Ic rate 81% (keyword rule too loose).
- outputs/cot/validation_report.json, outputs/cot/spot_check.csv (30 rows) -> NEEDS USER REVIEW (1-5 scores).

## 2026-10-30 — Phase 6 (SFT)
- First launch failed: transformers 5 removed warmup_ratio; now warmup_steps=0.1 (float = ratio). Running all 5 folds.
- Fold 0: ~32 s/step, 24 steps; VRAM ~6.0 GB (at the limit).
- BUG (mine): generation cap max_new_tokens=700 truncated outputs. Fold-0 SFT: all 8 unparseable hit the cap
  (training CoTs mean 656 / max 873 tokens). Zero-shot: 76/101 (1.5B) and 11/11 (3B) unparseable hit the cap.
  Raised to 1024 (from training-data lengths, not test results). Folds 1-4 evaluate at 1024; fold 0 and both
  zero-shot runs must be re-run at 1024 before reporting. Pre-fix fold-0 result (cap 700): format 76%,
  ACC 0.333, predicts Deceptive 8% on a 22D/11T test fold (Jodi Arias trial).

## 2026-10-30 — Phase 6 results (all at max_new_tokens 1024)
- Re-ran fold-0 SFT eval and both zero-shot runs at 1024; outputs/zero_shot/* overwritten, cap-700 numbers superseded.
- SFT pooled (121 clips, 5 trial-grouped folds): format 87%, unparseable 12%, strict ACC 0.471 [0.41, 0.57],
  macro-F1 0.486; parsed-only 0.533 (n=107); predicts Deceptive 30%. Per-fold ACC 0.39-0.52; predicted-Deceptive
  rate 6%-55% across folds (fold-dependent bias). Grounded decimals 97.5%. ~14 min/fold, peak VRAM 4.75 GB.
- Zero-shot 1.5B: format 0%, unparseable 76%, strict ACC 0.116; 3B: format 32%, unparseable 4%, strict ACC 0.537
  [0.45, 0.67], predicts Deceptive 21%.
- Conclusion: SFT teaches format and grounding, not deception detection (at chance; text baseline ~0.62 is better).
- Unparseable SFT outputs: bolded verdict without <Answer> tag, enumeration to the cap, refusal. Strict scorer
  NOT changed after seeing test outputs; lenient parser recovers none.
- Next: user spot-check scores (outputs/cot/spot_check.csv), then REPORT.md + PROFESSOR_BRIEF.md (manual §13).

## 2026-10-30 — Phase 7 (reporting)
- Spot-check scored by the user (non-expert): 30 training chains, factual consistency mean 2.3/5
  (1:4, 2:15, 3:9, 4:2, 5:0); truthful 2.5 (n=17), deceptive 2.1 (n=13). Automatic checks pass but chains are
  mostly not faithful to the cues.
- Error analysis of 5 correct + 5 wrong SFT outputs: invented contradictions/quotes, misread units, "eye contact"
  in 18/121 outputs; hesitation/inconsistency language in Step 1 for 80% truthful vs 87% deceptive clips.
- REPORT.md and PROFESSOR_BRIEF.md drafted. DECISION GATE 6: user to review claims and wording before sharing.

## 2026-12-11 — SFT re-run (training-length bug)
- Review found SFT max_length 3072 truncated 6/119 training examples (prompt + CoT up to 4174 tokens):
  trial_truth_004/007 lost the whole completion, trial_truth_010, trial_lie_002/005/036 lost the end incl. <Answer>.
  Each fold trained on 4 of them. Raised max_length to 4352; sft.py now fails if any example is longer.
- Re-ran all 5 folds + eval (cap 1024, same splits/seed). First-run outputs kept in outputs/sft_maxlen3072/.
- Pooled: strict ACC 0.529 [0.44, 0.68] (was 0.471), macro-F1 0.537, format 91% (was 87%), unparseable 11 (was 14;
  4 hit the cap, was 6), parsed-only 0.582 (n=110), predicts Deceptive 30%. Per-fold ACC 0.36-0.65, predicted-
  Deceptive 18%-52%. Grounded decimals 95.5%. Peak VRAM 5.9 GB, ~11-14 min/fold.
- Conclusion unchanged: within chance, below the TF-IDF baseline. README, REPORT, PROFESSOR_BRIEF updated.
  REPORT §6 qualitative examples still come from the first run (labelled as such); counts were recomputed.
