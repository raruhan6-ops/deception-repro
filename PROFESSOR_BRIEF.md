# Brief: scaled-down reproduction of ThinkDeception (arXiv 2606.18988)

**What I did.** I rebuilt the paper's pipeline on a laptop (6 GB GPU). The paper has no public code, weights or
data. Video and audio from the Real-Life Trial dataset (121 courtroom clips, 61 deceptive / 60 truthful) go through
OpenFace 3.0 (facial action units, emotion probabilities, gaze) and Praat (pitch, loudness, pauses). They become a
timestamped text "cue sheet". A small language model (Qwen2.5-1.5B) reads it and writes the paper's four reasoning
steps (text → face → voice → cross-modal conflict) before answering. I built 119 training reasoning chains with a
local 3B model and fine-tuned with QLoRA. All evaluation is 5-fold cross-validation **grouped by trial**, so no
courtroom appears in both training and test. Reinforcement learning (the paper's main contribution) was not run:
it needs a much larger GPU.

**Key numbers** (accuracy; chance = 50%; 95% CI from a trial-level bootstrap):

| System | Accuracy | Note |
|---|---|---|
| Transcript words only (TF-IDF + logistic regression) | 0.62 | best automatic baseline |
| Facial features (OpenFace 3.0) | 0.59 | mean over 10 random splits |
| Human-annotated gestures (shipped with dataset) | 0.75 | manual labels, reference only |
| Zero-shot Qwen2.5-3B over cue sheets | 0.54 [0.45, 0.67] | biased to "truthful" |
| **Fine-tuned Qwen2.5-1.5B (ours)** | **0.53 [0.44, 0.68]** | 91% valid format (0% before) |
| Paper, full method on RLTD (paper-reported, different setup) | 0.71 | 7B audio-video model, ~10k examples, RL |

**What I learned.**
1. Fine-tuning taught the *format* and number-grounding of the reasoning, but not the *task*. With ~70 examples per
   fold, accuracy stays within chance and the model's verdict follows a fold-specific bias (18–52% "deceptive").
2. The reasoning sounds plausible but is often invented. Automatic checks passed 119/121 chains, yet my own 1–5
   check of 30 chains averaged **2.3**. The fine-tuned model invents quotes and contradictions to justify answers.
3. The teacher model had to be shown the correct label to write the conclusion step, so the chains partly
   rationalise a known answer. I disclose this; the paper does not say how it handled it.
4. Evaluation design matters: random clip-level splits would leak trial identity (25 of 32 trials have one label),
   and one "good" split (0.66) fell to 0.59 when averaged over 10 splits.

**Caveat.** Automated lie detection is unreliable and must not be used for legal, employment or security
decisions. Fluent explanations make wrong answers more convincing, not more correct.

**Questions I would like to discuss.**
1. Deception data beyond US courtrooms, e.g. multilingual or Central Asian speech: what exists, and what consent and
   ethics approval would collecting interview data require?
2. Do deception cues (gaze, pitch, hesitation) generalise across cultures, and how would we test that fairly?
3. Is "reasoning-based" detection worth pursuing if reasoning can be fluent but unfaithful, and would detecting
   speech–behaviour *inconsistency* be a better-defined research target than "lying"?

*Full write-up: REPORT.md. Code and run instructions: README.md. Every deviation from the paper: DEVIATIONS.md.*
