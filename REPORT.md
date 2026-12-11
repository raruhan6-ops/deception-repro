# A scaled-down reproduction of ThinkDeception on a laptop

**Reference paper:** ThinkDeception: chain-of-thought multimodal deception detection (arXiv 2606.18988).
**Date:** 2026-10-30, SFT results updated 2026-12-11. **Code:** this repository. **Hardware:** one laptop (RTX 3060 Laptop, 6 GB VRAM).

> **Ethics note, up front.** Automated lie detection is unreliable. The best accuracies in this project and in the
> paper are roughly 50–77%, which means many people would be judged wrongly. Nothing here may be used for legal,
> employment, security or any other decision about a real person. This is a study of a research method.

All numbers are **ours** unless marked **paper-reported**.

---

## 1. Goal and honest scope

The goal was to understand ThinkDeception by rebuilding its pipeline, not to beat its numbers. The paper
trained a 7-billion-parameter audio-video-text model on ~10,000 reasoning examples using eight 80 GB GPUs.
None of its code, weights or data were released. I had a 6 GB laptop GPU and one public dataset.

Levels reached (as defined in the project plan):

| Level | Content | Status |
|---|---|---|
| Tier 0 | Data, features, classical baselines, zero-shot LLM | **Done** |
| Tier 1 | Small chain-of-thought (CoT) dataset + LoRA fine-tuning | **Done, scaled down** (1.5B text model instead of the 7B audio-video model) |
| Tier 2 | Reinforcement learning (GRPO) | **Not run** (needs ≥ 48 GB GPU) |
| Tier 3 | Full reward design of the paper (VAC-GRPO) | **Not run** |

**Headline result:** the pipeline runs end to end on a laptop, and fine-tuning teaches a small model to write
well-formed, number-grounded reasoning (0% → 91% valid format). It does **not** reliably teach it to detect
deception: accuracy is 0.529 (95% CI [0.44, 0.68]), not distinguishable from chance. A bag-of-words model on the
transcript alone does better (≈0.62).

## 2. What the paper does (in my own words)

Deception detection is usually a black-box classifier: video in, "lie / truth" out. ThinkDeception instead asks a
multimodal language model to **explain itself in four fixed steps** before answering:

1. **Textual Semantic Anchoring:** what is being said, and how (hesitations, contradictions).
2. **Visual Cue Decoding:** facial action units and emotion probabilities over time (from OpenFace 3.0).
3. **Acoustic Feature Mapping:** pitch, speech rate and prosody over time.
4. **Cross-Modal Conflict Reflection:** do the words, face and voice agree? Deception is expected to show up as conflict.

The final answer goes in an `<Answer>` tag. To create training examples, a large model (Qwen3-Omni-30B) wrote such
reasoning chains from automatically extracted cues for ~10,000 clips from four datasets ("Deception-10K").
Psychologists reviewed them. Qwen2.5-Omni-7B was then trained in two stages: supervised fine-tuning (SFT) on the
chains, and reinforcement learning (GRPO) with rewards for correct format, correct answer, factual consistency of
the visual/acoustic steps and sensible conflict reasoning. Clips were sampled easy-to-hard (curriculum).

Paper-reported accuracy, averaged over four test sets: zero-shot 49.17%, after SFT 58.00%, + standard GRPO 67.41%,
full method 73.76%. On RLTD, the dataset used here, the full method reached 71.20% (paper-reported). The paper used
RLTD as a *cross-domain* test set: the model was trained on other datasets.

## 3. What was reproduced, what was not, and why

| Paper component | Here | Why it differs |
|---|---|---|
| Qwen2.5-Omni-7B reading raw video + audio | Qwen2.5-1.5B-Instruct (text only) reading a **cue sheet**: the extracted features written as timestamped text | 6 GB GPU |
| Deception-10K (4 datasets, ~10k clips) | RLTD only: 121 courtroom clips (61 deceptive, 60 truthful) | Deception-10K is unreleased; other datasets need access requests |
| Train on DOLOS/MDPE, test on RLTD | 5-fold cross-validation **within** RLTD, grouped by trial | Only one dataset available |
| OpenFace 3.0 AUs + 8-emotion distribution | Same tool, but the released model gives 8 **unnamed** AU outputs (au_0–au_7); I did not guess names | Undocumented in the release |
| Pitch, rate, prosody | Praat (via parselmouth): F0, loudness, pauses, voiced fraction; speech rate per clip only | RLTD has no word timings |
| Qwen3-Omni-30B writes the CoT; psychologists review | Steps 2–3 written by fixed templates from the cue values; steps 1 and 4 by a local Qwen2.5-3B with automatic filters; one non-expert reviewer scored 30 chains | Hardware; no expert access |
| Full fine-tuning, 1 epoch | QLoRA (4-bit base, LoRA rank 16), up to 3 epochs, best epoch by validation loss | 6 GB GPU |
| GRPO and the paper's reward design | Not attempted | Needs a rented ≥ 48 GB GPU and a decision about cost |

The full list (10 items) is in [DEVIATIONS.md](DEVIATIONS.md).

**Important disclosure: the CoT teacher saw the label.** The model writing Step 4 (the conflict reflection and
conclusion) was told the correct answer, because a training example must end in the right answer. Step 1 was written
without the label. So the training chains partly **rationalise a known answer**. They are not independent evidence.
The paper does not say whether its generator saw the label.

## 4. Setup

**Data.** Real-Life Trial dataset (Pérez-Rosas et al., ICMI 2015): 121 video clips of testimony from public
trials, 61 labelled deceptive and 60 truthful, with transcripts. It has no speaker IDs, so I grouped clips by the
trial name given in the dataset's README (32 trials). 25 of the 32 trials contain only one label. A random split
would therefore let a model learn "which trial is this" instead of deception. The largest trial (Jodi Arias) has 33 clips.

**Splits.** StratifiedGroupKFold, 5 folds, seed 42. No trial appears in both training and test. Validation trials
were carved out of each training part. Test fold sizes: 33, 23, 22, 23, 20 clips. Results are pooled over the 121
out-of-fold predictions. 95% CIs use a bootstrap that resamples whole trials. Because folds are grouped, the
majority-class baseline lands at 0.413, below 50%. **50% is the meaningful chance line.**

**Features.** Video at 5 fps, 2-second windows: 8-emotion probabilities, 8 AU intensities and gaze (OpenFace 3.0).
Audio at 16 kHz: F0 (75–500 Hz), loudness, voiced fraction and pauses (Praat). The cue sheet marks values as unusual
using thresholds computed without labels (dataset 90th percentile for AUs; ±SD relative to the speaker's own clip
average for voice).

**Models and software.** Qwen2.5-1.5B-Instruct (Apache-2.0) and Qwen2.5-3B-Instruct (Qwen research licence, 4-bit).
Python 3.11, PyTorch 2.14.1 (CUDA 12.6), transformers 5.22.0, TRL 1.17.0, PEFT 0.21.2, bitsandbytes 0.50.2.
Exact versions: `requirements-lock.txt`. Decoding is greedy, up to 1,024 new tokens.

**Scoring.** An answer counts only if it is in a well-formed `<Answer>Truthful|Deceptive</Answer>` tag. Anything
else is **unparseable and counted as wrong** (strict accuracy). I also report accuracy on parsed outputs only. Scoring
rules were fixed before seeing test outputs and were not changed afterwards.

**Compute used.** Each zero-shot run over 121 clips: ~25–28 min. SFT: ~11–14 min per fold, peak 5.9 GB VRAM.
CoT generation took several hours. Everything ran on the laptop; no cloud or paid services.

## 5. Results

### 5.1 Classical baselines (no LLM)

| Features | Best model | ACC, seed-42 split [95% CI] | Mean ACC over 10 split seeds |
|---|---|---|---|
| Majority class | – | 0.413 | 0.413 |
| Acoustic (pitch, loudness, pauses) | SVM | 0.537 [0.46, 0.67] | 0.494 |
| Visual (OpenFace 3.0) | Gradient boosting | 0.661 [0.57, 0.81] | **0.586** |
| Acoustic + visual | Gradient boosting | 0.579 [0.47, 0.74] | 0.544 |
| Transcript (TF-IDF words) | Logistic regression | 0.620 [0.52, 0.76] | **0.622** |
| Human-annotated gestures (shipped with RLTD) | Logistic regression | 0.769 [0.67, 0.85] | 0.752 |

The visual result on the default split (0.661) was a lucky split. Over 10 different split seeds it averages 0.586,
so the 10-seed mean is the fair number. The human gesture labels are manual annotations, not automatic features.
They serve as an upper reference only.

### 5.2 LLMs over the cue sheet

| System | Valid format | Unparseable | ACC, unparseable = wrong [95% CI] | macro-F1 | ACC on parsed only | Predicts "Deceptive" |
|---|---|---|---|---|---|---|
| Zero-shot Qwen2.5-1.5B | 0% | 76% | 0.116 [0.08, 0.18] | 0.181 | 0.48 (n = 29) | 24% |
| Zero-shot Qwen2.5-3B (4-bit) | 32% | 4% | 0.537 [0.45, 0.67] | 0.511 | 0.56 (n = 116) | 21% |
| **SFT Qwen2.5-1.5B (QLoRA), 5 folds pooled** | **91%** | 9% | **0.529 [0.44, 0.68]** | 0.537 | 0.58 (n = 110) | 30% |

Per fold, SFT accuracy ranged from 0.36 to 0.65, and the share of "Deceptive" predictions from **18% to 52%**.

### 5.3 Comparison with the paper

| Stage | Paper-reported (Qwen2.5-Omni-7B, 4 test sets, avg) | Ours (RLTD, 5-fold CV, strict ACC) |
|---|---|---|
| Zero-shot | 49.17% | 11.6% (1.5B) / 53.7% (3B) |
| SFT ("ThinkDeception-Base") | 58.00% | 52.9% (1.5B QLoRA) |
| + standard GRPO | 67.41% | not run |
| Full method | 73.76% (RLTD: 71.20%) | not run |

**These columns are not directly comparable.** The paper used a 7B model that sees raw video and audio. It trained
on ~80× more data, used experts to review the reasoning and evaluated across datasets. My setup is a 1.5B text model
reading summarised features, with 64–78 training chains per fold. The pattern is consistent with the paper's
own ablation, where SFT alone gave only a modest gain (58%) and most of the improvement came from reinforcement
learning. With roughly 70 examples instead of thousands, SFT here learned the format but not the task.

### 5.4 Reasoning quality

| Check | Result |
|---|---|
| CoT training chains passing all automatic checks | 119 / 121 clips (73% on the first attempt) |
| Rejected teacher attempts (reasons) | 43 mentioned unmeasured modalities (e.g. "eye contact"), 7 argued for the opposite verdict, 4 cited numbers not in the cues |
| SFT outputs: decimals in steps 2–3 that appear in the cue sheet | 95.5% on average |
| **Human 1–5 factual-consistency score, 30 random training chains** | **mean 2.3** (1: 4, 2: 15, 3: 9, 4: 2, 5: 0) |

The human scores come from **one non-expert reviewer (the author)**, not psychologists. No LLM-as-judge scores are
reported. The automatic checks and the human scores disagree sharply: the chains pass the checks, but a human rated
most of them "mostly inconsistent with the cues". Chains for truthful clips scored slightly higher (2.5, n = 17) than
for deceptive ones (2.1, n = 13). That fits the label-given-to-teacher concern: the teacher has to argue for
"deceptive" from cues that do not support it. The sample is too small to be sure.

## 6. Error analysis and limitations

**What went wrong in the outputs.** I read 5 correct and 5 wrong SFT predictions (random sample, from the first SFT
run; see the last limitation below) and checked them
against their cue sheets. Correct and wrong outputs look the same. The reasoning does not visibly differ when the
answer is right, which suggests the right answers are mostly luck. Recurring failure types:

- **Invented textual evidence.** For trial_truth_044 (truthful, predicted deceptive), Step 1 claims the witness said
  they saw an event "once" in one statement and "multiple times" in another. The transcript contains no such
  contradiction. Step 4 then builds the "deceptive" verdict on that invented conflict.
- **Invented links between modalities.** For trial_truth_049, the model says facial activity peaks "when they say
  'angry'". The word does not occur in the transcript. It also claims "all seven action units" were active, but the
  cue sheet lists two, and there are eight channels.
- **Misread units.** "63 dB above normal" (63 dB is an absolute level, not a deviation). "A rise of 1.0 Hz" where the
  cue sheet says +1.0 SD of loudness. These use integers or wrong units, so the decimal-grounding check misses them.
- **Unmeasured modalities.** "Eye contact" appears in 9 of 121 outputs (18 in the first run), although only gaze direction was measured
  (not whether the speaker looks at anyone). The filter removed this from the training data, but the fine-tuned model
  still produces it.
- **Shortcuts.** Step 1 mentions hesitation, inconsistency or contradiction for 78% of truthful clips (47/60) and
  75% of deceptive ones (46/61), so this "evidence" does not separate the classes. The verdict seems to follow a
  fold-specific prior instead: 18% "Deceptive" in fold 4, 52% in fold 2.
- **Unparseable (11/121).** The model leaves the format and states a verdict in prose without the `<Answer>` tag (6),
  lists 2-second windows or z-scores until it hits the 1,024-token limit (4), or refuses to decide (1). All are
  counted as wrong.

**Limitations of the study.**
- **Tiny data.** 121 clips; 64–78 training chains per fold. CIs are ±8–10 points wide. Differences of a few points
  between systems are not meaningful.
- **One dataset, one domain.** No cross-domain test (paper protocol, manual §13.2) was possible, because I had only
  RLTD. Courtroom testimony is also unusual: speakers are often defendants under stress, whether lying or not.
- **Label quality.** RLTD labels come from trial outcomes and verification, not from the speaker. Some may be wrong.
- **Text-only model.** The LLM never sees the video or hears the audio, only my summary of them. Anything the summary
  drops (gestures, timing between words and face) is invisible to it. The fact that human gesture labels reach ~0.75
  while automatic visual features reach ~0.59 suggests the automatic features miss much of the signal.
- **Unnamed AUs.** The released OpenFace 3.0 model does not document which AUs its outputs are, so the reasoning
  cannot use psychologically meaningful names (e.g. "AU12 lip-corner pull").
- **Weak CoT supervision.** The teacher was small (3B) and saw the label. The human score of 2.3/5 means the training
  chains themselves are mostly not faithful to the cues, so SFT imitated unfaithful reasoning.
- **Difficulty tiers** for curriculum learning were computed but not used (they matter only for RL). The "conflict"
  keyword rule fires on 81% of chains, so the hardest tier is over-assigned.
- **Bug found and fixed during the work.** A 700-token output limit cut off many answers. I raised it to 1,024 based
  on training-chain lengths (not test results) and re-ran all LLM evaluations. All numbers above use 1,024.
- **Second bug found and fixed in review.** SFT used a 3,072-token training length, which cut 6 of the 119 training
  examples (prompt + chain up to 4,174 tokens) before their `<Answer>` tag; two lost the whole chain. The limit is now
  4,352 and training stops if any example is longer. All five folds were re-run: pooled accuracy went from 0.471 to
  0.529 (57 → 64 of 121), valid format from 87% to 91%. The change is within the confidence interval, and the
  conclusion is unchanged. First-run outputs: `outputs/sft_maxlen3072/`.

## 7. Ethical considerations

- **Not fit for use on people.** Accuracies of 50–77% (ours and paper-reported) mean frequent false accusations and
  missed lies. Such a system must not be used for legal, employment, immigration, security or any other decisions.
  A system that produces fluent "reasoning" is arguably more dangerous: the explanation sounds convincing even when,
  as shown in §6, it is invented.
- **The subjects did not consent to this use.** RLTD contains real people in real trials, some of them defendants.
  The clips are public, but these people did not agree to be studied for lie detection. I used the data only under its
  research terms and did **not** redistribute it: `data/` is excluded from git, and the repository contains no video,
  audio or transcripts.
- **Bias.** 121 clips from US courtrooms cannot represent other cultures, languages or settings. Cues such as gaze
  aversion or vocal pitch vary across cultures, and with neurodivergence, anxiety and disability. A model trained on
  them would be unfair to those groups.
- **Licences.** Qwen2.5-3B is under a research-only licence and was used only to generate training data locally. The
  1.5B model and all code are Apache-2.0 / open. No paid APIs were used. No API keys are in the repository.
- **Honesty of claims.** The reasoning data was **not** reviewed by experts. The teacher saw the label for Step 4.
  Paper numbers are labelled "paper-reported" and were not reproduced.

## 8. Future work and questions for the professor

**Next technical steps, in order of expected value:**
1. **Better CoT supervision before more training.** Hide the label from the teacher too, or keep only chains whose
   label-free verdict matches. Then measure whether faithfulness (human score) rises.
2. **Add the transcript signal properly.** The transcript is the strongest automatic cue here (≈0.62). The LLM barely
   uses it.
3. **Tier 2 (GRPO) on a rented GPU** with format + accuracy rewards (the paper's "standard GRPO" ablation, +9 points
   paper-reported). Needs a rented 48–80 GB GPU; cost not yet estimated, and a budget decision.
4. **More data.** Request access to DOLOS and MDPE. That would allow the paper's cross-domain protocol (train on
   them, test on RLTD).

**Questions to discuss:**
1. Is a reasoning-based detector worth pursuing if the reasoning can be fluent but unfaithful? How should
   faithfulness be measured beyond expert ratings?
2. Data for other languages and settings (for example Central Asian languages, or interview rather than courtroom
   data): what exists, and what consent and ethics approval would collecting it require?
3. Would a more useful research framing be **detecting cue–speech inconsistency** (a measurable, label-free target)
   rather than "lying" itself?

## References

- ThinkDeception, arXiv 2606.18988 (reference paper; all "paper-reported" numbers are from it).
- V. Pérez-Rosas, M. Abouelenien, R. Mihalcea, M. Burzo. *Deception Detection using Real-life Trial Data.* ICMI 2015.
- OpenFace 3.0: A Lightweight Multitask System for Comprehensive Facial Behavior Analysis. arXiv 2506.02891.
- Qwen2.5 model family, Qwen team (huggingface.co/Qwen).
- Praat (Boersma & Weenink); parselmouth Python interface (Jadoul et al., 2018).
