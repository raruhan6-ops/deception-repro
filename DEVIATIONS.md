# DEVIATIONS FROM THE PAPER

Every difference from ThinkDeception (arXiv 2606.18988) and the reason for it.

| # | Area | Paper | Ours | Reason |
|---|------|-------|------|--------|
| 1 | Model | Qwen2.5-Omni-7B on raw video+audio+text | Small text LLM (Qwen2.5-0.5B/1.5B-Instruct) reading extracted, timestamped cues as text | 6 GB laptop GPU; manual §11.2(a) |
| 2 | Data | Deception-10K (~10k clips, 4 datasets) | RLTD only (~121 clips), own small CoT set | Deception-10K unreleased; other datasets need access requests |
| 3 | Protocol | Train DOLOS/MDPE, test cross-domain | Trial-independent k-fold CV on RLTD | Only one dataset available |
| 4 | Splits | Not described for RLTD | StratifiedGroupKFold by trial name (32 groups); val carved from train by group | No speaker IDs in RLTD; trial grouping is stricter than speaker grouping and also covers shared source videos. Cost: uneven folds (jodi_arias = 33 clips) |
| 5 | Visual features | OpenFace 3.0, named AUs | OpenFace 3.0 (openface-test 0.1.26, installed --no-deps) with 8 UNNAMED AU outputs au_0..au_7; 5 fps; 2 s windows | The release does not document which AUs its 8 outputs are; we do not guess names |
| 6 | Acoustic features | pitch, speech rate, prosody (tools unspecified) | Praat via parselmouth; speech rate clip-level only (words / non-pause time) | RLTD has no word timings |
| 7 | CoT generation | Qwen3-Omni-30B writes whole chains from cues; psychologists review | Steps 2-3: deterministic templates from cue values (every number grounded). Steps 1 and 4: local Qwen2.5-3B-Instruct (4-bit), two plain-text calls, T=0.7, up to 4 tries with automatic filters (format, grounded numbers, label-leak phrases, arguing the opposite verdict, meta "Step N" references, modalities we never measured). Human spot-check sheet exported; NOT expert-reviewed | Small local models invent values and ignore multi-section formats (observed with 1.5B) |
| 8 | Label knowledge | Not stated; chains lead to the correct answer | Step 1 teacher does NOT see the label; Step 4 teacher DOES (must reach it) | Needed for SFT targets; risk of post-hoc rationalisation. Must be stated in the report |
| 9 | Tag scheme | `<Think>`/`<Step>`/`<Answer>`, exact spelling unspecified | `<Think><Step1>..<Step4></Think><Answer>Truthful|Deceptive</Answer>` (src/data/validate_cot.py) | Paper does not fully specify |
| 10 | Fine-tuning | Full Qwen2.5-Omni-7B SFT, 1 epoch, subset | QLoRA (4-bit NF4 base, LoRA r=16) on Qwen2.5-1.5B-Instruct, up to 3 epochs, best epoch by val loss, per fold | 6 GB VRAM |
