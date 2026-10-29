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
