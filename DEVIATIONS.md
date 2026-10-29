# DEVIATIONS FROM THE PAPER

Every difference from ThinkDeception (arXiv 2606.18988) and the reason for it.

| # | Area | Paper | Ours | Reason |
|---|------|-------|------|--------|
| 1 | Model | Qwen2.5-Omni-7B on raw video+audio+text | Small text LLM (Qwen2.5-0.5B/1.5B-Instruct) reading extracted, timestamped cues as text | 6 GB laptop GPU; manual §11.2(a) |
| 2 | Data | Deception-10K (~10k clips, 4 datasets) | RLTD only (~121 clips), own small CoT set | Deception-10K unreleased; other datasets need access requests |
| 3 | Protocol | Train DOLOS/MDPE, test cross-domain | Trial-independent k-fold CV on RLTD | Only one dataset available |
| 4 | Splits | Not described for RLTD | StratifiedGroupKFold by trial name (32 groups); val carved from train by group | No speaker IDs in RLTD; trial grouping is stricter than speaker grouping and also covers shared source videos. Cost: uneven folds (jodi_arias = 33 clips) |
