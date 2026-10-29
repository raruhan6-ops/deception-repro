"""Deterministic, grounded text for CoT steps 2 (visual) and 3 (acoustic), plus cue indicators.

Every number written here is formatted exactly as in the cue sheet, so the automatic
grounding check (validate_cot.validate) can verify it. Steps 1 and 4 are written by the
teacher LLM in build_cot.py. This split is our deviation from the paper (DEVIATIONS.md #7):
the paper's generator (Qwen3-Omni-30B) wrote whole chains; small local models invent values.

Indicators for the curriculum (manual §9.5) are HEURISTIC, not validated deception cues:
  Iv = salient visual cue: some segment has >= 3 high-AU channels, or gaze shifts in >= 25% of segments
  Ia = salient acoustic cue: some segment has |F0 z| >= 2.5 or |intensity z| >= 2.5, or
       clip pause rate in the dataset's top quartile
Thresholds were set from label-free distributions so each flag fires on roughly 40-50% of clips.
"""
import numpy as np

N_AU = 8


def _top(probs: dict, k: int = 3) -> list[tuple[str, float]]:
    return sorted(probs.items(), key=lambda kv: -kv[1])[:k]


def _emo_str(probs: dict, k: int = 3) -> str:
    return ", ".join(f"{e} {p:.2f}" for e, p in _top(probs, k))


def _span(w: dict) -> str:
    return f"[{w['t0']:.0f}-{w['t1']:.0f}s]"


def _zscores(values: list):
    v = [x for x in values if x is not None]
    if len(v) < 2 or np.std(v) == 0:
        return [None] * len(values)
    m, s = np.mean(v), np.std(v)
    return [None if x is None else (x - m) / s for x in values]


def visual_step(vis: dict, thr: dict) -> tuple[str, dict]:
    clip, wins = vis["clip"], [w for w in vis["windows"] if "emotion_probs" in w]
    if not wins:
        return "Visual Cue Decoding: no face was detected, so no facial evidence is available.", {"Iv": 0}
    parts = [f"Visual Cue Decoding: over the whole clip the emotion distribution is led by {_emo_str(clip['emotion_probs'])}."]

    mean = np.array(list(clip["emotion_probs"].values()))
    shift = [np.abs(np.array(list(w["emotion_probs"].values())) - mean).sum() for w in wins]
    w = wins[int(np.argmax(shift))]
    parts.append(f"The largest shift from that average is {_span(w)}: {_emo_str(w['emotion_probs'])}.")

    high = []
    for w in wins:
        chans = [f"au_{i} {w['au_mean'][f'au_{i}']:.2f}" for i in range(N_AU)
                 if w["au_mean"][f"au_{i}"] > thr["au_p90"][i]]
        if chans:
            high.append((len(chans), w, chans))
    if high:
        high.sort(key=lambda h: -h[0])
        shown = "; ".join(f"{_span(w)} {', '.join(c)}" for _, w, c in high[:2])
        parts.append(f"Unusually high AU activity appears in {len(high)} of {len(wins)} segments, strongest at {shown}.")
    else:
        parts.append("No segment shows unusually high AU activity.")

    gaze = [w for w in wins if sum(w["gaze_std"]) > thr["gaze_std_p90"]]
    if gaze:
        parts.append(f"Gaze shifts in {len(gaze)} of {len(wins)} segments (" + ", ".join(_span(w) for w in gaze[:3]) + ").")
    else:
        parts.append("Gaze is steady throughout.")

    iv = int(any(h[0] >= 3 for h in high) or len(gaze) / len(wins) >= 0.25)
    return " ".join(parts), {"Iv": iv}


def acoustic_step(aco: dict, pause_rate_p75: float) -> tuple[str, dict]:
    clip, wins = aco["clip"], aco["windows"]
    pause_rate = clip["n_pauses"] / aco["duration_s"]
    parts = [f"Acoustic Feature Mapping: speech rate is {clip['speech_rate_wps']} words/s with "
             f"{clip['n_pauses']} pauses ({clip['pause_s']}s total); mean F0 is {clip['f0_mean']} Hz."]
    zf = _zscores([w["f0_mean"] for w in wins])
    zi = _zscores([w["intensity_db"] for w in wins])
    notes, strong = [], False
    for w, a, b in zip(wins, zf, zi):
        if w["f0_mean"] is None:  # the cue sheet shows such windows only as "mostly silent"
            continue
        bits = []
        if a is not None and abs(a) >= 1.0:
            bits.append(f"F0 {w['f0_mean']:.0f} Hz ({a:+.1f} SD vs clip)")
            strong |= abs(a) >= 2.5
        if b is not None and abs(b) >= 1.0:
            bits.append(f"{w['intensity_db']:.0f} dB ({b:+.1f} SD vs clip)")
            strong |= abs(b) >= 2.5
        if bits:
            notes.append(f"{_span(w)} " + " and ".join(bits))
    if notes:
        parts.append("Deviations from the speaker's own baseline: " + "; ".join(notes[:4]) + ".")
    else:
        parts.append("Pitch and loudness stay close to the speaker's own baseline in every segment.")
    many_pauses = pause_rate >= pause_rate_p75
    if many_pauses:
        parts.append("The pause rate is high relative to other clips.")
    return " ".join(parts), {"Ia": int(strong or many_pauses)}


def difficulty(label: int, iv: int, ia: int, ic: int) -> int | None:
    """Manual §9.5 (paper's four tiers). None = deceptive clip that fits no tier."""
    if label == 0:
        return 0
    if iv and ia:
        return 1
    if iv ^ ia:
        return 2
    if ic:
        return 3
    return None
