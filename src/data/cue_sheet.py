"""Render a clip's extracted cues as compact, timestamped text for a text-only LLM.

This replaces raw video/audio input to Qwen2.5-Omni in the paper (DEVIATIONS.md #1).
Per 2 s window:
  face  - top-3 emotion probabilities (the distribution, not an argmax label),
          AU channels whose window mean is in the dataset's top 10% (label-free
          threshold computed over all windows), gaze movement (std) if high
  voice - F0 mean and intensity, with within-clip z-scores (deviation from this
          speaker's own baseline in the clip), voiced fraction, pauses
"""
import json
from itertools import zip_longest

import numpy as np
import pandas as pd

from src.utils.io import load_config, load_json, path, save_json

N_AU = 8


def dataset_thresholds(cfg: dict) -> dict:
    """Label-free 90th percentiles over all windows of all clips."""
    au, gaze = [], []
    for p in sorted(path(cfg["paths"]["visual_dir"]).glob("*.json")):
        for w in load_json(p)["windows"]:
            if "au_mean" in w:
                au.append([w["au_mean"][f"au_{i}"] for i in range(N_AU)])
                gaze.append(sum(w["gaze_std"]))
    return {"au_p90": np.percentile(np.array(au), 90, axis=0).round(3).tolist(),
            "gaze_std_p90": round(float(np.percentile(gaze, 90)), 3)}


def _z(x, mean, std):
    if x is None or mean is None or not std:
        return None
    return (x - mean) / std


def _fmt_z(z):
    return "" if z is None or abs(z) < 1.0 else f" ({z:+.1f} SD vs clip)"


def render(clip_id: str, transcript: str, vis: dict, aco: dict, thr: dict) -> str:
    vc, ac = vis["clip"], aco["clip"]
    top_emo = sorted(vc.get("emotion_probs", {}).items(), key=lambda kv: -kv[1])[:3]
    lines = [
        f"CLIP {clip_id} | duration {aco['duration_s']:.1f}s | face visible {vc['face_frac']:.0%} of frames",
        f'TRANSCRIPT: "{transcript}"',
        "CLIP SUMMARY: emotion distribution (top 3): " + ", ".join(f"{e} {p:.2f}" for e, p in top_emo)
        + f" | speech rate {ac['speech_rate_wps']} words/s | {ac['n_pauses']} pauses, {ac['pause_s']}s total"
        + f" | F0 mean {ac['f0_mean']} Hz (sd {ac['f0_std']})",
        "SEGMENTS:",
    ]
    f0s = [w["f0_mean"] for w in aco["windows"] if w["f0_mean"] is not None]
    dbs = [w["intensity_db"] for w in aco["windows"] if w["intensity_db"] is not None]
    f0_m, f0_s = (np.mean(f0s), np.std(f0s)) if len(f0s) > 1 else (None, None)
    db_m, db_s = (np.mean(dbs), np.std(dbs)) if len(dbs) > 1 else (None, None)

    # video and audio streams can differ slightly in length: render every window of either
    for vw, aw in zip_longest(vis["windows"], aco["windows"]):
        w = aw or vw
        parts = [f"[{w['t0']:.0f}-{w['t1']:.0f}s]"]
        if vw is not None and "emotion_probs" in vw:
            emo = sorted(vw["emotion_probs"].items(), key=lambda kv: -kv[1])[:3]
            face = "face: " + ", ".join(f"{e} {p:.2f}" for e, p in emo)
            high = [f"au_{i} {vw['au_mean'][f'au_{i}']:.2f}" for i in range(N_AU)
                    if vw["au_mean"][f"au_{i}"] > thr["au_p90"][i]]
            if high:
                face += "; high AU: " + ", ".join(high)
            if sum(vw["gaze_std"]) > thr["gaze_std_p90"]:
                face += "; gaze shifting"
            parts.append(face)
        else:
            parts.append("face: not detected")
        if aw is None:
            parts.append("voice: n/a")
        elif aw["f0_mean"] is not None:
            parts.append(f"voice: F0 {aw['f0_mean']:.0f} Hz{_fmt_z(_z(aw['f0_mean'], f0_m, f0_s))}, "
                         f"{aw['intensity_db']:.0f} dB{_fmt_z(_z(aw['intensity_db'], db_m, db_s))}, "
                         f"voiced {aw['voiced_frac']:.0%}, pauses {aw['n_pauses']}")
        else:
            parts.append(f"voice: mostly silent, pauses {aw['n_pauses']}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def build_all(cfg: dict) -> dict[str, str]:
    thr = dataset_thresholds(cfg)
    save_json(thr, path(cfg["paths"]["processed"]) / "cue_thresholds.json")
    df = pd.read_csv(path(cfg["paths"]["manifest"]))
    sheets = {}
    for row in df.itertuples():
        vis = load_json(path(cfg["paths"]["visual_dir"]) / f"{row.clip_id}.json")
        aco = load_json(path(cfg["paths"]["acoustic_dir"]) / f"{row.clip_id}.json")
        sheets[row.clip_id] = render(row.clip_id, row.transcript, vis, aco, thr)
    save_json(sheets, path(cfg["paths"]["processed"]) / "cue_sheets.json")
    return sheets


if __name__ == "__main__":
    sheets = build_all(load_config())
    lens = [len(s) for s in sheets.values()]
    print(f"[cue_sheet] {len(sheets)} sheets, chars: mean {np.mean(lens):.0f}, max {max(lens)}")
    print(sheets["trial_lie_001"])
