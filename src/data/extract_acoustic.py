"""Per-window acoustic cues with Praat (parselmouth) (manual §7.7).

Per window: F0 mean/std/min/max (Hz, voiced frames only), intensity mean (dB),
voiced fraction, pause count and total pause time. Per clip: the same over the
whole clip plus speech rate = transcript words / speech time.
RLTD has no word timings, so speech rate is clip-level only (documented deviation).
"""
import re

import numpy as np
import pandas as pd
import parselmouth
from tqdm import tqdm

from src.utils.io import ROOT, load_config, path, save_json

PITCH_FLOOR, PITCH_CEIL = 75.0, 500.0
MIN_PAUSE_S = 0.25          # silence shorter than this is not a pause
SILENCE_DB_BELOW_MAX = 25.0  # frame is silent if quieter than (clip max - 25 dB)


def _stats(f0: np.ndarray) -> dict:
    v = f0[f0 > 0]
    if len(v) < 3:
        return {"f0_mean": None, "f0_std": None, "f0_min": None, "f0_max": None}
    return {"f0_mean": round(float(v.mean()), 1), "f0_std": round(float(v.std()), 1),
            "f0_min": round(float(v.min()), 1), "f0_max": round(float(v.max()), 1)}


def _pauses(silent: np.ndarray, dt: float) -> tuple[int, float]:
    count, total, run = 0, 0.0, 0
    for s in np.append(silent, False):
        if s:
            run += 1
        else:
            if run * dt >= MIN_PAUSE_S:
                count += 1
                total += run * dt
            run = 0
    return count, round(total, 2)


def summarize(t0, t1, pt, f0, it, db, silent_thr):
    pm = (pt >= t0) & (pt < t1)
    im = (it >= t0) & (it < t1)
    seg_f0, seg_db = f0[pm], db[im]
    dt = float(it[1] - it[0]) if len(it) > 1 else 0.01
    n_pause, pause_s = _pauses(seg_db < silent_thr, dt)
    return {
        "t0": round(t0, 2), "t1": round(t1, 2), **_stats(seg_f0),
        "intensity_db": round(float(seg_db.mean()), 1) if len(seg_db) else None,
        "voiced_frac": round(float((seg_f0 > 0).mean()), 2) if len(seg_f0) else 0.0,
        "n_pauses": n_pause, "pause_s": pause_s,
    }


def acoustic_cues(wav: str, transcript: str | None, window_s: float) -> dict:
    snd = parselmouth.Sound(wav)
    pitch = snd.to_pitch(pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEIL)
    pt, f0 = pitch.xs(), pitch.selected_array["frequency"]
    inten = snd.to_intensity(minimum_pitch=PITCH_FLOOR)
    it, db = inten.xs(), inten.values[0]
    thr = float(db.max()) - SILENCE_DB_BELOW_MAX
    dur = snd.get_total_duration()

    edges = list(np.arange(0, dur, window_s)) + [dur]
    windows = [summarize(a, b, pt, f0, it, db, thr) for a, b in zip(edges[:-1], edges[1:]) if b - a > 0.3]
    clip = summarize(0.0, dur, pt, f0, it, db, thr)
    n_words = len(re.findall(r"[A-Za-z']+", transcript or ""))
    speech_s = max(dur - clip["pause_s"], 1e-6)
    clip["speech_rate_wps"] = round(n_words / speech_s, 2) if transcript else None
    clip["n_words"] = n_words
    return {"duration_s": round(dur, 2), "window_s": window_s, "clip": clip, "windows": windows}


if __name__ == "__main__":
    cfg = load_config()
    window_s = cfg["features"]["window_s"]
    df = pd.read_csv(path(cfg["paths"]["manifest"]))
    out_dir = path(cfg["paths"]["acoustic_dir"])
    failures = []
    for row in tqdm(df.itertuples(), total=len(df), desc="acoustic"):
        try:
            cues = acoustic_cues(str(ROOT / row.audio_path), row.transcript if isinstance(row.transcript, str) else None, window_s)
            save_json(cues, out_dir / f"{row.clip_id}.json")
        except Exception as e:  # logged, never silently dropped (manual §7.8)
            failures.append((row.clip_id, repr(e)))
    print(f"[acoustic] done, failures: {len(failures)}")
    for cid, err in failures:
        print(f"  {cid}: {err}")
