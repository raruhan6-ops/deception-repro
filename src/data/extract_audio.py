"""Extract 16 kHz mono wav from every clip in the manifest (manual §7.4)."""
import subprocess

import pandas as pd
from tqdm import tqdm

from src.utils.io import ROOT, find_tool, load_config, path


def extract_all(cfg: dict, overwrite: bool = False) -> list[tuple[str, str]]:
    df = pd.read_csv(path(cfg["paths"]["manifest"]))
    ffmpeg = find_tool("ffmpeg")
    sr, ch = str(cfg["audio"]["sample_rate"]), str(cfg["audio"]["channels"])
    failures = []
    for row in tqdm(df.itertuples(), total=len(df), desc="audio"):
        out = ROOT / row.audio_path
        if out.exists() and not overwrite:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(ROOT / row.video_path),
             "-vn", "-ac", ch, "-ar", sr, "-c:a", "pcm_s16le", str(out)],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            failures.append((row.clip_id, res.stderr.strip()[:200]))
    return failures


if __name__ == "__main__":
    failures = extract_all(load_config())
    print(f"[extract_audio] failures: {len(failures)}")
    for cid, err in failures:
        print(f"  {cid}: {err}")
