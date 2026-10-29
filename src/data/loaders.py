"""Convert RLTD (Real-life Trial, Perez-Rosas et al. 2015) into the unified manifest.

Manifest columns: clip_id, dataset, video_path, audio_path, label (0 truthful / 1 deceptive),
speaker_id, group_id, role, transcript, duration_s, split.

RLTD has no speaker IDs. The README gives "Role / trial name" per clip; we use the
normalised trial name as group_id. Grouping by trial is stricter than grouping by
speaker (all speakers of one trial stay together), which prevents identity leakage:
several people (e.g. Jodi Arias, Amanda Hayes) have both deceptive and truthful clips.
"""
import re
import subprocess
from pathlib import Path

import pandas as pd

from src.utils.io import ROOT, find_tool, load_config, path

ROW_RE = re.compile(r"^\|\s*(trial_(?:lie|truth)_\d{3})\.mp4\s*\|\s*([^|]*?)\s*\|")


def parse_readme_roles(readme: Path, clip_ids: list[str]) -> dict[str, str]:
    """Map clip_id -> 'Role / trial name' from the README tables.

    Rows are matched to clips by position within each class, because the README
    contains a typo (trial_truth_008 listed twice, 009 missing). Any name that
    disagrees with the positional clip is reported.
    """
    rows = {"lie": [], "truth": []}
    for line in readme.read_text(encoding="utf-8", errors="replace").splitlines():
        m = ROW_RE.match(line)
        if m:
            name, role = m.groups()
            rows["truth" if "truth" in name else "lie"].append((name, role))

    roles, mismatches = {}, []
    for cls in ("lie", "truth"):
        expected = sorted(c for c in clip_ids if f"_{cls}_" in c)
        if len(rows[cls]) != len(expected):
            raise ValueError(f"README lists {len(rows[cls])} {cls} rows but {len(expected)} clips exist")
        for (name, role), clip in zip(rows[cls], expected):
            if name != clip:
                mismatches.append((name, clip))
            roles[clip] = role
    for name, clip in mismatches:
        print(f"[loaders] README row '{name}' assigned to '{clip}' by position (README typo)")
    return roles


def group_from_role(role: str) -> tuple[str, str]:
    """'Defendant /  Mitchelle Blair' -> ('defendant', 'mitchelle_blair')."""
    if "/" in role:
        r, trial = role.split("/", 1)
    else:  # e.g. 'Kelly Burke'
        r, trial = "", role
    norm = lambda s: re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")
    return norm(r) or "unknown", norm(trial)


def probe_duration(video: Path, ffprobe: str) -> float:
    out = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def load_rltd(cfg: dict) -> pd.DataFrame:
    root = path(cfg["paths"]["rltd_root"])
    videos = sorted((root / "Clips").glob("*/*.mp4"))
    clip_ids = [v.stem for v in videos]
    roles = parse_readme_roles(root / "README.txt", clip_ids)
    ffprobe = find_tool("ffprobe")
    audio_dir = path(cfg["paths"]["audio_dir"])

    records = []
    for v in videos:
        cid = v.stem
        label = 1 if "_lie_" in cid else 0
        sub = "Deceptive" if label else "Truthful"
        tpath = root / "Transcription" / sub / f"{cid}.txt"
        transcript = tpath.read_text(encoding="utf-8", errors="replace").strip() if tpath.exists() else None
        role, group = group_from_role(roles[cid])
        records.append({
            "clip_id": cid,
            "dataset": "rltd",
            "video_path": v.relative_to(ROOT).as_posix(),
            "audio_path": (audio_dir / f"{cid}.wav").relative_to(ROOT).as_posix(),
            "label": label,
            "speaker_id": "NA",
            "group_id": group,
            "role": role,
            "transcript": transcript,
            "duration_s": round(probe_duration(v, ffprobe), 3),
            "split": "NA",
        })
    return pd.DataFrame(records)


if __name__ == "__main__":
    cfg = load_config()
    df = load_rltd(cfg)
    out = path(cfg["paths"]["manifest"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[loaders] wrote {len(df)} clips -> {out.relative_to(ROOT)}")
    print(df["label"].value_counts().rename({0: "truthful", 1: "deceptive"}).to_string())
    print(f"groups (trials): {df['group_id'].nunique()} | missing transcripts: {df['transcript'].isna().sum()}")
    print(f"duration s: mean {df['duration_s'].mean():.1f}, min {df['duration_s'].min():.1f}, max {df['duration_s'].max():.1f}")
