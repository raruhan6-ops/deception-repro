"""Paths, config loading and external-tool lookup shared by all scripts."""
import json
import os
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(name: str = "base") -> dict:
    with open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(rel: str) -> Path:
    """Resolve a repo-relative path from the config."""
    return ROOT / rel


def find_tool(name: str) -> str:
    """Locate ffmpeg/ffprobe; winget installs them outside PATH until the shell restarts."""
    found = shutil.which(name)
    if found:
        return found
    winget = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
    if winget.exists():
        return str(winget)
    raise FileNotFoundError(f"{name} not found on PATH or in WinGet Links")


def save_json(obj, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)
