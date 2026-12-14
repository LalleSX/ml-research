"""Minimal experiment log: one JSON file per run under runs/."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


def _git_rev() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=RUNS_DIR.parent, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def log_run(name: str, config: dict, results, model: str | None = None) -> Path:
    """Save config + results (anything JSON-serialisable) to runs/<timestamp>_<name>.json."""
    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RUNS_DIR / f"{stamp}_{name}.json"
    record = {"name": name, "time": stamp, "git": _git_rev(), "model": model, "config": config, "results": results}
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str))
    return path
