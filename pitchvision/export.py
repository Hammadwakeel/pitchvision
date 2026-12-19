"""CSV / JSON export of per-frame tracks and the match summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path

TRACK_FIELDS = ["frame", "time_s", "track_id", "cls", "team", "conf", "x1", "y1", "x2", "y2", "pitch_x_m",
                "pitch_y_m"]
BALL_FIELDS = ["frame", "time_s", "x_px", "y_px", "pitch_x_m", "pitch_y_m", "source"]


def write_csv(path: str | Path, fields: list[str], rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
