"""FastAPI dashboard for a finished run directory (summary.json, heatmap PNGs)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

STATIC = Path(__file__).parent / "static"


def create_app(results_dir: str | Path) -> FastAPI:
    root = Path(results_dir).resolve()
    app = FastAPI(title="PitchVision", version="0.1.0")

    def _summary() -> dict:
        p = root / "summary.json"
        if not p.exists():
            raise HTTPException(404, "summary.json not found in results dir")
        return json.loads(p.read_text(encoding="utf-8"))

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "has_summary": (root / "summary.json").exists()}

    @app.get("/api/summary")
    def summary() -> dict:
        s = _summary()
        s.pop("players", None)
        return s

    @app.get("/api/players")
    def players(team: int | None = None, min_seconds: float = 0.0) -> list[dict]:
        ps = _summary().get("players", [])
        return [p for p in ps if (team is None or p["team"] == team) and p["seconds"] >= min_seconds]

    @app.get("/api/heatmap/{team}")
    def heatmap(team: int) -> FileResponse:
        if team not in (0, 1):
            raise HTTPException(404, "team must be 0 or 1")
        p = root / f"heatmap_team{team}.png"
        if not p.exists():
            raise HTTPException(404, "heatmap not available (run without homography?)")
        return FileResponse(p, media_type="image/png")

    return app
