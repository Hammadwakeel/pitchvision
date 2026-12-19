"""Command-line interface: `pitchvision run --config cfg.yaml`, `pitchvision serve --results out/run`."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")


def _parse_set(items: list[str]) -> dict:
    """--set detector.weights=x.engine output.dir=out/a  ->  nested dict (YAML-typed values)."""
    import yaml

    out: dict = {}
    for it in items or []:
        key, _, val = it.partition("=")
        cur = out
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(val)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pitchvision", description="Real-time football analytics on Jetson")
    ap.add_argument("--version", action="version", version=f"pitchvision {__version__}")
    ap.add_argument("--log-level", default="INFO")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process a video file or RTSP stream")
    r.add_argument("--config", required=True)
    r.add_argument("--set", nargs="*", default=[], help="override config keys, e.g. output.dir=out/x")
    s = sub.add_parser("serve", help="serve the dashboard for a finished run")
    s.add_argument("--results", required=True, help="run output directory (contains summary.json)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    a = ap.parse_args(argv)
    setup_logging(a.log_level)

    if a.cmd == "run":
        from .config import load_config
        from .pipeline import Pipeline

        cfg = load_config(a.config, _parse_set(a.set))
        if not cfg.get("source"):
            ap.error("config has no 'source'")
        Pipeline(cfg).run()
        return 0
    if a.cmd == "serve":
        import uvicorn

        from .api.server import create_app

        uvicorn.run(create_app(a.results), host=a.host, port=a.port)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
