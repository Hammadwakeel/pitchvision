"""YAML config loading with defaults (plain dicts, deep-merged)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "source": None,  # video file path or rtsp:// URL
    "start_s": 0.0,
    "max_frames": None,
    "detector": {
        "weights": "models/pitchvision_y11s.pt",
        "imgsz": 1280,
        "conf": 0.25,  # players / goalkeepers / referees
        "ball_conf": 0.15,
        "iou": 0.5,
        "device": 0,
        "half": True,
        "ball_tiles": None,  # e.g. "2x2": extra SAHI-style ball pass (higher ball recall, ~4 extra inferences)
        "ball_tile_overlap": 0.15,
    },
    "tracker": {
        "track_high_thresh": 0.45,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.4,
        "track_buffer": 60,
        "match_thresh": 0.8,
        "fuse_score": True,
    },
    "ball": {"max_gap": 10, "max_jump_px": 120.0},
    "teams": {
        "warmup_frames": 30,
        "min_samples": 40,
        "outlier_ratio": 1.0,
        "vote_window": 60,
        "colors_bgr": "auto",  # "auto": drawn in the fitted kit colours, or [[b,g,r],[b,g,r]]
    },
    "pitch": {
        "length_m": 105.0,
        "width_m": 68.0,
        "keypoints": None,  # YAML with image<->pitch correspondences
        "camera_motion": True,
        "flow_width": 640,
        "flow_roi": "pitch",  # "pitch": optical-flow features only inside the projected pitch; "frame": everywhere
        "flow_roi_margin_m": 1.0,
        "flow_roi_rect_m": None,  # optional [x0, y0, x1, y1] metres, e.g. to exclude a fence standing on the pitch
        "on_pitch_only": True,  # ignore person detections whose foot point maps outside the pitch (+margin)
        "on_pitch_margin_m": 1.5,
    },
    "possession": {"max_dist_m": 2.5, "max_dist_px": 60.0, "hysteresis_frames": 6},
    "metrics": {"smooth_window": 7, "max_speed_mps": 11.0},
    "heatmap": {"cell_m": 1.0, "sigma_cells": 1.5},
    "output": {
        "dir": "out/run",
        "video": True,
        "video_fps": None,
        "minimap": True,
        "pitch_overlay": True,  # draw projected pitch lines (visual check of homography / camera motion)
        "csv": True,
        "heatmaps": True,
        "codec": "mp4v",
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path, encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
        cfg["_config_dir"] = str(Path(path).resolve().parent)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg
