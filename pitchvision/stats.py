"""Per-player distance and speed from pitch-plane trajectories.

Positions (metres) are smoothed with a centred moving average; steps implying a speed above `max_speed_mps`
(ID switches, homography/camera-motion glitches) are discarded rather than counted. Speed is computed over a
1-second window. Accuracy is bounded by the homography fit, camera-motion drift and the foot-point estimate
(box bottom centre); see the README for the measured keypoint error.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


def moving_average(xy: np.ndarray, window: int) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if window <= 1 or len(xy) < 3:
        return xy
    w = min(window, len(xy) if len(xy) % 2 else len(xy) - 1)
    pad = w // 2
    padded = np.pad(xy, ((pad, pad), (0, 0)), mode="edge")
    k = np.ones(w) / w
    return np.stack([np.convolve(padded[:, i], k, mode="valid") for i in range(2)], axis=1)


@dataclass
class TrackStats:
    distance_m: float
    max_speed_mps: float
    mean_speed_mps: float
    frames: int
    rejected_steps: int


def trajectory_stats(frames: np.ndarray, xy: np.ndarray, fps: float, smooth_window: int = 7,
                     max_speed_mps: float = 11.0) -> TrackStats:
    """frames: increasing frame indices; xy: Nx2 metres."""
    frames = np.asarray(frames)
    xy = moving_average(xy, smooth_window)
    if len(xy) < 2:
        return TrackStats(0.0, 0.0, 0.0, int(len(xy)), 0)
    dt = np.diff(frames) / fps
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    speed = np.divide(step, dt, out=np.zeros_like(step), where=dt > 0)
    ok = (speed <= max_speed_mps) & (dt > 0) & (dt <= 1.0)
    dist = float(step[ok].sum())
    # 1-second window speed on valid samples
    win = max(1, int(round(fps)))
    max_spd = 0.0
    if len(xy) > win:
        disp = np.linalg.norm(xy[win:] - xy[:-win], axis=1)
        span = (frames[win:] - frames[:-win]) / fps
        v = np.divide(disp, span, out=np.zeros_like(disp), where=span > 0)
        v = v[(v <= max_speed_mps) & (span <= 2.0)]
        max_spd = float(v.max()) if len(v) else 0.0
    total_t = float(dt[ok].sum())
    mean_spd = dist / total_t if total_t > 0 else 0.0
    return TrackStats(dist, max_spd, mean_spd, int(len(xy)), int((~ok).sum()))


@dataclass
class StatsAccumulator:
    fps: float
    smooth_window: int = 7
    max_speed_mps: float = 11.0
    tracks: dict = field(default_factory=lambda: defaultdict(lambda: {"f": [], "xy": [], "team": []}))

    def add(self, frame_idx: int, track_id: int, team: int, xy_m) -> None:
        t = self.tracks[track_id]
        t["f"].append(frame_idx)
        t["xy"].append((float(xy_m[0]), float(xy_m[1])))
        t["team"].append(team)

    def summary(self, min_frames: int = 15) -> list[dict]:
        out = []
        for tid, t in sorted(self.tracks.items()):
            if len(t["f"]) < min_frames:
                continue
            s = trajectory_stats(np.array(t["f"]), np.array(t["xy"]), self.fps, self.smooth_window,
                                 self.max_speed_mps)
            teams = [x for x in t["team"] if x in (0, 1)]
            team = max(set(teams), key=teams.count) if teams else -1
            out.append({"track_id": int(tid), "team": int(team), "frames": s.frames,
                        "seconds": round(s.frames / self.fps, 2), "distance_m": round(s.distance_m, 1),
                        "max_speed_kmh": round(s.max_speed_mps * 3.6, 1),
                        "mean_speed_kmh": round(s.mean_speed_mps * 3.6, 1), "rejected_steps": s.rejected_steps})
        return out
