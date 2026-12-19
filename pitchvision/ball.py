"""Ball tracking: pick one ball per frame, gate by motion, bridge short gaps.

Online: the candidate closest to the constant-velocity prediction (within a gate that grows with the gap) is
accepted; otherwise the highest-confidence candidate if the track is lost. During a gap of up to `max_gap`
frames the predicted position is reported (flagged `predicted`). Offline: `interpolate_gaps` fills gaps of
up to `max_gap` frames linearly between two observed positions (used for CSV/JSON exports).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BallState:
    xy: tuple[float, float] | None
    conf: float = 0.0
    predicted: bool = False


class BallTracker:
    def __init__(self, max_gap: int = 10, max_jump_px: float = 120.0):
        self.max_gap = max_gap
        self.max_jump_px = max_jump_px
        self.last_xy: np.ndarray | None = None
        self.velocity = np.zeros(2)
        self.gap = 0

    def _predicted(self) -> np.ndarray | None:
        if self.last_xy is None:
            return None
        return self.last_xy + self.velocity * (self.gap + 1)

    def update(self, candidates: np.ndarray) -> BallState:
        """candidates: Nx3 array of (cx, cy, conf) ball detections for this frame (N may be 0)."""
        cand = np.asarray(candidates, dtype=np.float64).reshape(-1, 3)
        pred = self._predicted()
        chosen = None
        if len(cand):
            if pred is not None and self.gap <= self.max_gap:
                d = np.linalg.norm(cand[:, :2] - pred, axis=1)
                gate = self.max_jump_px * (self.gap + 1)
                ok = d <= gate
                if ok.any():
                    chosen = cand[np.argmin(np.where(ok, d, np.inf))]
                elif self.gap >= 3:  # track likely wrong: re-acquire on the most confident candidate
                    chosen = cand[cand[:, 2].argmax()]
            else:
                chosen = cand[cand[:, 2].argmax()]
        if chosen is not None:
            xy = chosen[:2]
            if self.last_xy is not None and self.gap <= self.max_gap:
                self.velocity = 0.6 * self.velocity + 0.4 * (xy - self.last_xy) / (self.gap + 1)
            else:
                self.velocity = np.zeros(2)
            self.last_xy, self.gap = xy, 0
            return BallState((float(xy[0]), float(xy[1])), float(chosen[2]), False)
        self.gap += 1
        if pred is not None and self.gap <= self.max_gap:
            return BallState((float(pred[0]), float(pred[1])), 0.0, True)
        if self.gap > self.max_gap:
            self.last_xy, self.velocity = None, np.zeros(2)
        return BallState(None)


def interpolate_gaps(positions: list[tuple[float, float] | None], max_gap: int) -> list[tuple[float, float] | None]:
    """Linearly fill runs of None of length <= max_gap that are bounded by observations on both sides."""
    out = list(positions)
    n = len(out)
    i = 0
    while i < n:
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < n and out[j] is None:
            j += 1
        gap = j - i
        if i > 0 and j < n and gap <= max_gap:
            a, b = np.array(out[i - 1]), np.array(out[j])
            for k in range(gap):
                t = (k + 1) / (gap + 1)
                p = a + t * (b - a)
                out[i + k] = (float(p[0]), float(p[1]))
        i = j
    return out
