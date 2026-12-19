"""Possession: nearest player to the ball, with hysteresis.

Each frame the controlling candidate is the nearest player (team 0/1) within `max_dist` of the ball. The
possessing team only changes after the same new team has been the candidate for `hysteresis_frames`
consecutive frames. Frames with no candidate keep the current owner (loose ball counts for the last team in
possession, as in common broadcast possession stats) but are also counted as `contested`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PossessionTracker:
    max_dist: float = 2.5
    hysteresis_frames: int = 6
    team: int | None = None
    player_id: int | None = None
    _cand_team: int | None = None
    _cand_count: int = 0
    frames: dict = field(default_factory=lambda: {0: 0, 1: 0})
    contested: int = 0
    no_ball: int = 0

    def update(self, ball_xy, players: list[tuple[int, int, tuple[float, float]]]):
        """players: list of (track_id, team, (x, y)); team must be 0 or 1 (others ignored).
        Returns (team or None, player_id or None)."""
        if ball_xy is None:
            self.no_ball += 1
            return self.team, self.player_id
        best, best_d = None, np.inf
        bx, by = ball_xy
        for tid, team, (x, y) in players:
            if team not in (0, 1):
                continue
            d = float(np.hypot(x - bx, y - by))
            if d < best_d:
                best, best_d = (tid, team), d
        if best is None or best_d > self.max_dist:
            self.contested += 1
            self._cand_team, self._cand_count = None, 0
        else:
            tid, team = best
            if team == self.team:
                self.player_id = tid
                self._cand_team, self._cand_count = None, 0
            else:
                if team == self._cand_team:
                    self._cand_count += 1
                else:
                    self._cand_team, self._cand_count = team, 1
                if self.team is None or self._cand_count >= self.hysteresis_frames:
                    self.team, self.player_id = team, tid
                    self._cand_team, self._cand_count = None, 0
        if self.team is not None:
            self.frames[self.team] += 1
        return self.team, self.player_id

    def share(self) -> dict:
        tot = self.frames[0] + self.frames[1]
        if tot == 0:
            return {0: 0.0, 1: 0.0}
        return {t: self.frames[t] / tot for t in (0, 1)}
