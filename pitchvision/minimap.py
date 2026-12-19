"""Top-down pitch rendering: minimap with player dots, and per-team heatmaps."""

from __future__ import annotations

import cv2
import numpy as np

GRASS = (60, 140, 60)
LINE = (235, 235, 235)


def standard_markings(L: float = 105.0, W: float = 68.0) -> dict:
    """FIFA-style markings (metres): boundary, halfway line, centre circle, penalty and goal areas."""
    def rect(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]

    lines = [rect(0, 0, L, W), [[L / 2, 0], [L / 2, W]]]
    for x0, s in ((0.0, 1), (L, -1)):
        lines.append(rect(x0, W / 2 - 20.16, x0 + s * 16.5, W / 2 + 20.16))
        lines.append(rect(x0, W / 2 - 9.16, x0 + s * 5.5, W / 2 + 9.16))
    return {"lines": lines, "circles": [[L / 2, W / 2, 9.15]],
            "spots": [[L / 2, W / 2], [11.0, W / 2], [L - 11.0, W / 2]]}


def marking_polylines(markings: dict) -> list[np.ndarray]:
    """All markings as metre polylines (circles sampled), e.g. for projecting into the image."""
    out = [np.asarray(ln, float) for ln in markings.get("lines", [])]
    t = np.linspace(0, 2 * np.pi, 73)
    for cx, cy, r in markings.get("circles", []):
        out.append(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)]))
    return out


class PitchCanvas:
    """Maps pitch metres to canvas pixels (origin top-left corner, x along length). `markings` (metres) defaults to
    standard FIFA markings; pass custom ones for small-sided or non-standard pitches."""

    def __init__(self, length_m: float = 105.0, width_m: float = 68.0, px_per_m: float = 5.0, margin_m: float = 3.0,
                 markings: dict | None = None):
        self.L, self.W = float(length_m), float(width_m)
        self.markings = markings or standard_markings(self.L, self.W)
        self.s = float(px_per_m)
        self.m = float(margin_m)
        self.size = (int(round((self.L + 2 * self.m) * self.s)), int(round((self.W + 2 * self.m) * self.s)))  # w, h
        self._base = self._draw_pitch()

    def to_px(self, xy_m) -> np.ndarray:
        p = np.asarray(xy_m, dtype=np.float64).reshape(-1, 2)
        return np.round((p + self.m) * self.s).astype(int)

    def _p(self, x, y) -> tuple[int, int]:
        q = self.to_px([[x, y]])[0]
        return int(q[0]), int(q[1])

    def _draw_pitch(self) -> np.ndarray:
        w, h = self.size
        img = np.full((h, w, 3), GRASS, np.uint8)
        t = max(1, int(self.s / 4))
        cv2.rectangle(img, self._p(0, 0), self._p(self.L, self.W), LINE, t)
        for ln in marking_polylines(self.markings):
            cv2.polylines(img, [self.to_px(ln).astype(np.int32)], False, LINE, t, cv2.LINE_AA)
        for x, y in self.markings.get("spots", []):
            cv2.circle(img, self._p(x, y), max(1, int(0.3 * self.s)), LINE, -1)
        return img

    def base(self) -> np.ndarray:
        return self._base.copy()

    def render(self, players: list[tuple[int, tuple[float, float], tuple[int, int, int]]],
               ball_xy_m=None, ball_predicted: bool = False) -> np.ndarray:
        """players: list of (track_id, (x_m, y_m), bgr colour)."""
        img = self.base()
        r = max(3, int(1.1 * self.s))
        for _tid, xy, col in players:
            p = self.to_px([xy])[0]
            cv2.circle(img, (int(p[0]), int(p[1])), r, col, -1)
            cv2.circle(img, (int(p[0]), int(p[1])), r, (20, 20, 20), 1)
        if ball_xy_m is not None:
            p = self.to_px([ball_xy_m])[0]
            cv2.circle(img, (int(p[0]), int(p[1])), max(2, r // 2 + 1), (0, 255, 255) if not ball_predicted
                       else (0, 160, 160), -1)
        return img


class Heatmap:
    def __init__(self, length_m: float = 105.0, width_m: float = 68.0, cell_m: float = 1.0, sigma_cells: float = 1.5):
        self.cell = float(cell_m)
        self.L, self.W = float(length_m), float(width_m)
        self.grid = np.zeros((int(np.ceil(width_m / cell_m)), int(np.ceil(length_m / cell_m))), np.float64)
        self.sigma = sigma_cells

    def add(self, xy_m) -> None:
        for x, y in np.asarray(xy_m, dtype=np.float64).reshape(-1, 2):
            if 0 <= x < self.L and 0 <= y < self.W:
                self.grid[int(y / self.cell), int(x / self.cell)] += 1

    def density(self) -> np.ndarray:
        g = cv2.GaussianBlur(self.grid, (0, 0), self.sigma) if self.sigma > 0 else self.grid
        return g / g.max() if g.max() > 0 else g

    def render(self, canvas: PitchCanvas, alpha: float = 0.65) -> np.ndarray:
        img = canvas.base()
        d = self.density()
        x0, y0 = canvas.to_px([[0, 0]])[0]
        x1, y1 = canvas.to_px([[self.L, self.W]])[0]
        up = cv2.resize((d * 255).astype(np.uint8), (int(x1 - x0), int(y1 - y0)), interpolation=cv2.INTER_LINEAR)
        col = cv2.applyColorMap(up, cv2.COLORMAP_JET)
        roi = img[y0:y1, x0:x1]
        mask = (up > 10)[..., None]
        img[y0:y1, x0:x1] = np.where(mask, (alpha * col + (1 - alpha) * roi).astype(np.uint8), roi)
        return img
