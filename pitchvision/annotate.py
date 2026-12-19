"""Frame annotation: boxes, track IDs, team colours, ball marker, minimap inset and a HUD."""

from __future__ import annotations

import cv2
import numpy as np

REFEREE_BGR = (0, 220, 255)
UNKNOWN_BGR = (180, 180, 180)


def team_color(team: int, colors_bgr) -> tuple[int, int, int]:
    if team in (0, 1):
        return tuple(int(c) for c in colors_bgr[team])
    return UNKNOWN_BGR


def draw_tracks(frame: np.ndarray, tracks: list[dict], colors_bgr) -> None:
    """tracks: dicts with xyxy, track_id, cls_name, team."""
    for t in tracks:
        x1, y1, x2, y2 = (int(v) for v in t["xyxy"])
        col = REFEREE_BGR if t["cls_name"] == "referee" else team_color(t["team"], colors_bgr)
        cx, by = (x1 + x2) // 2, y2
        w = max(8, (x2 - x1) // 2)
        cv2.ellipse(frame, (cx, by), (w, max(3, w // 3)), 0, -45, 235, col, 2, cv2.LINE_AA)
        label = f"{t['track_id']}" + (" GK" if t["cls_name"] == "goalkeeper" else "") + \
                (" REF" if t["cls_name"] == "referee" else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (cx - tw // 2 - 3, by + 4), (cx + tw // 2 + 3, by + th + 10), col, -1)
        cv2.putText(frame, label, (cx - tw // 2, by + th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                    cv2.LINE_AA)


def draw_ball(frame: np.ndarray, xy, predicted: bool, owner_xyxy=None) -> None:
    if xy is None:
        return
    x, y = int(xy[0]), int(xy[1])
    col = (0, 255, 255) if not predicted else (0, 150, 150)
    pts = np.array([[x, y - 8], [x - 7, y - 20], [x + 7, y - 20]], np.int32)
    cv2.fillPoly(frame, [pts], col)
    cv2.polylines(frame, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)
    if owner_xyxy is not None:
        x1, y1, x2, _ = (int(v) for v in owner_xyxy)
        cx = (x1 + x2) // 2
        cv2.drawMarker(frame, (cx, y1 - 10), (255, 255, 255), cv2.MARKER_TRIANGLE_DOWN, 12, 2)


def inset(frame: np.ndarray, small: np.ndarray, width_frac: float = 0.28, pad: int = 12) -> None:
    H, W = frame.shape[:2]
    w = int(W * width_frac)
    h = int(small.shape[0] * w / small.shape[1])
    m = cv2.resize(small, (w, h), interpolation=cv2.INTER_AREA)
    y0, x0 = H - h - pad, W - w - pad
    frame[y0:y0 + h, x0:x0 + w] = cv2.addWeighted(frame[y0:y0 + h, x0:x0 + w], 0.15, m, 0.85, 0)
    cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + w, y0 + h), (255, 255, 255), 1)


def hud(frame: np.ndarray, fps: float, share: dict, colors_bgr, engine: str, owner_team) -> None:
    lines = [f"{engine}  {fps:5.1f} FPS"]
    cv2.rectangle(frame, (10, 10), (330, 82), (0, 0, 0), -1)
    cv2.putText(frame, lines[0], (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    x = 20
    for t in (0, 1):
        col = team_color(t, colors_bgr)
        cv2.rectangle(frame, (x, 50), (x + 18, 68), col, -1)
        txt = f"{100 * share.get(t, 0):4.1f}%" + ("*" if owner_team == t else "")
        cv2.putText(frame, txt, (x + 24, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        x += 150


def draw_pitch_overlay(frame: np.ndarray, H_pitch_to_img: np.ndarray, polylines, color=(255, 255, 0)) -> None:
    """Project pitch markings (metre polylines) into the frame: a live check of homography + camera motion."""
    h, w = frame.shape[:2]
    for ln in polylines:
        pts = np.hstack([ln, np.ones((len(ln), 1))]) @ H_pitch_to_img.T
        ok = pts[:, 2] > 1e-6
        if ok.sum() < 2:
            continue
        p = pts[ok, :2] / pts[ok, 2:3]
        if np.abs(p).max() > 10 * max(h, w):
            continue
        cv2.polylines(frame, [np.round(p).astype(np.int32)], False, color, 1, cv2.LINE_AA)
