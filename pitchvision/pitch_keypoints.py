"""32-keypoint pitch model + per-frame homography from a YOLO pose model.

Keypoint order follows the Roboflow "football-field-detection" dataset (same layout as roboflow/sports
SoccerPitchConfiguration): a 120 m x 70 m pitch, origin at the top-left corner flag, x along the length.
The dataset's `flip_idx` (left/right mirror pairs) is consistent with this order, and the per-image fit of the
ground-truth keypoints to this model is reported by scripts/eval_pitch.py as a check.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

log = logging.getLogger(__name__)

L, W = 120.0, 70.0
PBW, PBL, GBW, GBL, CCR, PSD = 41.0, 20.15, 18.32, 5.5, 9.15, 11.0


def pitch_vertices(length: float = L, width: float = W) -> np.ndarray:
    """32 x 2 pitch coordinates (metres) in dataset keypoint order."""
    Lg, Wd = length, width
    v = [
        (0, 0), (0, (Wd - PBW) / 2), (0, (Wd - GBW) / 2), (0, (Wd + GBW) / 2), (0, (Wd + PBW) / 2), (0, Wd),
        (GBL, (Wd - GBW) / 2), (GBL, (Wd + GBW) / 2), (PSD, Wd / 2),
        (PBL, (Wd - PBW) / 2), (PBL, (Wd - GBW) / 2), (PBL, (Wd + GBW) / 2), (PBL, (Wd + PBW) / 2),
        (Lg / 2, 0), (Lg / 2, Wd / 2 - CCR), (Lg / 2, Wd / 2 + CCR), (Lg / 2, Wd),
        (Lg - PBL, (Wd - PBW) / 2), (Lg - PBL, (Wd - GBW) / 2), (Lg - PBL, (Wd + GBW) / 2),
        (Lg - PBL, (Wd + PBW) / 2), (Lg - PSD, Wd / 2), (Lg - GBL, (Wd - GBW) / 2), (Lg - GBL, (Wd + GBW) / 2),
        (Lg, 0), (Lg, (Wd - PBW) / 2), (Lg, (Wd - GBW) / 2), (Lg, (Wd + GBW) / 2), (Lg, (Wd + PBW) / 2), (Lg, Wd),
        (Lg / 2 - CCR, Wd / 2), (Lg / 2 + CCR, Wd / 2),
    ]
    return np.array(v, float)


def fit_homography(img_xy: np.ndarray, conf: np.ndarray, thr: float = 0.5,
                   ransac_m: float = 1.0) -> tuple[np.ndarray | None, int]:
    """Image->pitch homography from keypoints with confidence >= thr. Returns (H or None, n_inliers).

    ransac_m is the RANSAC inlier threshold in pitch metres; 0 means plain least squares on all points."""
    ok = conf >= thr
    if ok.sum() < 4:
        return None, 0
    src, dst = img_xy[ok].astype(np.float64), pitch_vertices()[ok]
    if ransac_m <= 0:
        H, _ = cv2.findHomography(src, dst, 0)
        return (H, int(ok.sum())) if H is not None else (None, 0)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_m)
    if H is None:
        return None, 0
    return H, int(inl.sum())


class KeypointHomography:
    """Runs a pose model each frame and returns an image->pitch homography (keeps the last good one)."""

    def __init__(self, weights: str, imgsz: int = 640, conf_thr: float = 0.5, device=0, half: bool = True,
                 min_inliers: int = 6, ransac_m: float = 1.0):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="pose")
        self.imgsz, self.thr, self.device, self.half = imgsz, conf_thr, device, half
        self.min_inliers, self.ransac_m = min_inliers, ransac_m
        self.H: np.ndarray | None = None
        self.updates = 0
        self.misses = 0

    def __call__(self, frame: np.ndarray) -> np.ndarray | None:
        r = self.model.predict(frame, imgsz=self.imgsz, device=self.device, half=self.half, verbose=False)[0]
        if r.keypoints is not None and len(r.keypoints):
            k = r.keypoints
            i = int(r.boxes.conf.argmax()) if r.boxes is not None and len(r.boxes) else 0
            H, n = fit_homography(k.xy[i].cpu().numpy(), k.conf[i].cpu().numpy(), self.thr, self.ransac_m)
            if H is not None and n >= self.min_inliers:
                self.H = H
                self.updates += 1
                return self.H
        self.misses += 1
        return self.H
