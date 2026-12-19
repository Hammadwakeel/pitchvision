"""Image <-> pitch mapping.

A pitch homography is estimated from >= 4 manually picked keypoints (YAML) on a reference frame. For a
panning broadcast camera, `CameraMotion` estimates the frame-to-reference homography from sparse optical flow
on background pixels (players masked out), so image points of frame t are mapped with H_ref @ R_t.
Pitch coordinates are metres with origin at the top-left corner flag: x along the length, y along the width.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to Nx2 points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return hom[:, :2] / hom[:, 2:3]


class PitchHomography:
    def __init__(self, image_pts, pitch_pts, length_m: float = 105.0, width_m: float = 68.0,
                 markings: dict | None = None):
        self.image_pts = np.asarray(image_pts, dtype=np.float64).reshape(-1, 2)
        self.pitch_pts = np.asarray(pitch_pts, dtype=np.float64).reshape(-1, 2)
        if len(self.image_pts) < 4 or len(self.image_pts) != len(self.pitch_pts):
            raise ValueError("need >= 4 matching image/pitch keypoints")
        self.length_m, self.width_m = float(length_m), float(width_m)
        self.markings = markings  # optional custom pitch lines/circles (metres), see minimap.PitchCanvas
        self.keyframes: dict[int, PitchHomography] = {}
        method = cv2.RANSAC if len(self.image_pts) > 4 else 0
        H, _ = cv2.findHomography(self.image_pts, self.pitch_pts, method, 1.0)
        if H is None:
            raise ValueError("homography estimation failed (degenerate keypoints?)")
        self.H = H
        self.H_inv = np.linalg.inv(H)

    @classmethod
    def from_yaml(cls, path: str | Path, length_m: float = 105.0, width_m: float = 68.0):
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f)
        L, W, mk = d.get("length_m", length_m), d.get("width_m", width_m), d.get("markings")
        pts = d["points"]
        h = cls([p["image"] for p in pts], [p["pitch"] for p in pts], L, W, mk)
        # optional re-calibration keyframes (frame index relative to the first processed frame)
        h.keyframes = {int(k["frame"]): cls([p["image"] for p in k["points"]], [p["pitch"] for p in k["points"]],
                                            L, W, mk) for k in d.get("keyframes", [])}
        return h

    def image_to_pitch(self, pts) -> np.ndarray:
        return project(self.H, pts)

    def pitch_to_image(self, pts) -> np.ndarray:
        return project(self.H_inv, pts)

    def reprojection_error_m(self) -> dict:
        """Residuals of the keypoints in pitch metres (fit error only; a lower bound on real error)."""
        err = np.linalg.norm(self.image_to_pitch(self.image_pts) - self.pitch_pts, axis=1)
        return {"rms_m": float(np.sqrt(np.mean(err ** 2))), "max_m": float(err.max()), "n_points": int(len(err))}

    def inside_pitch(self, pitch_xy: np.ndarray, margin_m: float = 3.0) -> np.ndarray:
        p = np.asarray(pitch_xy).reshape(-1, 2)
        return ((p[:, 0] >= -margin_m) & (p[:, 0] <= self.length_m + margin_m) &
                (p[:, 1] >= -margin_m) & (p[:, 1] <= self.width_m + margin_m))


class CameraMotion:
    """Accumulates frame(t) -> reference-frame homography R_t from LK optical flow on background points."""

    def __init__(self, flow_width: int = 640, max_corners: int = 400):
        self.flow_width = flow_width
        self.max_corners = max_corners
        self.prev_gray = None
        self.scale = 1.0
        self.R = np.eye(3)
        self.last_inliers = 0
        self.failures = 0

    def _prep(self, frame):
        h, w = frame.shape[:2]
        self.scale = self.flow_width / float(w) if w > self.flow_width else 1.0
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA) \
            if self.scale != 1.0 else frame
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def reset(self) -> None:
        """Re-anchor: the current frame becomes the reference (used at calibration keyframes)."""
        self.R = np.eye(3)

    def update(self, frame, boxes_xyxy=None, roi_polygon=None) -> np.ndarray:
        """boxes_xyxy: moving objects to exclude; roi_polygon: Nx2 image polygon (full-res pixels) to restrict
        features to, e.g. the pitch, so that off-pitch structures with parallax (buildings) are ignored."""
        gray = self._prep(frame)
        if self.prev_gray is None:
            self.prev_gray = gray
            return self.R
        if roi_polygon is not None:
            mask = np.zeros(gray.shape, np.uint8)
            cv2.fillPoly(mask, [np.round(np.asarray(roi_polygon) * self.scale).astype(np.int32)], 255)
        else:
            mask = np.full(gray.shape, 255, np.uint8)
        if boxes_xyxy is not None:
            for x1, y1, x2, y2 in np.asarray(boxes_xyxy).reshape(-1, 4) * self.scale:
                cv2.rectangle(mask, (int(x1) - 3, int(y1) - 3), (int(x2) + 3, int(y2) + 3), 0, -1)
        p0 = cv2.goodFeaturesToTrack(self.prev_gray, self.max_corners, 0.01, 8, mask=mask)
        F = None
        if p0 is not None and len(p0) >= 12:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
            good = st.reshape(-1) == 1
            if good.sum() >= 12:
                a, b = p1[good].reshape(-1, 2), p0[good].reshape(-1, 2)  # current -> previous
                F, inl = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
                self.last_inliers = int(inl.sum()) if inl is not None else 0
                if F is not None and self.last_inliers < 10:
                    F = None
        if F is None:
            self.failures += 1
        else:
            S = np.diag([self.scale, self.scale, 1.0])
            F_full = np.linalg.inv(S) @ F @ S
            self.R = self.R @ F_full
        self.prev_gray = gray
        return self.R
