"""Team assignment by jersey colour.

Feature per player: median colour of the torso region in HSV after masking pitch-green pixels, encoded as
(S*cos(hue), S*sin(hue), V) so that hue wrap-around (reds) and low-saturation kits (white/black) are handled.
Two-cluster k-means (numpy, k-means++ init, fixed seed) is fitted on player crops from the first frames.
Referees are excluded twice: by the detector's referee class, and by an outlier test (a crop far from both
team centroids is labelled -1). Per-track majority voting removes frame-to-frame flicker.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict, deque

import cv2
import numpy as np

log = logging.getLogger(__name__)

UNKNOWN = -1


def torso_crop(frame: np.ndarray, box) -> np.ndarray | None:
    """Upper-body region of a person box: rows 15-50 %, central 50 % of columns."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    h, w = y2 - y1, x2 - x1
    if h < 8 or w < 4:
        return None
    cy1, cy2 = y1 + int(0.15 * h), y1 + int(0.50 * h)
    cx1, cx2 = x1 + int(0.25 * w), x2 - int(0.25 * w)
    H, W = frame.shape[:2]
    cy1, cy2, cx1, cx2 = max(cy1, 0), min(cy2, H), max(cx1, 0), min(cx2, W)
    if cy2 - cy1 < 2 or cx2 - cx1 < 2:
        return None
    return frame[cy1:cy2, cx1:cx2]


def jersey_feature(crop_bgr: np.ndarray) -> np.ndarray | None:
    """3-D colour feature of a torso crop, or None if (almost) all pixels are pitch green."""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float64)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    green = (h >= 35) & (h <= 85) & (s >= 50) & (v >= 40)
    keep = ~green
    if keep.sum() < max(4, 0.15 * len(hsv)):
        return None
    h, s, v = h[keep], s[keep], v[keep]
    ang = h * (2 * np.pi / 180.0)  # OpenCV hue is 0..179
    sn = s / 255.0
    feat = np.stack([sn * np.cos(ang), sn * np.sin(ang), v / 255.0], axis=1)
    return np.median(feat, axis=0)


def feature_to_bgr(feat: np.ndarray) -> tuple[int, int, int]:
    """Inverse of the jersey feature encoding: (S*cos h, S*sin h, V) -> BGR display colour."""
    a, b, v = (float(x) for x in feat)
    hue = (np.degrees(np.arctan2(b, a)) % 360.0) / 2.0  # OpenCV hue 0..179
    sat = min(1.0, float(np.hypot(a, b)))
    hsv = np.uint8([[[round(hue) % 180, round(255 * sat), round(255 * min(1.0, max(0.0, v)))]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def kmeans(X: np.ndarray, k: int = 2, iters: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Plain k-means with k-means++ initialisation. Returns (centroids, labels)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    if len(X) < k:
        raise ValueError(f"need at least {k} samples, got {len(X)}")
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1), axis=1)
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(len(X), 1.0 / len(X))
        C.append(X[rng.choice(len(X), p=p)])
    C = np.array(C)
    labels = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        new = d.argmin(1)
        for j in range(k):
            if np.any(new == j):
                C[j] = X[new == j].mean(0)
        if np.array_equal(new, labels):
            break
        labels = new
    return C, labels


class TeamClassifier:
    def __init__(self, min_samples: int = 40, outlier_ratio: float = 1.0, vote_window: int = 60, seed: int = 0):
        self.min_samples = min_samples
        self.outlier_ratio = outlier_ratio
        self.seed = seed
        self.samples: list[np.ndarray] = []
        self.centroids: np.ndarray | None = None
        self.votes: dict[int, deque] = defaultdict(lambda: deque(maxlen=vote_window))

    def colors_bgr(self) -> list[tuple[int, int, int]] | None:
        """Display colours of the two fitted kits (None before fitting)."""
        return [feature_to_bgr(c) for c in self.centroids] if self.centroids is not None else None

    @property
    def fitted(self) -> bool:
        return self.centroids is not None

    def add_samples(self, feats) -> None:
        self.samples.extend(f for f in feats if f is not None)

    def fit(self, feats=None) -> np.ndarray:
        X = np.array(list(feats) if feats is not None else self.samples)
        C, labels = kmeans(X, 2, seed=self.seed)
        # trim the 10 % of samples farthest from their centroid (referees/occlusions) and refit once
        d = np.linalg.norm(X - C[labels], axis=1)
        keep = d <= np.quantile(d, 0.9)
        if keep.sum() >= 4:
            C, _ = kmeans(X[keep], 2, seed=self.seed)
        # deterministic team order: team 0 = the brighter kit (higher V)
        self.centroids = C[np.argsort(-C[:, 2])]
        log.info("team colours fitted on %d samples: %s", len(X), np.round(self.centroids, 3).tolist())
        return self.centroids

    def maybe_fit(self) -> bool:
        if not self.fitted and len(self.samples) >= self.min_samples:
            self.fit()
        return self.fitted

    def predict_feature(self, feat: np.ndarray | None) -> int:
        """Team 0/1 for one feature, or UNKNOWN if not fitted, no feature, or an outlier to both teams."""
        if feat is None or self.centroids is None:
            return UNKNOWN
        d = np.linalg.norm(self.centroids - feat, axis=1)
        sep = np.linalg.norm(self.centroids[0] - self.centroids[1])
        if d.min() > self.outlier_ratio * sep:
            return UNKNOWN
        return int(d.argmin())

    def assign(self, track_id: int, feat: np.ndarray | None) -> int:
        """Update a track's vote history and return its majority team."""
        t = self.predict_feature(feat)
        if t != UNKNOWN:
            self.votes[track_id].append(t)
        v = self.votes.get(track_id)
        if not v:
            return UNKNOWN
        return Counter(v).most_common(1)[0][0]


def goalkeeper_team(gk_x: float, team_mean_x: dict[int, float]) -> int:
    """A goalkeeper belongs to the team whose outfield players are, on average, closer to him along the pitch
    length (each team defends its own half). Returns UNKNOWN if team positions are not available."""
    if len(team_mean_x) < 2:
        return UNKNOWN
    return min(team_mean_x, key=lambda t: abs(team_mean_x[t] - gk_x))
