"""Detector wrapper around Ultralytics YOLO (.pt PyTorch or .engine TensorRT)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import BALL, CLASS_NAMES

log = logging.getLogger(__name__)


@dataclass
class Detections:
    xyxy: np.ndarray  # Nx4 float32
    conf: np.ndarray  # N
    cls: np.ndarray  # N int

    def __len__(self) -> int:
        return len(self.conf)

    def select(self, mask: np.ndarray) -> Detections:
        return Detections(self.xyxy[mask], self.conf[mask], self.cls[mask])

    @classmethod
    def empty(cls) -> Detections:
        return cls(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int))


class Detector:
    def __init__(self, weights: str, imgsz: int = 1280, conf: float = 0.3, ball_conf: float = 0.15,
                 iou: float = 0.5, device=0, half: bool = True, ball_tiles: str | None = None,
                 ball_tile_overlap: float = 0.15):
        from ultralytics import YOLO  # heavy import kept local so CPU unit tests do not need it

        self.weights = str(weights)
        self.engine_name = self._engine_name(self.weights)
        self.model = YOLO(self.weights, task="detect")
        self.imgsz, self.conf, self.ball_conf, self.iou = imgsz, conf, ball_conf, iou
        self.device, self.half = device, half
        # optional SAHI-style ball pass: "RxC" grid, each tile at imgsz, ball boxes merged by NMS
        self.ball_grid = tuple(int(v) for v in ball_tiles.lower().split("x")) if ball_tiles else None
        self.ball_tile_overlap = ball_tile_overlap
        names = getattr(self.model, "names", None) or {}
        if names and tuple(names[i] for i in sorted(names)) != CLASS_NAMES:
            log.warning("model class names %s differ from expected %s", names, CLASS_NAMES)
        log.info("detector %s (%s) imgsz=%d", self.weights, self.engine_name, imgsz)

    @staticmethod
    def _engine_name(w: str) -> str:
        p = Path(w)
        if p.suffix == ".engine":
            return "TRT INT8" if "int8" in p.stem.lower() else "TRT FP16"
        return "PyTorch"

    def __call__(self, frame: np.ndarray) -> tuple[Detections, float]:
        t0 = time.perf_counter()
        r = self.model.predict(frame, imgsz=self.imgsz, conf=min(self.conf, self.ball_conf), iou=self.iou,
                               device=self.device, half=self.half, verbose=False)[0]
        b = r.boxes
        det = Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                         b.cls.cpu().numpy().astype(int))
        keep = np.where(det.cls == BALL, det.conf >= self.ball_conf, det.conf >= self.conf)
        det = det.select(keep)
        if self.ball_grid is not None:
            det = self._tiled_ball(frame, det)
        return det, (time.perf_counter() - t0) * 1000.0

    def _tiled_ball(self, frame: np.ndarray, det: Detections) -> Detections:
        h, w = frame.shape[:2]
        rows, cols = self.ball_grid
        ov = self.ball_tile_overlap
        tw, th = int(np.ceil(w / (cols - (cols - 1) * ov))), int(np.ceil(h / (rows - (rows - 1) * ov)))
        bx, sc = [det.xyxy[det.cls == BALL]], [det.conf[det.cls == BALL]]
        for r in range(rows):
            for c in range(cols):
                x0 = min(int(round(c * tw * (1 - ov))), w - tw)
                y0 = min(int(round(r * th * (1 - ov))), h - th)
                res = self.model.predict(frame[y0:y0 + th, x0:x0 + tw], imgsz=self.imgsz, conf=self.ball_conf,
                                         iou=self.iou, device=self.device, half=self.half, classes=[BALL],
                                         verbose=False)[0]
                bx.append(res.boxes.xyxy.cpu().numpy().astype(np.float32) + np.float32([x0, y0, x0, y0]))
                sc.append(res.boxes.conf.cpu().numpy().astype(np.float32))
        b, s = np.vstack(bx), np.concatenate(sc)
        keep = nms_xyxy(b, s, 0.3)
        persons = det.select(det.cls != BALL)
        return Detections(np.vstack([persons.xyxy, b[keep]]), np.concatenate([persons.conf, s[keep]]),
                          np.concatenate([persons.cls, np.full(len(keep), BALL)]))


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, thr: float) -> np.ndarray:
    """Greedy NMS, returns kept indices (numpy only)."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while len(order):
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if not len(rest):
            break
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])  # noqa: E731
        o = inter / (area(boxes[i]) + area(boxes[rest]) - inter + 1e-9)
        order = rest[o < thr]
    return np.array(keep, int)
