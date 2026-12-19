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
                 iou: float = 0.5, device=0, half: bool = True):
        from ultralytics import YOLO  # heavy import kept local so CPU unit tests do not need it

        self.weights = str(weights)
        self.engine_name = self._engine_name(self.weights)
        self.model = YOLO(self.weights, task="detect")
        self.imgsz, self.conf, self.ball_conf, self.iou = imgsz, conf, ball_conf, iou
        self.device, self.half = device, half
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
        return det.select(keep), (time.perf_counter() - t0) * 1000.0
