"""Person tracking with Ultralytics' ByteTrack implementation (players, goalkeepers, referees)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .detector import Detections


class _Boxes:
    """Minimal stand-in for ultralytics Boxes (conf, xywh, cls as numpy) accepted by BYTETracker.update."""

    def __init__(self, det: Detections):
        self.conf = det.conf
        self.cls = det.cls.astype(np.float32)
        x1, y1, x2, y2 = det.xyxy.T if len(det) else (np.zeros(0),) * 4
        self.xywh = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1).astype(np.float32) \
            if len(det) else np.zeros((0, 4), np.float32)


class PersonTracker:
    def __init__(self, fps: float, track_high_thresh: float = 0.45, track_low_thresh: float = 0.1,
                 new_track_thresh: float = 0.5, track_buffer: int = 60, match_thresh: float = 0.8,
                 fuse_score: bool = True):
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(tracker_type="bytetrack", track_high_thresh=track_high_thresh,
                               track_low_thresh=track_low_thresh, new_track_thresh=new_track_thresh,
                               track_buffer=track_buffer, match_thresh=match_thresh, fuse_score=fuse_score)
        self.tracker = BYTETracker(args, frame_rate=int(round(fps)))

    def update(self, det: Detections) -> list[dict]:
        """Returns tracked objects: dicts with xyxy, track_id, conf, cls."""
        out = self.tracker.update(_Boxes(det))
        res = []
        for row in np.asarray(out).reshape(-1, 8) if len(out) else []:
            x1, y1, x2, y2, tid, conf, cls, _idx = row
            res.append({"xyxy": (float(x1), float(y1), float(x2), float(y2)), "track_id": int(tid),
                        "conf": float(conf), "cls": int(cls)})
        return res
