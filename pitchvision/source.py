"""Frame sources: video file or RTSP/HTTP stream via OpenCV."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import cv2
import numpy as np

log = logging.getLogger(__name__)


class VideoSource:
    def __init__(self, uri: str, start_s: float = 0.0, max_frames: int | None = None):
        self.uri = str(uri)
        self.is_stream = self.uri.startswith(("rtsp://", "http://", "https://"))
        self.cap = cv2.VideoCapture(self.uri, cv2.CAP_FFMPEG) if self.is_stream else cv2.VideoCapture(self.uri)
        if not self.cap.isOpened():
            raise OSError(f"cannot open source {self.uri!r}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if fps and fps > 1 else 25.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.max_frames = max_frames
        if start_s and not self.is_stream:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * self.fps))
        log.info("source %s %dx%d @ %.2f fps", "stream" if self.is_stream else "file", self.width, self.height,
                 self.fps)

    def __iter__(self) -> Iterator[np.ndarray]:
        n = 0
        while self.max_frames is None or n < self.max_frames:
            ok, frame = self.cap.read()
            if not ok:
                break
            n += 1
            yield frame

    def close(self) -> None:
        self.cap.release()
