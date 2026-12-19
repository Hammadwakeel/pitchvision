"""Detector latency benchmark on real video frames (batch 1, frames decoded on the fly, only predict() timed).

Records wall-clock ms per predict() call (pre + inference + NMS, i.e. what the pipeline pays) and the
Ultralytics per-stage split, plus UTC start/end so scripts/make_summary.py can average tegrastats power over
exactly the timed window.

usage: python3 scripts/bench.py --weights w.engine --video /media_in/clip.mp4 --imgsz 1280 --frames 300 \
           --out results/raw/bench_trt_fp16.json
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--half", action="store_true", help="FP16 for the PyTorch model")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.weights, task="detect")
    cap = cv2.VideoCapture(a.video)
    frames_needed = a.warmup + a.frames
    wall, pre, inf, post = [], [], [], []
    i = 0
    t_start = None
    while i < frames_needed:
        ok, frame = cap.read()
        if not ok:  # loop the clip if it is shorter than requested
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        if i == a.warmup:
            t_start = utc()
        t0 = time.perf_counter()
        r = model.predict(frame, imgsz=a.imgsz, conf=0.15, iou=0.5, device=0, half=a.half, verbose=False)[0]
        dt = (time.perf_counter() - t0) * 1000
        if i >= a.warmup:
            wall.append(dt)
            pre.append(r.speed["preprocess"])
            inf.append(r.speed["inference"])
            post.append(r.speed["postprocess"])
        i += 1
    t_end = utc()
    w = np.array(wall)
    res = {
        "label": a.label or Path(a.weights).name, "weights": a.weights, "imgsz": a.imgsz, "frames": len(w),
        "input_resolution": [int(cap.get(3)), int(cap.get(4))], "half": a.half,
        "wall_ms": {"mean": round(float(w.mean()), 2), "p50": round(float(np.percentile(w, 50)), 2),
                    "p95": round(float(np.percentile(w, 95)), 2)},
        "fps_from_mean": round(1000.0 / float(w.mean()), 2),
        "stage_ms_mean": {"preprocess": round(float(np.mean(pre)), 2), "inference": round(float(np.mean(inf)), 2),
                          "postprocess": round(float(np.mean(post)), 2)},
        "inference_ms_p50": round(float(np.percentile(inf, 50)), 2),
        "inference_ms_p95": round(float(np.percentile(inf, 95)), 2),
        "utc_start": t_start, "utc_end": t_end,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
