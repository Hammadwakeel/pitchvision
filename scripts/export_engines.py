"""Export a trained .pt to TensorRT FP16 and INT8 engines on the target Jetson (engines are device and TensorRT
version specific, so they are never committed). INT8 calibration uses the *validation* split, never test.

usage: python3 scripts/export_engines.py --weights /work/runs/y11s_1280/weights/best.pt \
           --data /data/fpd/data/data.yaml --imgsz 1280 --modes fp16 int8
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--modes", nargs="+", default=["fp16", "int8"], choices=["fp16", "int8"])
    ap.add_argument("--workspace", type=float, default=2.0, help="TensorRT workspace in GiB")
    a = ap.parse_args()

    from ultralytics import YOLO

    w = Path(a.weights)
    log_path = w.parent / "export_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for mode in a.modes:
        t0 = time.time()
        kw = dict(format="engine", imgsz=a.imgsz, batch=1, device=0, dynamic=False, simplify=True,
                  workspace=a.workspace)
        if mode == "fp16":
            kw["half"] = True
        else:
            # ultralytics 8.3.51 forces dynamic=True for INT8 and then scales the max profile shape by the
            # workspace in *bytes* (exporter.py L829), which TensorRT rejects; workspace=None avoids it.
            kw.update(int8=True, data=a.data, fraction=1.0, workspace=None)
        path = Path(YOLO(str(w)).export(**kw))
        dst = w.with_name(f"{w.stem}_{mode}.engine")
        shutil.move(str(path), dst)
        log[mode] = {"engine": str(dst), "imgsz": a.imgsz, "build_s": round(time.time() - t0, 1),
                     "size_mb": round(dst.stat().st_size / 1e6, 2),
                     "calibration": "val split" if mode == "int8" else None}
        print(json.dumps(log[mode]))
        log_path.write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
