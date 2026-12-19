"""Per-class detection metrics (P, R, mAP50, mAP50-95) on the held-out test split for one or more engines.

usage: python3 scripts/evaluate.py --data /data/fpd/data/data.yaml --imgsz 1280 --out results/raw/eval_test.json \
           --weights /work/runs/y11s_1280/weights/best.pt /work/runs/y11s_1280/weights/best_fp16.engine ...
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def engine_label(w: str) -> str:
    p = Path(w)
    if p.suffix == ".engine":
        return "TRT INT8" if "int8" in p.stem else "TRT FP16"
    return "PyTorch FP32" if p.suffix == ".pt" else p.suffix


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from ultralytics import YOLO

    out = Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    for w in a.weights:
        t0 = time.time()
        model = YOLO(w, task="detect")
        m = model.val(data=a.data, split=a.split, imgsz=a.imgsz, batch=1, device=0, plots=False, verbose=True,
                      half=False, project="/tmp/pv_val", name="v", exist_ok=True)
        names = m.names
        per_class = {}
        for i, c in enumerate(m.box.ap_class_index):
            per_class[names[int(c)]] = {"P": round(float(m.box.p[i]), 4), "R": round(float(m.box.r[i]), 4),
                                        "mAP50": round(float(m.box.ap50[i]), 4),
                                        "mAP50-95": round(float(m.box.ap[i]), 4)}
        res[engine_label(w)] = {
            "weights": w, "split": a.split, "imgsz": a.imgsz,
            "all": {"P": round(float(m.box.mp), 4), "R": round(float(m.box.mr), 4),
                    "mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4)},
            "per_class": per_class, "speed_ms": {k: round(v, 2) for k, v in m.speed.items()},
            "eval_wall_s": round(time.time() - t0, 1),
        }
        print(json.dumps(res[engine_label(w)], indent=1))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
