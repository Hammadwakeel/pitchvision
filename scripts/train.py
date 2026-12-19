"""Fine-tune a YOLO11 detector on the football-players-detection dataset (ball / goalkeeper / player / referee).

Run inside the Jetson container (see scripts/jetson_run.sh). Fixed seed, deterministic mode, all Ultralytics
logs and results.csv kept under the run directory.

usage: python3 scripts/train.py --model yolo11s.pt --data /data/fpd/data/data.yaml --imgsz 1280 --name y11s_1280
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--project", default="/work/runs")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()

    from ultralytics import YOLO

    t0 = time.time()
    model = YOLO(a.model)
    model.train(
        data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, patience=a.patience, seed=a.seed,
        deterministic=True, workers=a.workers, project=a.project, name=a.name, exist_ok=True, device=0,
        cache=False, plots=True, verbose=True,
    )
    meta = {
        "args": vars(a), "train_wall_s": round(time.time() - t0, 1), "host": platform.node(),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    Path(a.project, a.name, "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
