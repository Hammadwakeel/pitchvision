"""Small-ball ablation: full-frame inference vs full frame + SAHI-style tiled ball pass.

The tiled pass slices the frame into an R x C grid with overlap, runs the detector on every tile (upscaled to
`tile_imgsz`), keeps only ball boxes, maps them back and merges them with the full-frame balls by NMS.
Ball AP50 / AP50-95 are computed here with COCO-style 101-point interpolation (same code for every config).
Protocol: configurations are compared on the *valid* split; the chosen one is run once on *test*.

usage: python scripts/eval_ball_tiling.py --weights best.pt --data-root <.../data> --split valid \
          --configs none 2x2@960 2x2@1280 --out results/raw/ball_tiling_valid.json [--device cpu]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

BALL = 0


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between Nx4 and Mx4 xyxy boxes."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> np.ndarray:
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        o = iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][o < thr]
    return np.array(keep, int)


def ap_at(preds: list, gts: list, thr: float) -> tuple[float, float]:
    """preds: per image (boxes, scores); gts: per image boxes. Returns (AP, recall at all preds)."""
    recs = []
    n_gt = sum(len(g) for g in gts)
    for (pb, ps), gb in zip(preds, gts, strict=True):
        used = np.zeros(len(gb), bool)
        for j in ps.argsort()[::-1]:
            tp = 0
            if len(gb):
                o = iou(pb[j:j + 1], gb)[0]
                o[used] = 0
                k = int(o.argmax())
                if o[k] >= thr:
                    used[k] = True
                    tp = 1
            recs.append((ps[j], tp))
    if not recs or n_gt == 0:
        return 0.0, 0.0
    recs.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in recs])
    fp = np.cumsum([1 - r[1] for r in recs])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    ap = float(np.mean([prec[rec >= t].max() if np.any(rec >= t) else 0.0 for t in np.linspace(0, 1, 101)]))
    return ap, float(rec[-1])


def load_gt(lbl: Path, w: int, h: int) -> np.ndarray:
    rows = [r.split() for r in lbl.read_text().splitlines() if r.strip()] if lbl.exists() else []
    b = [[(float(cx) - float(bw) / 2) * w, (float(cy) - float(bh) / 2) * h, (float(cx) + float(bw) / 2) * w,
          (float(cy) + float(bh) / 2) * h] for c, cx, cy, bw, bh in rows if int(c) == BALL]
    return np.array(b, float).reshape(-1, 4)


def tiles(w: int, h: int, rows: int, cols: int, overlap: float):
    tw, th = int(np.ceil(w / (cols - (cols - 1) * overlap))), int(np.ceil(h / (rows - (rows - 1) * overlap)))
    for r in range(rows):
        for c in range(cols):
            x0 = min(int(round(c * tw * (1 - overlap))), w - tw)
            y0 = min(int(round(r * th * (1 - overlap))), h - th)
            yield x0, y0, x0 + tw, y0 + th


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--configs", nargs="+", default=["none", "2x2@960", "2x2@1280"])
    ap.add_argument("--overlap", type=float, default=0.15)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.weights, task="detect")
    imgs = sorted(Path(a.data_root, a.split, "images").glob("*.jpg"))
    res = {"weights": a.weights, "split": a.split, "images": len(imgs), "imgsz": a.imgsz, "overlap": a.overlap,
           "configs": {}}
    cache_full = {}
    for cfg in a.configs:
        preds, gts, t_extra = [], [], []
        for p in imgs:
            im = cv2.imread(str(p))
            h, w = im.shape[:2]
            gts.append(load_gt(Path(a.data_root, a.split, "labels", p.stem + ".txt"), w, h))
            if p not in cache_full:
                r = model.predict(im, imgsz=a.imgsz, conf=0.001, iou=0.6, device=a.device, verbose=False)[0]
                m = r.boxes.cls.cpu().numpy() == BALL
                cache_full[p] = (r.boxes.xyxy.cpu().numpy()[m], r.boxes.conf.cpu().numpy()[m])
            bx, sc = cache_full[p]
            if cfg != "none":
                grid, timgsz = cfg.split("@")
                rr, cc = map(int, grid.split("x"))
                t0 = time.perf_counter()
                extra_b, extra_s = [bx], [sc]
                for x0, y0, x1, y1 in tiles(w, h, rr, cc, a.overlap):
                    r = model.predict(im[y0:y1, x0:x1], imgsz=int(timgsz), conf=0.001, iou=0.6, device=a.device,
                                      verbose=False)[0]
                    m = r.boxes.cls.cpu().numpy() == BALL
                    extra_b.append(r.boxes.xyxy.cpu().numpy()[m] + [x0, y0, x0, y0])
                    extra_s.append(r.boxes.conf.cpu().numpy()[m])
                bx, sc = np.vstack(extra_b), np.concatenate(extra_s)
                k = nms(bx, sc, 0.3) if len(bx) else np.zeros(0, int)
                bx, sc = bx[k], sc[k]
                t_extra.append((time.perf_counter() - t0) * 1000)
            preds.append((bx, sc))
        ap50, rec = ap_at(preds, gts, 0.5)
        ap5095 = float(np.mean([ap_at(preds, gts, t)[0] for t in np.arange(0.5, 0.96, 0.05)]))
        res["configs"][cfg] = {"ball_AP50": round(ap50, 4), "ball_AP50-95": round(ap5095, 4),
                               "ball_recall_max": round(rec, 4), "n_gt": int(sum(len(g) for g in gts)),
                               "extra_ms_mean": round(float(np.mean(t_extra)), 1) if t_extra else 0.0}
        print(cfg, res["configs"][cfg], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
