"""Pitch keypoint model evaluation on the held-out test split.

1. Ultralytics pose metrics (box + OKS keypoint mAP) via model.val(split='test').
2. Homography reprojection error (metres): for each test image, fit H from the *predicted* keypoints
   (points inside the image with conf >= thr, RANSAC 1 m) and map the *ground-truth* visible keypoints
   to the pitch; error = distance to
   their model coordinates. Also reported: the same with H fitted on the GT keypoints themselves (a lower bound
   that measures how well the 120 x 70 m model + labels agree).

usage: python3 scripts/eval_pitch.py \
  --weights best.pt --data /data/pitch/data/pitch.yaml --out results/raw/pitch_eval_test.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pitchvision.pitch_keypoints import fit_homography, pitch_vertices


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--thrs", type=float, nargs="+", default=[0.5], help="keypoint confidence thresholds")
    ap.add_argument("--ransac", type=float, nargs="+", default=[1.0], help="RANSAC thresholds in m (0 = LSQ)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import yaml
    from ultralytics import YOLO

    model = YOLO(a.weights, task="pose")
    m = model.val(data=a.data, split="val" if a.split == "valid" else "test", imgsz=a.imgsz, batch=1, device=0,
                  plots=False, verbose=False,
                  project="/tmp/pv_val", name="pose", exist_ok=True)
    res = {"weights": a.weights, "imgsz": a.imgsz, "split": a.split,
           "box_mAP50": round(float(m.box.map50), 4), "box_mAP50-95": round(float(m.box.map), 4),
           "pose_mAP50": round(float(m.pose.map50), 4), "pose_mAP50-95": round(float(m.pose.map), 4)}

    d = yaml.safe_load(Path(a.data).read_text())
    root = Path(d["path"]) / d["val" if a.split == "valid" else "test"]
    V = pitch_vertices()
    preds, gts = [], []
    for img in sorted(root.glob("*.jpg")):
        lab = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        vals = np.array(lab.read_text().split()[5:], float).reshape(-1, 3)
        r = model.predict(im, imgsz=a.imgsz, device=0, verbose=False)[0]
        kp = None
        if r.keypoints is not None and len(r.keypoints):
            i = int(r.boxes.conf.argmax())
            kp = (r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy())
        preds.append((img.name, (w, h), kp))
        gts.append((vals[:, :2] * [w, h], vals[:, 2] > 0))

    def stats(e):
        e = np.array(e)
        return {"mean": round(float(e.mean()), 3), "median": round(float(np.median(e)), 3),
                "p95": round(float(np.percentile(e, 95)), 3), "n_points": int(len(e))}

    err_gt = []
    for gxy, gvis in gts:
        Hg, _ = fit_homography(gxy, gvis.astype(float), 0.5)
        if Hg is not None:
            err_gt.extend(np.linalg.norm(cv2.perspectiveTransform(gxy[gvis].reshape(-1, 1, 2), Hg)[:, 0]
                                         - V[gvis], axis=1).tolist())
    res["homography"] = {"images": len(gts), "gt_H_fit_err_m": stats(err_gt), "by_threshold": {}}
    per_img = []
    for thr, rs in [(t, r) for t in a.thrs for r in a.ransac]:
        err, img_med, n_fail = [], [], 0
        for (name, (w, h), kp), (gxy, gvis) in zip(preds, gts, strict=True):
            Hp = None
            if kp is not None:
                xy, c = kp
                inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
                Hp, _ = fit_homography(xy, np.where(inside, c, 0.0), thr, rs)
            if Hp is None:
                n_fail += 1
                continue
            e = np.linalg.norm(cv2.perspectiveTransform(gxy[gvis].reshape(-1, 1, 2), Hp)[:, 0] - V[gvis], axis=1)
            err.extend(e.tolist())
            img_med.append(float(np.median(e)))
            if (thr, rs) == (a.thrs[0], a.ransac[0]):
                per_img.append({"image": name, "median_m": round(float(np.median(e)), 3), "n_kp": int(gvis.sum())})
        res["homography"]["by_threshold"][f"conf{thr}_ransac{rs}"] = {
            "images_without_H": n_fail, "pred_H_err_m": stats(err) if err else None,
            "image_median_err_m_median": round(float(np.median(img_med)), 3) if img_med else None,
            "images_median_err_below_2m": int(sum(m < 2 for m in img_med))}
    res["per_image"] = per_img
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "per_image"}, indent=1))


if __name__ == "__main__":
    main()
