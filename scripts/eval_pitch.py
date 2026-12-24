"""Pitch keypoint model evaluation on the held-out test split.

1. Ultralytics pose metrics (box + OKS keypoint mAP) via model.val(split='test').
2. Homography reprojection error (metres): for each test image, fit H from the *predicted* keypoints
   (conf >= 0.5, RANSAC 1 m) and map the *ground-truth* visible keypoints to the pitch; error = distance to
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
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import yaml
    from ultralytics import YOLO

    model = YOLO(a.weights, task="pose")
    m = model.val(data=a.data, split="test", imgsz=a.imgsz, batch=1, device=0, plots=False, verbose=False,
                  project="/tmp/pv_val", name="pose", exist_ok=True)
    res = {"weights": a.weights, "imgsz": a.imgsz,
           "box_mAP50": round(float(m.box.map50), 4), "box_mAP50-95": round(float(m.box.map), 4),
           "pose_mAP50": round(float(m.pose.map50), 4), "pose_mAP50-95": round(float(m.pose.map), 4)}

    d = yaml.safe_load(Path(a.data).read_text())
    root = Path(d["path"]) / d["test"]
    V = pitch_vertices()
    err_pred, err_gt, n_fail, per_img = [], [], 0, []
    for img in sorted(root.glob("*.jpg")):
        lab = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        vals = np.array(lab.read_text().split()[5:], float).reshape(-1, 3)
        gxy, gvis = vals[:, :2] * [w, h], vals[:, 2] > 0
        r = model.predict(im, imgsz=a.imgsz, device=0, verbose=False)[0]
        Hp = None
        if r.keypoints is not None and len(r.keypoints):
            i = int(r.boxes.conf.argmax())
            Hp, _ = fit_homography(r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy(), 0.5)
        Hg, _ = fit_homography(gxy, gvis.astype(float), 0.5)
        pts = gxy[gvis].reshape(-1, 1, 2)
        if Hg is not None:
            err_gt.extend(np.linalg.norm(cv2.perspectiveTransform(pts, Hg)[:, 0] - V[gvis], axis=1).tolist())
        if Hp is None:
            n_fail += 1
            per_img.append({"image": img.name, "ok": False})
            continue
        e = np.linalg.norm(cv2.perspectiveTransform(pts, Hp)[:, 0] - V[gvis], axis=1)
        err_pred.extend(e.tolist())
        per_img.append({"image": img.name, "ok": True, "mean_m": round(float(e.mean()), 3), "n_kp": int(gvis.sum())})
    ep, eg = np.array(err_pred), np.array(err_gt)
    res["homography"] = {
        "images": len(per_img), "images_without_H": n_fail,
        "pred_H_err_m": {"mean": round(float(ep.mean()), 3), "median": round(float(np.median(ep)), 3),
                         "p95": round(float(np.percentile(ep, 95)), 3), "n_points": int(len(ep))},
        "gt_H_fit_err_m": {"mean": round(float(eg.mean()), 3), "median": round(float(np.median(eg)), 3),
                           "p95": round(float(np.percentile(eg, 95)), 3), "n_points": int(len(eg))},
    }
    res["per_image"] = per_img
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "per_image"}, indent=1))


if __name__ == "__main__":
    main()
