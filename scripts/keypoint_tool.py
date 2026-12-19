"""Helpers for manual pitch keypoints.

grid:   save a reference frame with a labelled pixel grid (to read image coordinates of pitch landmarks)
check:  overlay the pitch model projected through the YAML homography on the reference frame, print the fit
        error; use it to verify the keypoints visually before a run

usage:
  python scripts/keypoint_tool.py grid  --video clip.mp4 --frame 0 --out ref_grid.jpg [--zoom x1,y1,x2,y2]
  python scripts/keypoint_tool.py check --video clip.mp4 --frame 0 --keypoints configs/kp.yaml --out check.jpg
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from pitchvision.homography import PitchHomography


def read_frame(video: str, idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    if not ok:
        raise SystemExit(f"cannot read frame {idx} of {video}")
    return f


def grid(img: np.ndarray, step: int) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h), (0, 255, 255) if x % (5 * step) == 0 else (0, 160, 160), 1)
        cv2.putText(out, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    for y in range(0, h, step):
        cv2.line(out, (0, y), (w, y), (255, 0, 255) if y % (5 * step) == 0 else (160, 0, 160), 1)
        cv2.putText(out, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
    return out


def pitch_lines(L: float, W: float) -> list[np.ndarray]:
    def rect(x0, y0, x1, y1):
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], float)

    lines = [rect(0, 0, L, W), np.array([[L / 2, 0], [L / 2, W]], float)]
    t = np.linspace(0, 2 * np.pi, 60)
    lines.append(np.column_stack([L / 2 + 9.15 * np.cos(t), W / 2 + 9.15 * np.sin(t)]))
    for x0, s in ((0, 1), (L, -1)):
        lines.append(rect(x0, W / 2 - 20.16, x0 + s * 16.5, W / 2 + 20.16))
        lines.append(rect(x0, W / 2 - 9.16, x0 + s * 5.5, W / 2 + 9.16))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["grid", "check"])
    ap.add_argument("--video", required=True)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=50)
    ap.add_argument("--zoom", default=None, help="crop x1,y1,x2,y2 (grid labels stay in full-frame pixels)")
    ap.add_argument("--keypoints")
    a = ap.parse_args()
    img = read_frame(a.video, a.frame)
    if a.cmd == "grid":
        g = grid(img, a.step)
        if a.zoom:
            x1, y1, x2, y2 = map(int, a.zoom.split(","))
            g = cv2.resize(g[y1:y2, x1:x2], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(a.out, g)
        return
    h = PitchHomography.from_yaml(a.keypoints)
    out = img.copy()
    for ln in pitch_lines(h.length_m, h.width_m):
        p = h.pitch_to_image(ln)
        cv2.polylines(out, [np.round(p).astype(np.int32)], False, (0, 0, 255), 2, cv2.LINE_AA)
    for ip in h.image_pts:
        cv2.circle(out, (int(ip[0]), int(ip[1])), 6, (0, 255, 255), 2)
    cv2.imwrite(a.out, out)
    print(json.dumps(h.reprojection_error_m()))


if __name__ == "__main__":
    main()
