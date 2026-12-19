"""Assemble media/demo.mp4 (H.264) and media/demo.gif from annotated Jetson segment outputs.

Each segment is the unmodified `annotated.mp4` written by `pitchvision run` on the Jetson; this script only
adds a one-line source caption, concatenates, scales and re-encodes (no analytics are re-run here).

usage: python scripts/make_demo.py --segments out/demo_a/annotated.mp4 out/demo_b/annotated.mp4 \
          --captions "Pexels 29852962" "Pexels 29852984" --out media/demo.mp4 --gif media/demo.gif
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--segments", nargs="+", required=True)
    ap.add_argument("--captions", nargs="+", required=True)
    ap.add_argument("--out", default="media/demo.mp4")
    ap.add_argument("--gif", default="media/demo.gif")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--crf", type=int, default=27)
    ap.add_argument("--gif-start", type=float, default=2.0)
    ap.add_argument("--gif-seconds", type=float, default=8.0)
    ap.add_argument("--gif-width", type=int, default=560)
    a = ap.parse_args()
    if len(a.segments) != len(a.captions):
        ap.error("one caption per segment")

    ff = ffmpeg_exe()
    tmp = Path(tempfile.mkdtemp(prefix="pv_demo_"))
    raw = tmp / "concat.avi"
    writer = None
    fps = None
    for seg, cap_text in zip(a.segments, a.captions, strict=True):
        cap = cv2.VideoCapture(seg)
        fps = fps or cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, f = cap.read()
            if not ok:
                break
            h, w = f.shape[:2]
            s = a.width / w
            f = cv2.resize(f, (a.width, int(round(h * s / 2) * 2)), interpolation=cv2.INTER_AREA)
            H = f.shape[0]
            cv2.rectangle(f, (0, H - 28), (a.width, H), (0, 0, 0), -1)
            cv2.putText(f, cap_text, (10, H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            if writer is None:
                writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), fps, (f.shape[1], H))
            writer.write(f)
        cap.release()
    writer.release()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ff, "-loglevel", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-preset", "slow", "-crf",
                    str(a.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", a.out], check=True)
    pal = tmp / "pal.png"
    vf = f"fps=10,scale={a.gif_width}:-1:flags=lanczos"
    subprocess.run([ff, "-loglevel", "error", "-y", "-ss", str(a.gif_start), "-t", str(a.gif_seconds), "-i", a.out,
                    "-vf", vf + ",palettegen=max_colors=128", str(pal)], check=True)
    subprocess.run([ff, "-loglevel", "error", "-y", "-ss", str(a.gif_start), "-t", str(a.gif_seconds), "-i", a.out,
                    "-i", str(pal), "-lavfi", vf + "[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4", a.gif],
                   check=True)
    for p in (a.out, a.gif):
        print(p, round(Path(p).stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
