"""End-to-end smoke test on CPU with a synthetic video, a scripted detector and an identity tracker."""

import json

import cv2
import numpy as np
import pytest
import yaml

from pitchvision.cli import _parse_set
from pitchvision.config import load_config
from pitchvision.detector import Detections
from pitchvision.pipeline import Pipeline

W, H, N = 640, 360, 60
TEAM_BGR = [(245, 245, 245), (200, 60, 20)]


def _boxes(i):
    """6 players (3 per team) moving right at 2 px/frame, one ball next to player 0."""
    out = []
    for k in range(6):
        x = 60 + 90 * k + 2 * i
        y = 160 + (k % 2) * 60
        out.append((x, y, x + 20, y + 44, k % 2))
    return out


def _frame(i):
    img = np.full((H, W, 3), (40, 140, 40), np.uint8)
    for x in range(0, W, 80):  # static texture for camera-motion features
        cv2.line(img, (x, 0), (x, 40), (255, 255, 255), 2)
    for x1, y1, x2, y2, team in _boxes(i):
        cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 30), -1)
        cv2.rectangle(img, (x1 + 3, y1 + 4), (x2 - 3, y1 + 24), TEAM_BGR[team], -1)
    return img


class FakeDetector:
    engine_name = "fake"

    def __init__(self):
        self.i = 0

    def __call__(self, frame):
        bx = _boxes(self.i)
        xyxy = [b[:4] for b in bx]
        cls = [2] * len(bx)
        x1, y1, x2, y2, _ = bx[0]
        if self.i % 10 != 5:  # ball missing every 10th frame -> exercised by interpolation
            xyxy.append((x2 + 2, y2 - 6, x2 + 8, y2))
            cls.append(0)
        self.i += 1
        n = len(xyxy)
        return Detections(np.array(xyxy, np.float32), np.full(n, 0.9, np.float32), np.array(cls)), 1.0


class IdentityTracker:
    def update(self, det):
        return [{"xyxy": tuple(map(float, b)), "track_id": k + 1, "conf": float(c), "cls": int(cl)}
                for k, (b, c, cl) in enumerate(zip(det.xyxy, det.conf, det.cls, strict=True))]


@pytest.fixture
def run_dir(tmp_path):
    vid = tmp_path / "synthetic.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for i in range(N):
        vw.write(_frame(i))
    vw.release()
    kp = tmp_path / "kp.yaml"
    # map the image rectangle to a 64 x 36 m pitch region (10 px per metre)
    kp.write_text(yaml.safe_dump({"points": [
        {"image": [0, 0], "pitch": [20, 16]}, {"image": [640, 0], "pitch": [84, 16]},
        {"image": [640, 360], "pitch": [84, 52]}, {"image": [0, 360], "pitch": [20, 52]}]}))
    cfg = load_config(None, {
        "source": str(vid), "pitch": {"keypoints": str(kp), "camera_motion": True},
        "teams": {"min_samples": 12}, "possession": {"max_dist_m": 2.0, "hysteresis_frames": 3},
        "output": {"dir": str(tmp_path / "out"), "video": True}})
    summary = Pipeline(cfg, detector=FakeDetector(), tracker=IdentityTracker()).run()
    return tmp_path / "out", summary


def test_pipeline_outputs(run_dir):
    out, s = run_dir
    assert s["frames"] == N
    for f in ("annotated.mp4", "tracks.csv", "ball.csv", "summary.json", "heatmap_team0.png", "heatmap_team1.png"):
        assert (out / f).exists(), f
    assert json.loads((out / "summary.json").read_text())["frames"] == N
    # teams: 3 players each, team 0 = white kit (tracks 1, 3, 5)
    teams = {p["track_id"]: p["team"] for p in s["players"]}
    assert {teams[1], teams[3], teams[5]} == {0} and {teams[2], teams[4], teams[6]} == {1}
    # ball always next to player 1 (team 0)
    assert s["possession"]["team0_pct"] == 100.0
    # 2 px/frame at 10 px/m and 25 fps = 5 m/s = 18 km/h, over 59 frames ~ 11.8 m
    p1 = next(p for p in s["players"] if p["track_id"] == 1)
    assert p1["distance_m"] == pytest.approx(11.8, rel=0.1)
    assert p1["mean_speed_kmh"] == pytest.approx(18.0, rel=0.1)
    # 6 missing-ball frames, interior ones are interpolated
    assert s["ball"]["frames_detected"] == N - 6
    assert s["ball"]["frames_after_interpolation"] == N
    assert s["homography"]["rms_m"] < 1e-6


def test_api(run_dir):
    from fastapi.testclient import TestClient

    from pitchvision.api.server import create_app

    out, _ = run_dir
    c = TestClient(create_app(out))
    assert c.get("/api/health").json()["has_summary"] is True
    s = c.get("/api/summary").json()
    assert s["frames"] == N and "players" not in s
    assert len(c.get("/api/players", params={"team": 1}).json()) == 3
    assert c.get("/api/heatmap/0").headers["content-type"] == "image/png"
    assert c.get("/api/heatmap/5").status_code == 404
    assert "PitchVision" in c.get("/").text


def test_cli_set_overrides():
    assert _parse_set(["detector.imgsz=960", "output.dir=out/x", "pitch.camera_motion=false"]) == {
        "detector": {"imgsz": 960}, "output": {"dir": "out/x"}, "pitch": {"camera_motion": False}}


def test_spectators_outside_pitch_are_ignored(tmp_path):
    """A person standing outside the keypoint-defined pitch must not be tracked."""
    vid = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for i in range(5):
        vw.write(_frame(i))
    vw.release()
    kp = tmp_path / "kp.yaml"  # pitch covers only the left half of the image
    kp.write_text(yaml.safe_dump({"length_m": 32, "width_m": 36, "points": [
        {"image": [0, 0], "pitch": [0, 0]}, {"image": [320, 0], "pitch": [32, 0]},
        {"image": [320, 360], "pitch": [32, 36]}, {"image": [0, 360], "pitch": [0, 36]}]}))
    cfg = load_config(None, {"source": str(vid), "pitch": {"keypoints": str(kp), "camera_motion": False,
                                                            "on_pitch_margin_m": 0.5},
                             "output": {"dir": str(tmp_path / "o"), "video": False}})
    seen = []

    class Spy(IdentityTracker):
        def update(self, det):
            seen.append(det.xyxy.copy())
            return super().update(det)

    Pipeline(cfg, detector=FakeDetector(), tracker=Spy()).run()
    assert all(len(x) and (x[:, 0] + x[:, 2]).max() / 2 <= 320 + 5 for x in seen)
