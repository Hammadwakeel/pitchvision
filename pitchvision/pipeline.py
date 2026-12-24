"""End-to-end analytics pipeline: source -> detector -> ByteTrack -> teams / ball / homography -> stats -> outputs."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import BALL, CLASS_NAMES, GOALKEEPER, PLAYER, REFEREE
from .annotate import draw_ball, draw_pitch_overlay, draw_tracks, hud, inset, team_color
from .ball import BallTracker, interpolate_gaps
from .detector import Detections
from .export import BALL_FIELDS, TRACK_FIELDS, write_csv, write_json
from .homography import CameraMotion, PitchHomography, project
from .minimap import Heatmap, PitchCanvas, marking_polylines
from .possession import PossessionTracker
from .source import VideoSource
from .stats import StatsAccumulator
from .teams import UNKNOWN, TeamClassifier, goalkeeper_team, jersey_feature, torso_crop

log = logging.getLogger(__name__)


def _pct(a, q) -> float | None:
    return float(np.percentile(a, q)) if len(a) else None


def _resolve(path: str | None, cfg: dict) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_absolute() and not p.exists() and cfg.get("_config_dir"):
        cand = Path(cfg["_config_dir"]) / p
        if cand.exists():
            return str(cand)
    return str(p)


class Pipeline:
    def __init__(self, cfg: dict, detector=None, tracker=None):
        self.cfg = cfg
        self._detector = detector
        self._tracker = tracker

    def _make_detector(self):
        if self._detector is not None:
            return self._detector
        from .detector import Detector

        d = self.cfg["detector"]
        return Detector(_resolve(d["weights"], self.cfg), d["imgsz"], d["conf"], d["ball_conf"], d["iou"],
                        d["device"], d["half"], d.get("ball_tiles"), d.get("ball_tile_overlap", 0.15))

    def _make_tracker(self, fps: float):
        if self._tracker is not None:
            return self._tracker
        from .tracking import PersonTracker

        return PersonTracker(fps, **self.cfg["tracker"])

    def run(self) -> dict[str, Any]:
        cfg = self.cfg
        out_dir = Path(cfg["output"]["dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        src = VideoSource(_resolve(cfg["source"], cfg), cfg.get("start_s", 0.0), cfg.get("max_frames"))
        fps = src.fps
        detector = self._make_detector()
        tracker = self._make_tracker(fps)
        engine = getattr(detector, "engine_name", "detector")

        pc = cfg["pitch"]
        homog = None
        kp = _resolve(pc.get("keypoints"), cfg)
        if kp:
            homog = PitchHomography.from_yaml(kp, pc["length_m"], pc["width_m"])
            log.info("homography keypoint fit error: %s", homog.reprojection_error_m())
        cam = CameraMotion(pc.get("flow_width", 640)) if (homog is not None and pc.get("camera_motion")) else None
        H_ref = homog
        n_recal = 0
        if homog is not None:
            m = float(pc.get("flow_roi_margin_m", 1.0))
            x0, y0, x1, y1 = pc.get("flow_roi_rect_m") or (-m, -m, homog.length_m + m, homog.width_m + m)
            pitch_poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        L, W = (homog.length_m, homog.width_m) if homog else (pc["length_m"], pc["width_m"])
        canvas = PitchCanvas(L, W, px_per_m=6.0 * 105.0 / max(L, 1.0), markings=homog.markings if homog else None)

        tc = cfg["teams"]
        teams = TeamClassifier(tc["min_samples"], tc["outlier_ratio"], tc["vote_window"])
        auto_colors = tc["colors_bgr"] == "auto"
        colors = [[255, 120, 0], [0, 0, 255]] if auto_colors else tc["colors_bgr"]
        bc = cfg["ball"]
        ball_tr = BallTracker(bc["max_gap"], bc["max_jump_px"])
        poss_cfg = cfg["possession"]
        poss = PossessionTracker(poss_cfg["max_dist_m"] if homog else poss_cfg["max_dist_px"],
                                 poss_cfg["hysteresis_frames"])
        mc = cfg["metrics"]
        stats = StatsAccumulator(fps, mc["smooth_window"], mc["max_speed_mps"])
        hc = cfg["heatmap"]
        heat = {t: Heatmap(L, W, hc["cell_m"], hc["sigma_cells"]) for t in (0, 1)}

        oc = cfg["output"]
        boundary = np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], float)
        overlay_lines = [boundary] + marking_polylines(canvas.markings)
        writer = None
        if oc.get("video"):
            fourcc = cv2.VideoWriter_fourcc(*oc.get("codec", "mp4v"))
            writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), fourcc, oc.get("video_fps") or fps,
                                     (src.width, src.height))

        timing = defaultdict(list)
        track_rows: list[dict] = []
        ball_obs: list[tuple[float, float] | None] = []
        ball_pitch_H: list[np.ndarray | None] = []
        fps_ema = 0.0
        n = 0
        utc_start = datetime.now(timezone.utc).isoformat()
        t_start = time.perf_counter()
        t_prev = t_start
        for frame in src:
            t0 = time.perf_counter()
            det, det_ms = detector(frame)
            timing["detect_ms"].append(det_ms)

            t2 = time.perf_counter()
            persons = det.select(det.cls != BALL)
            balls = det.select(det.cls == BALL)
            H_t = None
            if homog is not None:
                if cam is not None:
                    roi = None
                    if pc.get("flow_roi", "pitch") == "pitch":
                        # pitch rectangle (+margin) projected with the previous frame's homography
                        roi = project(np.linalg.inv(H_ref.H @ cam.R), pitch_poly)
                        roi = roi if np.all(np.isfinite(roi)) else None
                    R = cam.update(frame, persons.xyxy, roi)
                else:
                    R = np.eye(3)
                if n in homog.keyframes:  # manual re-calibration: bounds camera-motion drift
                    H_ref = homog.keyframes[n]
                    if cam is not None:
                        cam.reset()
                    R = np.eye(3)
                    n_recal += 1
                H_t = H_ref.H @ R
                if pc.get("on_pitch_only", True) and len(persons):
                    # drop spectators / bench: foot point must project inside the pitch (+margin)
                    feet = np.column_stack([(persons.xyxy[:, 0] + persons.xyxy[:, 2]) / 2, persons.xyxy[:, 3]])
                    persons = persons.select(homog.inside_pitch(project(H_t, feet), pc.get("on_pitch_margin_m", 1.5)))
            camera_ms = (time.perf_counter() - t2) * 1000

            t1 = time.perf_counter()
            tracks = tracker.update(persons)
            timing["track_ms"].append((time.perf_counter() - t1) * 1000)

            t2 = time.perf_counter()
            # teams
            for t in tracks:
                t["cls_name"] = CLASS_NAMES[t["cls"]]
                x1, y1, x2, y2 = t["xyxy"]
                foot = np.array([[(x1 + x2) / 2, y2]])
                t["foot_px"] = (float(foot[0, 0]), float(foot[0, 1]))
                t["pitch"] = tuple(project(H_t, foot)[0]) if H_t is not None else None
                t["team"] = UNKNOWN
                if t["cls"] == PLAYER:
                    feat = jersey_feature(torso_crop(frame, t["xyxy"]))
                    if not teams.fitted:
                        teams.add_samples([feat])
                        if teams.maybe_fit() and auto_colors:
                            colors = teams.colors_bgr()
                    t["team"] = teams.assign(t["track_id"], feat)
            pos_of = (lambda t: t["pitch"][0]) if H_t is not None else (lambda t: t["foot_px"][0])
            team_x: dict[int, list[float]] = defaultdict(list)
            for t in tracks:
                if t["cls"] == PLAYER and t["team"] in (0, 1):
                    team_x[t["team"]].append(pos_of(t))
            mean_x = {k: float(np.mean(v)) for k, v in team_x.items() if v}
            for t in tracks:
                if t["cls"] == GOALKEEPER:
                    t["team"] = goalkeeper_team(pos_of(t), mean_x)
            # ball
            cand = np.column_stack([(balls.xyxy[:, 0] + balls.xyxy[:, 2]) / 2,
                                    (balls.xyxy[:, 1] + balls.xyxy[:, 3]) / 2, balls.conf]) if len(balls) \
                else np.zeros((0, 3))
            bs = ball_tr.update(cand)
            ball_obs.append(bs.xy if (bs.xy is not None and not bs.predicted) else None)
            ball_pitch_H.append(H_t)
            ball_m = tuple(project(H_t, [bs.xy])[0]) if (bs.xy is not None and H_t is not None) else None
            # possession
            field_players = [t for t in tracks if t["cls"] in (PLAYER, GOALKEEPER)]
            if H_t is not None:
                plist = [(t["track_id"], t["team"], t["pitch"]) for t in field_players]
                owner_team, owner_id = poss.update(ball_m, plist)
            else:
                plist = [(t["track_id"], t["team"], t["foot_px"]) for t in field_players]
                owner_team, owner_id = poss.update(bs.xy, plist)
            # stats + heatmaps + export rows
            for t in tracks:
                if H_t is not None and t["cls"] in (PLAYER, GOALKEEPER) and homog.inside_pitch(np.array(t["pitch"]))[0]:
                    stats.add(n, t["track_id"], t["team"], t["pitch"])
                    if t["team"] in (0, 1) and t["cls"] == PLAYER:
                        heat[t["team"]].add([t["pitch"]])
                if oc.get("csv"):
                    x1, y1, x2, y2 = t["xyxy"]
                    track_rows.append({"frame": n, "time_s": n / fps, "track_id": t["track_id"],
                                       "cls": t["cls_name"], "team": t["team"], "conf": t["conf"], "x1": x1,
                                       "y1": y1, "x2": x2, "y2": y2,
                                       "pitch_x_m": t["pitch"][0] if t["pitch"] else "",
                                       "pitch_y_m": t["pitch"][1] if t["pitch"] else ""})
            timing["analytics_ms"].append((time.perf_counter() - t2) * 1000 + camera_ms)

            t3 = time.perf_counter()
            if writer is not None:
                if oc.get("pitch_overlay") and H_t is not None:
                    draw_pitch_overlay(frame, np.linalg.inv(H_t), overlay_lines)
                draw_tracks(frame, tracks, colors)
                owner_box = next((t["xyxy"] for t in tracks if t["track_id"] == owner_id), None)
                draw_ball(frame, bs.xy, bs.predicted, owner_box)
                if oc.get("minimap") and H_t is not None:
                    dots = [(t["track_id"], t["pitch"],
                             (0, 220, 255) if t["cls"] == REFEREE else team_color(t["team"], colors))
                            for t in tracks if homog.inside_pitch(np.array(t["pitch"]), 6.0)[0]]
                    inset(frame, canvas.render(dots, ball_m, bs.predicted))
                hud(frame, fps_ema, poss.share(), colors, engine, owner_team)
                writer.write(frame)
            timing["render_ms"].append((time.perf_counter() - t3) * 1000)

            now = time.perf_counter()
            timing["frame_ms"].append((now - t0) * 1000)
            inst = 1.0 / max(now - t_prev, 1e-6)
            fps_ema = inst if n == 0 else 0.9 * fps_ema + 0.1 * inst
            t_prev = now
            n += 1
            if n % 100 == 0:
                log.info("frame %d  %.1f FPS  det %.1f ms", n, fps_ema, det_ms)
        wall = time.perf_counter() - t_start
        utc_end = datetime.now(timezone.utc).isoformat()
        src.close()
        if writer is not None:
            writer.release()

        # offline ball interpolation for the exports
        ball_rows = []
        filled = interpolate_gaps(ball_obs, bc["max_gap"])
        for i, (obs, fill) in enumerate(zip(ball_obs, filled, strict=True)):
            if fill is None:
                continue
            H_t = ball_pitch_H[i]
            pm = project(H_t, [fill])[0] if H_t is not None else (None, None)
            ball_rows.append({"frame": i, "time_s": i / fps, "x_px": fill[0], "y_px": fill[1],
                              "pitch_x_m": pm[0] if pm[0] is not None else "",
                              "pitch_y_m": pm[1] if pm[1] is not None else "",
                              "source": "detected" if obs is not None else "interpolated"})
        if oc.get("csv"):
            write_csv(out_dir / "tracks.csv", TRACK_FIELDS, track_rows)
            write_csv(out_dir / "ball.csv", BALL_FIELDS, ball_rows)
        heat_files = {}
        if oc.get("heatmaps") and homog is not None:
            for t in (0, 1):
                p = out_dir / f"heatmap_team{t}.png"
                cv2.imwrite(str(p), heat[t].render(canvas))
                heat_files[t] = p.name

        players = stats.summary()
        share = poss.share()
        summary = {
            "source": str(cfg["source"]), "engine": engine, "frames": n, "video_fps": fps,
            "resolution": [src.width, src.height],
            "throughput_fps": round(n / wall, 2) if wall > 0 else None,
            "utc_start": utc_start, "utc_end": utc_end, "video_written": writer is not None,
            "latency_ms": {k: {"mean": round(float(np.mean(v)), 2), "p50": round(_pct(v, 50), 2),
                               "p95": round(_pct(v, 95), 2)} for k, v in timing.items() if v},
            "ball": {"frames_detected": int(sum(o is not None for o in ball_obs)),
                     "frames_after_interpolation": len(ball_rows)},
            "possession": {"team0_pct": round(100 * share[0], 1), "team1_pct": round(100 * share[1], 1),
                           "frames_team0": poss.frames[0], "frames_team1": poss.frames[1],
                           "frames_contested": poss.contested, "frames_no_ball": poss.no_ball,
                           "units": "m" if homog else "px"},
            "teams": {"colors_hsv_feature": teams.centroids.round(3).tolist() if teams.fitted else None,
                      "colors_bgr": [list(c) for c in colors]},
            "team_totals": {
                str(t): {"players": sum(1 for p in players if p["team"] == t),
                         "distance_m": round(sum(p["distance_m"] for p in players if p["team"] == t), 1)}
                for t in (0, 1)},
            "players": players,
            "homography": homog.reprojection_error_m() if homog else None,
            "camera_motion": {"failures": cam.failures, "keyframe_recalibrations": n_recal} if cam else None,
            "heatmaps": heat_files,
        }
        write_json(out_dir / "summary.json", summary)
        log.info("done: %d frames, %.2f FPS end-to-end, possession %s", n, summary["throughput_fps"] or 0,
                 summary["possession"])
        return summary


__all__ = ["Pipeline", "Detections"]
