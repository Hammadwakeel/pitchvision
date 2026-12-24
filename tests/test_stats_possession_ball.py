import numpy as np
import pytest

from pitchvision.ball import BallTracker, interpolate_gaps
from pitchvision.possession import PossessionTracker
from pitchvision.stats import StatsAccumulator, moving_average, trajectory_stats

# ---------- possession ----------


def test_possession_first_touch_and_hysteresis():
    p = PossessionTracker(max_dist=2.0, hysteresis_frames=3)
    a = (1, 0, (10.0, 10.0))
    b = (2, 1, (20.0, 10.0))
    assert p.update((10.5, 10.0), [a, b]) == (0, 1)  # first owner taken immediately
    # ball reaches team 1 for 2 frames: not enough to switch
    assert p.update((19.5, 10.0), [a, b])[0] == 0
    assert p.update((19.5, 10.0), [a, b])[0] == 0
    assert p.update((19.5, 10.0), [a, b]) == (1, 2)  # third consecutive frame switches
    assert p.frames == {0: 3, 1: 1}


def test_possession_flicker_does_not_switch():
    p = PossessionTracker(max_dist=2.0, hysteresis_frames=3)
    a, b = (1, 0, (0.0, 0.0)), (2, 1, (3.0, 0.0))
    p.update((0.0, 0.0), [a, b])
    for _ in range(10):  # alternating nearest player
        p.update((2.5, 0.0), [a, b])
        p.update((0.5, 0.0), [a, b])
    assert p.team == 0 and p.frames[1] == 0


def test_possession_loose_ball_and_missing_ball():
    p = PossessionTracker(max_dist=1.0, hysteresis_frames=2)
    a = (1, 0, (0.0, 0.0))
    p.update((0.2, 0.0), [a])
    p.update((30.0, 30.0), [a])  # loose: owner kept, counted contested
    p.update(None, [a])
    assert p.team == 0 and p.contested == 1 and p.no_ball == 1
    assert p.share() == {0: 1.0, 1: 0.0}


def test_possession_ignores_unknown_team():
    p = PossessionTracker(max_dist=5.0)
    assert p.update((0.0, 0.0), [(9, -1, (0.0, 0.0))]) == (None, None)

# ---------- distance / speed ----------


def test_constant_speed_distance():
    fps, v = 25.0, 5.0  # 5 m/s for 4 s
    f = np.arange(100)
    xy = np.column_stack([f * v / fps, np.full(100, 30.0)])
    s = trajectory_stats(f, xy, fps, smooth_window=5)
    assert s.distance_m == pytest.approx(v * 99 / fps, rel=0.02)
    assert s.max_speed_mps == pytest.approx(v, rel=0.02)
    assert s.mean_speed_mps == pytest.approx(v, rel=0.02)


def test_teleport_steps_are_rejected():
    fps = 25.0
    f = np.arange(50)
    xy = np.column_stack([f * 0.1, np.zeros(50)])
    xy[25:] += 30.0  # 30 m jump (ID switch)
    s = trajectory_stats(f, xy, fps, smooth_window=1, max_speed_mps=11)
    assert s.distance_m == pytest.approx(0.1 * 48, rel=1e-6)
    assert s.rejected_steps == 1


def test_noise_smoothing_reduces_distance_inflation():
    rng = np.random.default_rng(0)
    f = np.arange(250)
    xy = np.column_stack([np.full(250, 50.0), np.full(250, 30.0)]) + rng.normal(0, 0.2, (250, 2))
    raw = trajectory_stats(f, xy, 25.0, smooth_window=1).distance_m
    smooth = trajectory_stats(f, xy, 25.0, smooth_window=9).distance_m
    assert smooth < 0.35 * raw


def test_moving_average_preserves_length():
    xy = np.random.default_rng(1).random((11, 2))
    assert moving_average(xy, 5).shape == (11, 2)


def test_accumulator_summary_majority_team():
    acc = StatsAccumulator(fps=25.0, smooth_window=1)
    for i in range(30):
        acc.add(i, 4, 1 if i != 3 else 0, (i * 0.2, 10.0))
    acc.add(0, 5, 0, (0, 0))  # too short, filtered
    out = acc.summary(min_frames=15)
    assert len(out) == 1 and out[0]["team"] == 1 and out[0]["distance_m"] == pytest.approx(5.8, abs=0.05)

# ---------- ball ----------


def test_interpolate_short_gaps_only():
    pos = [(0.0, 0.0), None, None, (3.0, 3.0), None, None, None, None, (8.0, 0.0), None]
    out = interpolate_gaps(pos, max_gap=3)
    assert out[1] == pytest.approx((1.0, 1.0)) and out[2] == pytest.approx((2.0, 2.0))
    assert out[4:8] == [None] * 4  # gap of 4 > max_gap
    assert out[9] is None  # trailing gap: not bounded


def test_ball_tracker_gates_false_positive_and_predicts():
    bt = BallTracker(max_gap=5, max_jump_px=30)
    bt.update(np.array([[100, 100, 0.9]]))
    bt.update(np.array([[110, 100, 0.9]]))
    # a far, more confident false positive vs. the plausible continuation
    s = bt.update(np.array([[600, 400, 0.95], [121, 100, 0.4]]))
    assert s.xy == pytest.approx((121, 100)) and not s.predicted
    s = bt.update(np.zeros((0, 3)))
    assert s.predicted and s.xy[0] > 121
    for _ in range(6):
        s = bt.update(np.zeros((0, 3)))
    assert s.xy is None  # lost after max_gap


def test_nms_xyxy():
    from pitchvision.detector import nms_xyxy

    b = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    s = np.array([0.9, 0.8, 0.7], np.float32)
    assert nms_xyxy(b, s, 0.3).tolist() == [0, 2]
