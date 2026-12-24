import cv2
import numpy as np
import pytest
import yaml

from pitchvision.homography import CameraMotion, PitchHomography, project
from pitchvision.minimap import Heatmap, PitchCanvas

PITCH = [[0, 0], [105, 0], [105, 68], [0, 68]]


def _synthetic_view():
    """A perspective view: far touchline shorter than the near one."""
    img = [[400, 200], [1520, 200], [1900, 1000], [20, 1000]]
    return PitchHomography(img, PITCH)


def test_keypoints_map_exactly():
    h = _synthetic_view()
    np.testing.assert_allclose(h.image_to_pitch(h.image_pts), PITCH, atol=1e-6)
    assert h.reprojection_error_m()["rms_m"] < 1e-6


def test_round_trip_and_centre_spot():
    h = _synthetic_view()
    pts = np.array([[52.5, 34.0], [11.0, 34.0], [94.0, 10.0]])
    np.testing.assert_allclose(h.image_to_pitch(h.pitch_to_image(pts)), pts, atol=1e-6)
    # perspective: the pitch centre is above the image midpoint of the trapezoid (further away)
    centre_img = h.pitch_to_image([[52.5, 34.0]])[0]
    assert 200 < centre_img[1] < 600


def test_inside_pitch():
    h = _synthetic_view()
    assert h.inside_pitch(np.array([[50, 30], [-10, 30], [110, 70]]), margin_m=3).tolist() == [True, False, False]


def test_from_yaml_and_overdetermined(tmp_path):
    h0 = _synthetic_view()
    extra = [[52.5, 0], [52.5, 68], [52.5, 34]]
    img_extra = h0.pitch_to_image(extra).tolist()
    pts = [{"image": i, "pitch": p} for i, p in zip(h0.image_pts.tolist() + img_extra, PITCH + extra, strict=True)]
    f = tmp_path / "kp.yaml"
    f.write_text(yaml.safe_dump({"points": pts}))
    h = PitchHomography.from_yaml(f)
    assert h.reprojection_error_m()["n_points"] == 7
    assert h.reprojection_error_m()["max_m"] < 1e-3


def test_needs_four_points():
    with pytest.raises(ValueError):
        PitchHomography([[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 0], [1, 1]])


def test_camera_motion_recovers_translation():
    rng = np.random.default_rng(0)
    base = (rng.random((540, 960)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 2)
    f0 = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    M = np.float32([[1, 0, -12], [0, 1, 0]])  # scene moves 12 px left (camera pans right)
    f1 = cv2.warpAffine(f0, M, (960, 540), borderMode=cv2.BORDER_REFLECT)
    cm = CameraMotion(flow_width=960)
    cm.update(f0)
    R = cm.update(f1)
    # a point in frame 1 maps back to +12 px in the reference frame
    p = project(R, [[400, 300]])[0]
    np.testing.assert_allclose(p, [412, 300], atol=0.5)


def test_canvas_mapping_and_render():
    c = PitchCanvas(105, 68, px_per_m=4, margin_m=2)
    assert c.size == (int(109 * 4), int(72 * 4))
    np.testing.assert_array_equal(c.to_px([[0, 0], [105, 68]]), [[8, 8], [428, 280]])
    img = c.render([(1, (52.5, 34.0), (255, 0, 0))], ball_xy_m=(60, 30))
    assert img.shape == (c.size[1], c.size[0], 3)
    x, y = c.to_px([[52.5, 34.0]])[0]
    assert tuple(img[y, x]) == (255, 0, 0)


def test_heatmap_peak_location():
    hm = Heatmap(105, 68, cell_m=1.0, sigma_cells=1.0)
    hm.add([[20.4, 10.6]] * 50 + [[80.0, 50.0]] * 5)
    d = hm.density()
    assert d.max() == pytest.approx(1.0)
    assert np.unravel_index(d.argmax(), d.shape) == (10, 20)
    hm.add([[-5, 10], [200, 10]])  # outside: ignored
    assert hm.grid.sum() == 55


def test_pitch_vertices_symmetry_and_flip_idx():
    from pitchvision.pitch_keypoints import L, W, fit_homography, pitch_vertices

    v = pitch_vertices()
    assert v.shape == (32, 2)
    flip = [24, 25, 26, 27, 28, 29, 22, 23, 21, 17, 18, 19, 20, 13, 14, 15, 16, 9, 10, 11, 12, 8, 6, 7,
            0, 1, 2, 3, 4, 5, 31, 30]  # dataset flip_idx (left-right mirror)
    mirrored = np.column_stack([L - v[:, 0], v[:, 1]])
    np.testing.assert_allclose(mirrored[flip], v, atol=1e-9)
    assert v[:, 1].max() == W
    # homography from projected keypoints recovers the model, low-confidence points ignored
    H_true = np.array([[8.0, 1.5, 100], [0.2, 6.0, 80], [0.0005, 0.002, 1]])
    img = cv2.perspectiveTransform(v.reshape(-1, 1, 2), np.linalg.inv(H_true))[:, 0]
    conf = np.ones(32)
    conf[:20] = 0.1
    img[0] += 500  # corrupted but low-confidence
    H, n = fit_homography(img, conf)
    assert n >= 10
    np.testing.assert_allclose(cv2.perspectiveTransform(img[20:].reshape(-1, 1, 2), H)[:, 0], v[20:], atol=1e-3)
