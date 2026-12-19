import cv2
import numpy as np
import pytest

from pitchvision.teams import UNKNOWN, TeamClassifier, goalkeeper_team, jersey_feature, kmeans, torso_crop

GREEN = (40, 140, 40)


def player_crop(jersey_bgr, rng, h=60, w=30, noise=12):
    """Synthetic player box: jersey colour on the torso, green pitch around it, some noise."""
    img = np.full((h, w, 3), GREEN, np.uint8)
    img[int(0.1 * h):int(0.55 * h), int(0.15 * w):int(0.85 * w)] = jersey_bgr
    img[int(0.55 * h):, int(0.3 * w):int(0.7 * w)] = (30, 30, 30)  # shorts/legs
    img = np.clip(img.astype(int) + rng.integers(-noise, noise + 1, img.shape), 0, 255).astype(np.uint8)
    return img


def feats_for(color, n, rng):
    out = []
    for _ in range(n):
        crop = player_crop(color, rng)
        out.append(jersey_feature(torso_crop(crop, (0, 0, crop.shape[1], crop.shape[0]))))
    return out


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_green_only_crop_has_no_feature():
    crop = np.full((20, 10, 3), GREEN, np.uint8)
    assert jersey_feature(crop) is None


def test_red_hue_wraparound_is_one_cluster(rng):
    # OpenCV hue for red sits at both ends (0 and ~179); the circular encoding must keep them together
    red_a = cv2.cvtColor(np.uint8([[[2, 220, 200]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    red_b = cv2.cvtColor(np.uint8([[[177, 220, 200]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    fa = feats_for(red_a, 1, rng)[0]
    fb = feats_for(red_b, 1, rng)[0]
    white = feats_for((245, 245, 245), 1, rng)[0]
    assert np.linalg.norm(fa - fb) < 0.5 < 1.2 < np.linalg.norm(fa - white)  # chroma weighted 2x


def test_two_teams_separate_and_referee_is_outlier(rng):
    white = feats_for((245, 245, 245), 30, rng)
    blue = feats_for((200, 60, 20), 30, rng)
    tc = TeamClassifier(min_samples=40, outlier_ratio=0.6)
    tc.add_samples(white + blue)
    assert tc.maybe_fit()
    labels_w = {tc.predict_feature(f) for f in feats_for((245, 245, 245), 10, rng)}
    labels_b = {tc.predict_feature(f) for f in feats_for((200, 60, 20), 10, rng)}
    assert labels_w == {0}  # team 0 = brighter kit by construction
    assert labels_b == {1}
    referee = feats_for((0, 230, 255), 5, rng)  # bright yellow
    assert {tc.predict_feature(f) for f in referee} == {UNKNOWN}


def test_fit_is_robust_to_a_few_referee_samples(rng):
    samples = feats_for((245, 245, 245), 25, rng) + feats_for((30, 30, 200), 25, rng) + \
        feats_for((0, 230, 255), 3, rng)
    tc = TeamClassifier(min_samples=10)
    tc.fit(samples)
    white_c, red_c = tc.centroids
    assert white_c[2] > 0.42 and np.hypot(*white_c[:2]) < 0.2  # bright (V weighted 0.5), unsaturated
    assert np.hypot(*red_c[:2]) > 1.2  # saturated red (chroma weighted 2x)


def test_three_clusters_isolate_goalkeeper_kit(rng):
    gk = feats_for((200, 120, 0), 8, rng)  # 8 goalkeeper/referee crops in blue
    samples = feats_for((245, 245, 245), 30, rng) + feats_for((30, 30, 200), 30, rng) + gk
    tc = TeamClassifier()
    tc.fit(samples)
    assert tc.other is not None
    assert {tc.predict_feature(f) for f in feats_for((200, 120, 0), 4, rng)} == {UNKNOWN}
    assert {tc.predict_feature(f) for f in feats_for((245, 245, 245), 4, rng)} == {0}
    assert {tc.predict_feature(f) for f in feats_for((30, 30, 200), 4, rng)} == {1}


def test_track_voting_removes_flicker(rng):
    tc = TeamClassifier(min_samples=10, vote_window=10)
    tc.fit(feats_for((245, 245, 245), 20, rng) + feats_for((200, 60, 20), 20, rng))
    white, blue = feats_for((245, 245, 245), 1, rng)[0], feats_for((200, 60, 20), 1, rng)[0]
    for _ in range(6):
        tc.assign(7, white)
    assert tc.assign(7, blue) == 0  # one bad frame does not flip the track
    assert tc.assign(8, None) == UNKNOWN


def test_kmeans_deterministic():
    X = np.vstack([np.zeros((10, 3)), np.ones((10, 3))])
    c1, l1 = kmeans(X, 2, seed=3)
    c2, l2 = kmeans(X, 2, seed=3)
    np.testing.assert_array_equal(l1, l2)
    assert len(set(l1[:10])) == 1 and len(set(l1[10:])) == 1 and l1[0] != l1[-1]


def test_goalkeeper_team_by_side():
    assert goalkeeper_team(3.0, {0: 30.0, 1: 70.0}) == 0
    assert goalkeeper_team(101.0, {0: 30.0, 1: 70.0}) == 1
    assert goalkeeper_team(50.0, {0: 30.0}) == UNKNOWN


def test_feature_to_bgr_round_trip(rng):
    from pitchvision.teams import feature_to_bgr

    red = feats_for((30, 30, 220), 1, rng)[0]
    b, g, r = feature_to_bgr(red)
    assert r > 150 and g < 90 and b < 90
    white = feature_to_bgr(feats_for((245, 245, 245), 1, rng)[0])
    assert min(white) > 200


def test_striped_kit_separates_from_white_black_kit(rng):
    """Red/white stripes vs white with black: both mostly white, the mean chroma must still split them."""
    def striped(n):
        out = []
        for _ in range(n):
            crop = player_crop((245, 245, 245), rng)
            crop[:, ::4][:, : crop.shape[1] // 4] = (30, 30, 220)  # vertical red stripes
            crop[:, 1::4][:, : crop.shape[1] // 4] = (30, 30, 220)
            out.append(jersey_feature(torso_crop(crop, (0, 0, crop.shape[1], crop.shape[0]))))
        return out

    def white_black(n):
        out = []
        for _ in range(n):
            crop = player_crop((245, 245, 245), rng)
            crop[:, :8] = (20, 20, 20)  # black sleeve side
            out.append(jersey_feature(torso_crop(crop, (0, 0, crop.shape[1], crop.shape[0]))))
        return out

    tc = TeamClassifier(min_samples=10)
    tc.fit(striped(20) + white_black(20))
    a = {tc.predict_feature(f) for f in striped(8)}
    b = {tc.predict_feature(f) for f in white_black(8)}
    assert len(a) == 1 and len(b) == 1 and a != b
