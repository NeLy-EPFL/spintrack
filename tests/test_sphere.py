import cv2
import numpy as np
import pytest

from spintrack.camera import PinholeCamera
from spintrack.geometry import normalize
from spintrack.sphere import (
    PREFILTER_SIGMA,
    ball_outline,
    fit_ball,
    source_mask,
    window_geometry,
)

CAM = PinholeCamera(640, 480, 45.0)
CENTER = normalize(np.array([0.12, -0.05, 1.0]))
HALF = 0.2


def test_fit_ball_recovers_synthetic_outline():
    rim = ball_outline(CAM, CENTER, HALF, n_points=9)
    rng = np.random.default_rng(3)
    rim_noisy = rim + rng.normal(scale=0.3, size=rim.shape)
    c, a = fit_ball(rim, CAM)
    assert np.arccos(np.clip(c @ CENTER, -1, 1)) < 1e-9 and abs(a - HALF) < 1e-9
    c, a = fit_ball(rim_noisy, CAM)
    assert (
        np.degrees(np.arccos(np.clip(c @ CENTER, -1, 1))) < 0.05
        and abs(a - HALF) < 1e-3
    )


@pytest.mark.parametrize("vfov", [2.4, 45.0, 120.0])
def test_rim_points_on_a_line_are_no_ball(vfov):
    """A cone through them is as wide as the sky: its window would fill the memory."""
    cam = PinholeCamera(640, 480, vfov)
    for rim in ([[200, 100], [300, 100], [400, 100]], [[300, 200]] * 3):
        with pytest.raises(ValueError, match="lie on a line or in one place"):
            fit_ball(rim, cam)


def test_source_mask_covers_ball_and_cuts_ignore_region():
    mask = source_mask(CAM, CENTER, HALF)
    x, y, _ = CAM.project(CENTER)
    assert mask[int(y), int(x)] == 255
    area = np.pi * (CAM.focal_px * np.tan(0.975 * HALF)) ** 2
    assert abs(mask.astype(bool).sum() / area - 1.0) < 0.05
    poly = [x - 20, y - 20, x + 20, y - 20, x + 20, y + 20, x - 20, y + 20]
    cut = source_mask(CAM, CENTER, HALF, [poly])
    assert cut[int(y), int(x)] == 0 and cut.sum() < mask.sum()


def test_window_geometry_is_consistent():
    mask = source_mask(CAM, CENTER, HALF)
    geom = window_geometry(CAM, CENTER, HALF, 60, mask)
    assert geom.mask.shape == (60, 60) and geom.n_valid > 0.6 * 60 * 60 * np.pi / 4
    assert np.allclose(np.linalg.norm(geom.surface, axis=1), 1.0, atol=1e-5)
    assert (geom.surface[:, 2] < 0).all()  # visible cap faces the camera
    # The window center (between the four central pixels) looks at the ball center.
    x, y, _ = CAM.project(CENTER)
    assert np.isclose(geom.map_x[29:31, 29:31].mean() + 0.5, x, atol=0.05)
    assert np.isclose(geom.map_y[29:31, 29:31].mean() + 0.5, y, atol=0.05)
    # Window frame +z is the ball direction in camera coordinates.
    assert np.allclose(geom.to_camera @ [0, 0, 1], CENTER)
    # Remapping a constant image yields that constant on the ball.
    img = np.full((480, 640), 200, np.uint8)
    win = geom.remap(img)
    assert (win[geom.mask] == 200).all()


def test_prefilter_matches_a_full_size_gaussian_at_high_decimation():
    # A big ball seen through a small window, as on a long-lens rig, cut off by the
    # bottom of the frame: the pyramid's halvings, its crop and its edge must land the
    # blur where the full-size Gaussian would.
    cam = PinholeCamera(1600, 1008, 2.4)
    center, half = normalize(np.array([0.0, 0.01, 1.0])), np.radians(1.2)
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(1008 // 32, 1600 // 32)).astype(np.float32)
    texture = cv2.resize(noise, (1600, 1008), interpolation=cv2.INTER_CUBIC)
    image = np.clip(128 + 40 * texture, 0, 255).astype(np.uint8)
    for size, levels in ((60, 2), (32, 3)):
        g = window_geometry(cam, center, half, size, source_mask(cam, center, half))
        assert g.levels == levels
        sigma = PREFILTER_SIGMA * g.decimation
        ideal = cv2.remap(
            cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigma),
            g.map_x, g.map_y, cv2.INTER_LINEAR,
        )  # fmt: skip
        got = g.remap(image).astype(np.float32)
        err = np.sqrt(np.mean((got - ideal)[g.mask] ** 2)) / ideal[g.mask].std()
        assert err < 0.05, (size, err)
