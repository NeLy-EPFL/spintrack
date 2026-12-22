"""Ball geometry: fit the ball outline, mask it, and build the tracking window.

The tracking window is the view of a virtual fisheye camera pointed at the ball center.
Every window pixel that sees the ball gets a unit vector from the ball center to the
surface point it observes (`WindowGeometry.surface`, in the window frame); rotating the
ball rotates these vectors, which is what the solver estimates.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from spintrack.camera import Camera, EquidistantCamera, pixel_centers
from spintrack.geometry import normalize, rotation_between

# Anti-aliasing of the window remap, as the standard deviation of a Gaussian in units of
# the decimation (source pixels per window pixel): bilinear sampling at a decimation of
# several pixels aliases the surface texture. It is applied as `cv2.pyrDown` halvings
# and a Gaussian on the reduced image, which costs a fraction of the full-size Gaussian.
PREFILTER_SIGMA = 0.5
# The pyramid may contribute at most this share of the blur's variance; the Gaussian
# does the rest, so the blur stays close to a Gaussian.
PREFILTER_PYRAMID_SHARE = 0.25
# Below this decimation there is nothing to alias, so the filter is skipped.
PREFILTER_MIN_DECIMATION = 2.0

# Rim points this close to a line (their spread across it over that along it; 0.01 is
# an arc of 4 deg), or a ball this wide, describe no ball a camera can film. Tracking
# one anyway would size the anti-aliasing to an outline millions of pixels wide.
MIN_RIM_SPREAD = 0.01
MAX_BALL_HALF_ANGLE = np.radians(85.0)


def tangent_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors orthogonal to `axis` and to each other."""
    axis = normalize(axis)
    helper = (
        np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    )
    e1 = normalize(np.cross(axis, helper))
    e2 = np.cross(axis, e1)
    return e1, e2


def fit_ball(
    points_xy, camera: Camera, iterations: int = 20
) -> tuple[np.ndarray, float]:
    """Fit the ball outline: unit direction to the center and angular radius (radians).

    Rays through the clicked rim points lie on a cone about the ball center. The axis is
    initialized from the plane through the ray tips (SVD) and both axis and half-angle
    are refined by Gauss-Newton on the residuals `angle(ray_i, axis) - half_angle`.
    Raises `ValueError` for points on a line or all in one place, which fit no ball.
    """
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("at least three rim points are needed to fit the ball")
    rays = camera.rays(pts[:, 0], pts[:, 1])
    _, spread, vt = np.linalg.svd(rays - rays.mean(axis=0))
    no_ball = ValueError(
        "the ball's rim points lie on a line or in one place; spread them around its "
        "outline"
    )
    if not spread[1] > MIN_RIM_SPREAD * spread[0]:
        raise no_ball
    axis = vt[-1]
    if axis @ rays.mean(axis=0) < 0:
        axis = -axis
    half = float(np.mean(np.arccos(np.clip(rays @ axis, -1.0, 1.0))))
    for _ in range(iterations):
        e1, e2 = tangent_basis(axis)
        cos_a = np.clip(rays @ axis, -1.0, 1.0)
        ang = np.arccos(cos_a)
        sin_a = np.maximum(np.sqrt(1.0 - cos_a * cos_a), 1e-9)
        residual = ang - half
        jac = np.stack(
            [-(rays @ e1) / sin_a, -(rays @ e2) / sin_a, -np.ones(len(rays))], 1
        )
        delta, *_ = np.linalg.lstsq(jac, -residual, rcond=None)
        axis = normalize(axis + delta[0] * e1 + delta[1] * e2)
        half += float(delta[2])
        if np.linalg.norm(delta) < 1e-13:
            break
    if not 0.0 < half < MAX_BALL_HALF_ANGLE:
        raise no_ball
    return axis, half


def ball_outline(
    camera: Camera, center, half_angle: float, n_points: int = 180, shrink: float = 1.0
) -> np.ndarray:
    """Image polygon (K, 2) of the outline at `shrink * half_angle` from the center."""
    c = normalize(np.asarray(center, dtype=np.float64))
    e1, e2 = tangent_basis(c)
    a = shrink * half_angle
    phi = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    dirs = np.cos(a) * c + np.sin(a) * (
        np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2)
    )
    x, y, _ = camera.project(dirs)
    return np.stack([x, y], axis=1)


def pixel_circle(
    camera: Camera, center, half_angle: float
) -> tuple[float, float, float]:
    """Image circle `(cx, cy, r)` of the ball outline, in continuous pixel coordinates.

    The silhouette of a sphere under a pinhole camera is exactly a circle, so this is
    the inverse of `fit_ball` there; under a fisheye it is the best-fit circle of the
    outline. The circle is fitted rather than summarized: for a ball far off the optical
    axis the outline points crowd one side, and their centroid misses the center by a
    few pixels.
    """
    outline = ball_outline(camera, center, half_angle, 180)
    a = np.stack([2.0 * outline[:, 0], 2.0 * outline[:, 1], np.ones(len(outline))], 1)
    sol, *_ = np.linalg.lstsq(a, (outline**2).sum(axis=1), rcond=None)
    return (
        float(sol[0]),
        float(sol[1]),
        float(np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2)),
    )


def center_from_pixel_circle(
    camera: Camera, target_px, half_angle: float, seed, seed_px=None, tol: float = 0.05
) -> tuple[np.ndarray, tuple[float, float]]:
    """The ball direction whose `pixel_circle` sits at `target_px`, and that circle.

    The center of the silhouette is not the projection of the ball's center: it sits
    farther from the principal point, by more the farther off axis the ball is (5% of a
    71 px move on `ball_drop`'s 11 degree ball, nothing on the lab's 1.2 degree one).
    That offset changes slowly with the direction, so carrying the seed's over to the
    target is nearly exact, and the same step repeats until the circle is within `tol`
    px. `seed_px` is the seed's own circle center, when already known.
    """
    target = np.asarray(target_px, dtype=np.float64)
    center = normalize(np.asarray(seed, dtype=np.float64))
    if seed_px is None:
        seed_px = pixel_circle(camera, center, half_angle)[:2]
    cx, cy = seed_px
    for _ in range(3):
        px, py, _ = camera.project(center)
        center = normalize(
            camera.rays(float(px) + target[0] - cx, float(py) + target[1] - cy)
        )
        cx, cy, _ = pixel_circle(camera, center, half_angle)
        if np.hypot(cx - target[0], cy - target[1]) < tol:
            break
    return center, (cx, cy)


def source_mask(
    camera: Camera, center, half_angle: float, ignore_polygons=(), shrink: float = 0.975
) -> np.ndarray:
    """uint8 mask of the source image: 255 on the ball (slightly shrunk), 0 elsewhere.

    `ignore_polygons` (the config's `mask.ignore`: lists of `(x, y)` pixels) cover the
    animal and other occluders; they are cut out of the mask.
    """
    mask = np.zeros((camera.height, camera.width), np.uint8)
    outline = ball_outline(camera, center, half_angle, shrink=shrink)
    if not np.isfinite(outline).all():
        raise ValueError("the ball's outline does not project into the image")
    cv2.fillPoly(mask, [np.round(outline).astype(np.int32)], 255)
    for poly in ignore_polygons:
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 0)
    return mask


@dataclass(frozen=True)
class WindowGeometry:
    """Fixed per-configuration geometry of the tracking window."""

    size: int
    rad_per_pixel: float
    to_camera: np.ndarray  # (3, 3) rotation from the window frame to the camera frame
    map_x: np.ndarray  # (n, n) float32 source x for cv2.remap
    map_y: np.ndarray  # (n, n) float32 source y for cv2.remap
    mask: np.ndarray  # (n, n) bool: window pixels that see un-ignored ball surface
    surface: (
        np.ndarray
    )  # (N, 3) float32 unit ball-center-to-surface vectors, window frame
    index: np.ndarray  # (N,) int64 flat row-major indices of the masked pixels
    decimation: float = 1.0  # source pixels per window pixel, median over the window
    # The pre-filter (see `PREFILTER_SIGMA`): `cv2.pyrDown` halvings, then a Gaussian of
    # `top_up_sigma` (pixels of the reduced image; 0 for none), then the remap through
    # `map_x_small`, `map_y_small`, the maps in the reduced image's coordinates.
    levels: int = 0
    top_up_sigma: float = 0.0
    map_x_small: np.ndarray | None = None
    map_y_small: np.ndarray | None = None
    # Source rows and columns the pre-filter reads, `(y0, y1, x0, x1)`: the ball's
    # bounding box plus the filter's reach, with an origin on the coarsest level's
    # lattice so `pyrDown` keeps phase.
    crop: tuple[int, int, int, int] | None = None
    # (N,) float32 cosine between each masked pixel's surface normal and its line of
    # sight: 1 where the camera sees the surface head-on, 0 at the limb.
    facing: np.ndarray | None = None

    @property
    def n_valid(self) -> int:
        return int(self.index.shape[0])

    def remap(self, image: np.ndarray) -> np.ndarray:
        """Resample a source image (2-D) into the window with bilinear interpolation."""
        if self.levels == 0 and self.top_up_sigma == 0.0:
            return cv2.remap(
                image,
                self.map_x,
                self.map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
        small = image
        if self.crop is not None:
            y0, y1, x0, x1 = self.crop
            small = image[y0:y1, x0:x1]
        for _ in range(self.levels):
            small = cv2.pyrDown(small)
        if self.top_up_sigma > 0.0:
            small = cv2.GaussianBlur(small, (0, 0), self.top_up_sigma)
        # Set by `window_geometry` along with `levels` and `top_up_sigma`.
        assert self.map_x_small is not None and self.map_y_small is not None
        # The reduced image's last row and column can fall short of the frame's edge,
        # where a ball cut off by the frame still has masked-in pixels: those reads are
        # clamped rather than blended with black.
        return cv2.remap(
            small,
            self.map_x_small,
            self.map_y_small,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )


def prefilter_plan(decimation: float, sigma: float) -> tuple[int, float]:
    """Pyramid levels and top-up Gaussian (reduced-image px) for a blur of `sigma`.

    `sigma` is in units of the decimation. The `k`-th `cv2.pyrDown` contributes a
    variance of one pixel squared of its input, `4^k` source pixels squared. There is
    always one halving when the blur reaches a pixel, and more while the pyramid's
    variance stays under `PREFILTER_PYRAMID_SHARE` of the target; the remainder is a
    Gaussian on the reduced image. The pyramid's alignment is exact: output pixel `j`
    is centered on input pixel `2 j`, so a map in source pixel indices is divided by
    `2^levels`.
    """
    if sigma <= 0.0 or decimation < PREFILTER_MIN_DECIMATION:
        return 0, 0.0
    target = (sigma * decimation) ** 2
    levels = 1 if target >= 1.0 else 0

    # The variance of `levels` halvings, in source pixels squared: sum of 4^k.
    def pyramid(levels: int) -> float:
        return (4.0**levels - 1.0) / 3.0

    while levels and pyramid(levels + 1) <= PREFILTER_PYRAMID_SHARE * target:
        levels += 1
    remainder = np.sqrt(max(target - pyramid(levels), 0.0)) / 2.0**levels
    return levels, float(remainder) if remainder >= 0.3 else 0.0


def window_geometry(
    camera: Camera,
    center,
    half_angle: float,
    size: int,
    mask: np.ndarray,
    prefilter: float = PREFILTER_SIGMA,
) -> WindowGeometry:
    """Build the tracking window for a ball at `center` (unit) with `half_angle` (rad).

    The window frame has +z along `center`; the ball center sits at distance 1 and the
    ball radius is `sin(half_angle)`. `mask` is the source-image mask from
    `source_mask`. `prefilter` is the anti-aliasing blur in units of the decimation (0
    for none).
    """
    c = normalize(np.asarray(center, dtype=np.float64))
    to_camera = rotation_between(np.array([0.0, 0.0, 1.0]), c)
    window_cam = EquidistantCamera.from_extent(size, 2.0 * half_angle)
    xs, ys = pixel_centers(size, size)
    dirs_w = window_cam.rays(xs, ys)
    dirs_c = dirs_w @ to_camera.T
    x, y, valid = camera.project(dirs_c)
    map_x = (x - 0.5).astype(np.float32)
    map_y = (y - 0.5).astype(np.float32)

    radius = np.sin(half_angle)
    dz = dirs_w[..., 2]
    disc = dz * dz - (1.0 - radius * radius)
    hit = disc >= 0.0
    t = dz - np.sqrt(np.where(hit, disc, 0.0))
    surface = (t[..., None] * dirs_w - np.array([0.0, 0.0, 1.0])) / radius

    seen = cv2.remap(
        mask, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
    )
    window_mask = valid & hit & (seen > 0)
    index = np.flatnonzero(window_mask.ravel())
    step = np.hypot(np.gradient(map_x, axis=1), np.gradient(map_y, axis=1))
    decimation = float(np.median(step[window_mask])) if window_mask.any() else 1.0
    levels, top_up = prefilter_plan(decimation, prefilter)
    scale = np.float32(2.0**levels)
    crop = None
    x0 = y0 = 0
    if levels or top_up:
        inside = np.isfinite(map_x) & np.isfinite(map_y)
        reach = int(np.ceil(4.0 * prefilter * decimation)) + 4
        # An origin on the coarsest level's lattice keeps every halving in phase.
        align = ~(2 ** max(levels, 1) - 1)
        x0 = max(int(np.floor(map_x[inside].min())) - reach, 0) & align
        y0 = max(int(np.floor(map_y[inside].min())) - reach, 0) & align
        x1 = min(int(np.ceil(map_x[inside].max())) + reach, camera.width)
        y1 = min(int(np.ceil(map_y[inside].max())) + reach, camera.height)
        crop = (y0, y1, x0, x1)
    return WindowGeometry(
        size=size,
        rad_per_pixel=window_cam.rad_per_pixel,
        to_camera=to_camera,
        map_x=map_x,
        map_y=map_y,
        mask=window_mask,
        surface=np.ascontiguousarray(surface.reshape(-1, 3)[index], dtype=np.float32),
        index=index,
        facing=np.ascontiguousarray(
            -np.sum(surface * dirs_w, axis=-1).reshape(-1)[index], dtype=np.float32
        ),
        decimation=decimation,
        levels=levels,
        top_up_sigma=top_up,
        map_x_small=(map_x - x0) / scale,
        map_y_small=(map_y - y0) / scale,
        crop=crop,
    )
