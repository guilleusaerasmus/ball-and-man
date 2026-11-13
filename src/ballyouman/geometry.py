"""Pure, vectorised planar geometry (degrees, metres). All functions accept scalars or numpy arrays."""

from __future__ import annotations

import numpy as np

ArrayLike = float | np.ndarray


def wrap_deg(a: ArrayLike) -> ArrayLike:
    """Wrap an angle to [-180, 180)."""
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def bearing_deg(px: ArrayLike, py: ArrayLike, qx: ArrayLike, qy: ArrayLike) -> ArrayLike:
    """Direction from P to Q, in degrees, counter-clockwise from +x."""
    return np.degrees(np.arctan2(np.asarray(qy) - py, np.asarray(qx) - px))


def angle_between_deg(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """Absolute angular difference in [0, 180]."""
    return np.abs(wrap_deg(np.asarray(a) - b))


def split_vision_angle(dx: ArrayLike, dy: ArrayLike, bx: ArrayLike, by: ArrayLike,
                       rx: ArrayLike, ry: ArrayLike) -> ArrayLike:
    """Split-Vision Angle (SVA): angle at the defender D between the ball B and the runner R, in [0, 180].

    By the inscribed angle theorem, SVA > 90 exactly when D lies strictly inside the circle with
    diameter BR (the "Thales circle"); SVA > v (v < 90) when D lies inside the lens bounded by the two
    circle arcs through B and R of radius |BR| / (2 sin v).
    """
    return angle_between_deg(bearing_deg(dx, dy, bx, by), bearing_deg(dx, dy, rx, ry))


def inside_thales_circle(dx: ArrayLike, dy: ArrayLike, bx: ArrayLike, by: ArrayLike,
                         rx: ArrayLike, ry: ArrayLike) -> ArrayLike:
    """True when D is strictly inside the circle with diameter BR (equivalent to SVA > 90 deg)."""
    cx, cy = (np.asarray(bx) + rx) / 2.0, (np.asarray(by) + ry) / 2.0
    r = np.hypot(np.asarray(rx) - bx, np.asarray(ry) - by) / 2.0
    return np.hypot(np.asarray(dx) - cx, np.asarray(dy) - cy) < r


def in_cone(yaw_deg: ArrayLike, px: ArrayLike, py: ArrayLike, qx: ArrayLike, qy: ArrayLike,
            half_angle_deg: float) -> ArrayLike:
    """True when Q lies within +-half_angle of the heading ``yaw_deg`` seen from P."""
    return angle_between_deg(yaw_deg, bearing_deg(px, py, qx, qy)) <= half_angle_deg


def circular_mean_deg(angles: np.ndarray) -> float:
    """Circular mean of angles in degrees (NaNs ignored); NaN if no valid value."""
    a = np.radians(np.asarray(angles, dtype=float))
    a = a[~np.isnan(a)]
    if a.size == 0:
        return float("nan")
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())))
