"""Vision zones and the correction distance.

Zones (by split-vision angle, SVA):
* green: SVA <= v_star          - ball and runner both inside the central field of view;
* amber: v_star < SVA <= 90     - both visible only peripherally;
* red:   SVA > 90               - inside the Thales circle of the ball-runner segment: cannot see both.

Correction distance: the smallest displacement that takes the defender to a point P that
(1) is out of the zone (SVA(P) <= target angle),
(2) is goal-side of the runner (closer to the defended goal centre than the runner), and
(3) keeps marking (|P - runner| <= max(|D - runner|, min_mark)), and
(4) stays with the play (its lateral distance to the ball grows by at most ``max_ball_drift`` m).
Found by a vectorised grid search within ``max_radius``. NaN means no such point exists nearby:
a forced dilemma rather than an avoidable positioning error.
"""

from __future__ import annotations

import numpy as np

from .geometry import split_vision_angle

GREEN, AMBER, RED = "green", "amber", "red"
# Coaching categories for a defender in the red zone, by correction distance (metres) and time available
BODY_SHAPE_M = 1.0   # <= 1 m: "perfilarse" - a body-shape / one-step fix
READJUST_M = 3.0     # 1-3 m: two or three steps of repositioning while tracking the runner
MIN_TIME_S = 1.0     # less time than this between run start and pass: no time to readjust


def correction_category(distance_m: float, time_available_s: float) -> str:
    """'body_shape' | 'readjust' | 'dilemma' for a red-zone defender."""
    if np.isnan(distance_m):  # no admissible spot nearby
        return "dilemma"
    if distance_m <= BODY_SHAPE_M:
        return "body_shape"
    if distance_m <= READJUST_M and time_available_s >= MIN_TIME_S:
        return "readjust"
    return "dilemma"


def zone(sva: np.ndarray | float, v_star: float) -> np.ndarray:
    s = np.asarray(sva, dtype=float)
    return np.where(s > 90.0, RED, np.where(s > v_star, AMBER, GREEN))


def _grid(max_radius: float, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ax = np.arange(-max_radius, max_radius + step / 2, step)
    gx, gy = np.meshgrid(ax, ax)
    r = np.hypot(gx, gy)
    keep = r <= max_radius + 1e-9
    return gx[keep], gy[keep], r[keep]


def correction_distance(dx: float, dy: float, bx: float, by: float, rx: float, ry: float, goal_x: float,
                        target_angle: float = 90.0, max_radius: float = 5.0, step: float = 0.25,
                        min_mark: float = 2.0, max_ball_drift: float = 1.0) -> tuple[float, float, float]:
    """Return (distance_m, px, py) of the nearest admissible point; (0, dx, dy) if already admissible.

    ``target_angle``: 90 to leave the red zone, ``v_star`` to reach green.
    """
    ox, oy, r = _grid(max_radius, step)
    px, py = dx + ox, dy + oy
    sva = split_vision_angle(px, py, bx, by, rx, ry)
    runner_goal = np.hypot(goal_x - rx, ry)
    goal_side = np.hypot(goal_x - px, py) < runner_goal
    mark_limit = max(float(np.hypot(dx - rx, dy - ry)), min_mark)
    marking = np.hypot(px - rx, py - ry) <= mark_limit + 1e-9
    # (4) stay with the play: dropping towards goal is allowed, but the lateral (y) distance to the ball
    #     may not grow by more than ``max_ball_drift`` metres (no drifting to the far side)
    with_play = np.abs(py - by) <= abs(dy - by) + max_ball_drift
    ok = (sva <= target_angle) & goal_side & marking & with_play
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    i = int(np.argmin(np.where(ok, r, np.inf)))
    return float(r[i]), float(px[i]), float(py[i])
