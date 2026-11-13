"""Vision zones and the correction distance.

Zones (by split-vision angle, SVA):
* green: SVA <= v_star          - ball and runner both inside the central field of view;
* amber: v_star < SVA <= 90     - both visible only peripherally;
* red:   SVA > 90               - inside the Thales circle of the ball-runner segment: cannot see both.

Correction distance: the smallest displacement that takes the defender to a point P that
(1) is out of the zone (SVA(P) <= target angle),
(2) is goal-side of the runner (closer to the defended goal centre than the runner), and
(3) keeps marking (|P - runner| <= max(|D - runner|, min_mark)).
Found by a vectorised grid search within ``max_radius``. NaN means no such point exists nearby:
a forced dilemma rather than an avoidable positioning error.
"""

from __future__ import annotations

import numpy as np

from .geometry import split_vision_angle

GREEN, AMBER, RED = "green", "amber", "red"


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
                        min_mark: float = 2.0) -> tuple[float, float, float]:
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
    ok = (sva <= target_angle) & goal_side & marking
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    i = int(np.argmin(np.where(ok, r, np.inf)))
    return float(r[i]), float(px[i]), float(py[i])
