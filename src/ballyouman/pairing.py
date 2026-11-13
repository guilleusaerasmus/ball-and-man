"""Who is the runner's responsible defender? Pairing methods on a single tracking frame."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def goal_side_points(ax: np.ndarray, ay: np.ndarray, goal_x: float, offset: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Points ``offset`` metres from each attacker towards the centre of the goal being attacked."""
    dx, dy = goal_x - ax, 0.0 - ay
    norm = np.hypot(dx, dy)
    norm = np.where(norm == 0, 1.0, norm)
    return ax + offset * dx / norm, ay + offset * dy / norm


def hungarian_pairs(att_ids: np.ndarray, ax: np.ndarray, ay: np.ndarray, def_ids: np.ndarray,
                    dx: np.ndarray, dy: np.ndarray, goal_x: float, offset: float = 1.5) -> dict[int, int]:
    """One-to-one assignment minimising the total defender distance to the attackers' goal-side points.

    Returns ``{attacker_id: defender_id}``; with fewer defenders than attackers, some attackers stay
    unassigned.
    """
    if len(att_ids) == 0 or len(def_ids) == 0:
        return {}
    gx, gy = goal_side_points(ax, ay, goal_x, offset)
    cost = np.hypot(dx[None, :] - gx[:, None], dy[None, :] - gy[:, None])
    rows, cols = linear_sum_assignment(cost)
    return {int(att_ids[r]): int(def_ids[c]) for r, c in zip(rows, cols)}


def nearest_defender(rx: float, ry: float, def_ids: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> int | None:
    if len(def_ids) == 0:
        return None
    return int(def_ids[np.argmin(np.hypot(dx - rx, dy - ry))])


def nearest_goal_side_defender(rx: float, ry: float, def_ids: np.ndarray, dx: np.ndarray, dy: np.ndarray,
                               goal_x: float) -> int | None:
    """Nearest defender that is closer to the defended goal than the runner (None if nobody is goal-side)."""
    runner_to_goal = np.hypot(goal_x - rx, ry)
    mask = np.hypot(goal_x - dx, dy) < runner_to_goal
    if not mask.any():
        return None
    return nearest_defender(rx, ry, def_ids[mask], dx[mask], dy[mask])
