"""Who is responsible for a runner? Zonal-aware rules, plus a team-level "nobody sees him" check.

Defending logic encoded (zonal / man-oriented hybrid, as coached in modern back fours):
1. Runs that attack the LAST LINE (the runner is level with or beyond the deepest outfield defenders
   at pass time) are the job of the back-line defender whose LANE contains the runner. Lanes are the
   y-intervals between neighbouring back-line defenders (midpoints), so a run that crosses into the
   next lane is "passed on", whoever is nearest.
2. Runs in front of the last line are man-oriented: the Hungarian assignment of defenders to goal-side
   points of the attackers (the midfielder who tracks his man).
3. Team level: the runner is *collectively unwatched* when every defender who could intervene
   (goal-side or level with him, within ``reach_m``) has ball and runner more than ``v`` degrees
   apart, i.e. nobody can see both.
"""

from __future__ import annotations

import numpy as np

from .geometry import split_vision_angle

BACK_LINE_DEPTH_M = 6.0  # defenders within this depth of the deepest outfield defender form the last line
LEVEL_TOLERANCE_M = 2.0  # runner within this of the last line counts as attacking it


def depth_to_goal(x: np.ndarray, goal_x: float) -> np.ndarray:
    """Distance to the defended goal line along x (smaller = deeper)."""
    return np.abs(goal_x - np.asarray(x, dtype=float))


def back_line(def_ids: np.ndarray, dx: np.ndarray, goal_x: float, depth_m: float = BACK_LINE_DEPTH_M) -> np.ndarray:
    """Boolean mask of outfield defenders in the last line."""
    depth = depth_to_goal(dx, goal_x)
    return depth <= depth.min() + depth_m


def lane_defender(ry: float, line_ids: np.ndarray, line_y: np.ndarray) -> int:
    """Back-line defender whose lateral lane (midpoints between neighbours, ordered by y) contains ``ry``."""
    order = np.argsort(line_y)
    ys, ids = line_y[order], line_ids[order]
    if len(ys) == 1:
        return int(ids[0])
    bounds = (ys[:-1] + ys[1:]) / 2.0
    return int(ids[np.searchsorted(bounds, ry)])


def attacks_last_line(rx: float, goal_x: float, line_x: np.ndarray, tol: float = LEVEL_TOLERANCE_M) -> bool:
    """Runner level with or beyond the deepest line (within ``tol`` metres of its mean depth)."""
    return float(depth_to_goal(rx, goal_x)) <= float(depth_to_goal(line_x, goal_x).mean()) + tol


def zonal_responsible(rx: float, ry: float, def_ids: np.ndarray, dx: np.ndarray, dy: np.ndarray, goal_x: float,
                      man_oriented_pick: int | None) -> tuple[int | None, str]:
    """Return (defender_id, rule) with rule in {"lane", "man"}."""
    if len(def_ids) == 0:
        return None, "none"
    mask = back_line(def_ids, dx, goal_x)
    if attacks_last_line(rx, goal_x, dx[mask]):
        return lane_defender(ry, def_ids[mask], dy[mask]), "lane"
    return man_oriented_pick, "man"


def collectively_unwatched(rx: float, ry: float, bx: float, by: float, dx: np.ndarray, dy: np.ndarray,
                           goal_x: float, v: float = 90.0, reach_m: float = 12.0) -> tuple[bool, int]:
    """(True if no candidate defender can see both ball and runner, number of candidates)."""
    near = np.hypot(dx - rx, dy - ry) <= reach_m
    not_beaten = depth_to_goal(dx, goal_x) <= depth_to_goal(rx, goal_x) + LEVEL_TOLERANCE_M
    cand = near & not_beaten
    if not cand.any():
        return True, 0
    sva = split_vision_angle(dx[cand], dy[cand], bx, by, rx, ry)
    return bool(np.all(sva > v)), int(cand.sum())
