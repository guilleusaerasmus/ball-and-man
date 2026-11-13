import numpy as np
import pytest

from ballyouman.geometry import (
    angle_between_deg,
    bearing_deg,
    circular_mean_deg,
    in_cone,
    inside_thales_circle,
    split_vision_angle,
    wrap_deg,
)
from ballyouman.pairing import hungarian_pairs, nearest_goal_side_defender
from ballyouman.pose import head_yaw, shoulder_yaw, tracking_to_pose_frame


def test_wrap_and_difference():
    assert wrap_deg(190) == pytest.approx(-170)
    assert wrap_deg(-180) == pytest.approx(-180)
    assert angle_between_deg(170, -170) == pytest.approx(20)


def test_bearing_axes():
    assert bearing_deg(0, 0, 1, 0) == pytest.approx(0)
    assert bearing_deg(0, 0, 0, 1) == pytest.approx(90)


def test_sva_simple_cases():
    # ball and runner on opposite sides of the defender -> 180; same direction -> 0
    assert split_vision_angle(0, 0, -5, 0, 5, 0) == pytest.approx(180)
    assert split_vision_angle(0, 0, 5, 0, 10, 0) == pytest.approx(0)
    assert split_vision_angle(0, 0, 5, 0, 0, 5) == pytest.approx(90)


def test_thales_circle_equals_sva_above_90():
    rng = np.random.default_rng(0)
    b = rng.uniform(-50, 50, (10_000, 2))
    r = rng.uniform(-50, 50, (10_000, 2))
    d = rng.uniform(-50, 50, (10_000, 2))
    sva = split_vision_angle(d[:, 0], d[:, 1], b[:, 0], b[:, 1], r[:, 0], r[:, 1])
    inside = inside_thales_circle(d[:, 0], d[:, 1], b[:, 0], b[:, 1], r[:, 0], r[:, 1])
    keep = np.abs(sva - 90) > 1e-6
    assert np.array_equal(inside[keep], (sva > 90)[keep])


def test_in_cone_and_circular_mean():
    assert in_cone(0, 0, 0, 10, 5, 30)
    assert not in_cone(0, 0, 0, -10, 0, 60)
    assert circular_mean_deg(np.array([170, -170])) == pytest.approx(180, abs=1e-6) or \
        circular_mean_deg(np.array([170, -170])) == pytest.approx(-180, abs=1e-6)


def test_pose_frame_alignment():
    assert tracking_to_pose_frame(0) == 0
    assert tracking_to_pose_frame(10) == 25
    assert tracking_to_pose_frame(11) == 28  # 27.5 rounds up


def _j(x, y, err=5.0):
    return {"xyz": [x, y, 1.7], "p90_mae_cm": err}


def test_head_yaw_and_gating():
    joints = {"nose": _j(0.1, 0), "lEar": _j(0, 0.08), "rEar": _j(0, -0.08)}
    yaw, fallback = head_yaw(joints)
    assert yaw == pytest.approx(0) and not fallback
    joints["nose"] = _j(0.1, 0, err=40)
    assert head_yaw(joints) is None


def test_shoulder_yaw_matches_skillcorner_convention():
    # left shoulder at +y, right at -y -> forward is +x
    assert shoulder_yaw({"lShoulder": _j(0, 0.2), "rShoulder": _j(0, -0.2)}) == pytest.approx(0)


def test_hungarian_goal_side_pairing():
    att = np.array([1, 2])
    ax, ay = np.array([10.0, 10.0]), np.array([5.0, -5.0])
    dfs = np.array([11, 12])
    dx, dy = np.array([12.0, 12.0]), np.array([-5.0, 5.0])
    pairs = hungarian_pairs(att, ax, ay, dfs, dx, dy, goal_x=52.5)
    assert pairs == {1: 12, 2: 11}
    assert nearest_goal_side_defender(10, 5, dfs, dx, dy, goal_x=52.5) == 12
