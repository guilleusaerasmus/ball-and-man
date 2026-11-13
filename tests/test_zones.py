import math

import numpy as np

from ballyouman.zones import AMBER, GREEN, RED, correction_category, correction_distance, zone


def test_zone_labels():
    assert list(zone(np.array([10, 70, 120]), v_star=63)) == [GREEN, AMBER, RED]


def test_already_admissible_is_zero():
    # defender goal-side (goal at +52.5) between runner and goal, ball upfield: sees both
    d, px, py = correction_distance(20, 0, -10, 0, 15, 0, goal_x=52.5)
    assert d == 0 and (px, py) == (20, 0)


def test_defender_just_inside_thales_circle_is_avoidable():
    # ball (0,0), runner (20,10): Thales circle centre (10,5), radius ~11.18; defender (19,-0.5) is
    # goal-side and just inside it -> a small step out of the circle fixes it
    d, px, py = correction_distance(19, -0.5, 0, 0, 20, 10, goal_x=52.5, target_angle=90)
    assert 0 < d <= 1.5
    assert math.hypot(52.5 - px, py) < math.hypot(52.5 - 20, 10)  # still goal-side
    assert math.hypot(px - 10, py - 5) >= math.hypot(20 - 10, 10 - 5) - 1e-9  # outside the circle


def test_runner_level_and_beyond_is_a_dilemma():
    # runner already closer to goal than the defender, ball behind: no goal-side spot within 5 m
    d, _, _ = correction_distance(0, 0, -10, 0, 10, 0, goal_x=52.5, target_angle=90)
    assert math.isnan(d)


def test_dilemma_returns_nan():
    # runner already between defender and goal, far from any admissible spot within 1 m
    d, _, _ = correction_distance(0, 0, -5, 0, 20, 0, goal_x=52.5, max_radius=1.0)
    assert math.isnan(d)


def test_correction_categories():
    assert correction_category(0.6, 0.5) == "body_shape"
    assert correction_category(2.0, 2.0) == "readjust"
    assert correction_category(2.0, 0.4) == "dilemma"  # no time to readjust
    assert correction_category(float("nan"), 3.0) == "dilemma"
