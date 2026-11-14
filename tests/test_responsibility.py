import numpy as np

from ballyouman.responsibility import (attacks_last_line, back_line, collectively_unwatched, lane_defender,
                                       zonal_responsible)

GOAL_X = 52.5  # defended goal on the right
# a flat back four at x=40 (y = -20, -7, 7, 20) and two midfielders at x=25
IDS = np.array([1, 2, 3, 4, 5, 6])
DX = np.array([40.0, 40.0, 40.0, 40.0, 25.0, 25.0])
DY = np.array([-20.0, -7.0, 7.0, 20.0, -5.0, 5.0])


def test_back_line_keeps_the_four_deepest():
    assert list(IDS[back_line(IDS, DX, GOAL_X)]) == [1, 2, 3, 4]


def test_lane_is_midpoint_between_neighbours():
    line = back_line(IDS, DX, GOAL_X)
    # midpoints: -13.5, 0, 13.5
    assert lane_defender(-14.0, IDS[line], DY[line]) == 1
    assert lane_defender(-1.0, IDS[line], DY[line]) == 2
    assert lane_defender(1.0, IDS[line], DY[line]) == 3
    assert lane_defender(30.0, IDS[line], DY[line]) == 4


def test_attacks_last_line_with_tolerance():
    line_x = DX[back_line(IDS, DX, GOAL_X)]
    assert attacks_last_line(41.0, GOAL_X, line_x)       # beyond the line
    assert attacks_last_line(38.5, GOAL_X, line_x)       # 1.5 m short: still level
    assert not attacks_last_line(35.0, GOAL_X, line_x)   # in front of the line


def test_zonal_lane_overrides_the_nearest_defender():
    # runner on the last line in the centre-left lane: its owner (id 2) is responsible, whatever the
    # man-oriented pick says
    who, rule = zonal_responsible(40.5, -2.0, IDS, DX, DY, GOAL_X, man_oriented_pick=5)
    assert (who, rule) == (2, "lane")


def test_zonal_falls_back_to_man_marking_in_front_of_the_line():
    who, rule = zonal_responsible(30.0, 0.0, IDS, DX, DY, GOAL_X, man_oriented_pick=6)
    assert (who, rule) == (6, "man")


def test_collectively_unwatched():
    # ball upfield on the left, runner on the last line in the centre
    bx, by, rx, ry = 10.0, -25.0, 41.0, 0.0
    # both candidates are inside the Thales circle of ball-runner -> nobody can see both
    unwatched, n = collectively_unwatched(rx, ry, bx, by, np.array([40.0, 40.0]), np.array([-7.0, -3.0]), GOAL_X)
    assert unwatched and n == 2
    # a covering defender behind the runner sees both
    unwatched, n = collectively_unwatched(rx, ry, bx, by, np.array([40.0, 48.0]), np.array([-7.0, 1.0]), GOAL_X)
    assert not unwatched and n == 2
    # a defender beaten by more than 2 m in depth is not a candidate
    unwatched, n = collectively_unwatched(rx, ry, bx, by, np.array([35.0]), np.array([0.0]), GOAL_X)
    assert unwatched and n == 0
