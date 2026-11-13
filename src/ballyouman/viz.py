"""Scene plots: pitch, players, ball, the Thales circle of the ball-runner segment and the correction."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
from mplsoccer import Pitch

from .io import Frame

COLORS = {"att": "#d1495b", "def": "#2e6f95", "ball": "#111111", "red": "#c2412d", "green": "#2c8a57",
          "amber": "#b97f07", "runner": "#d1495b", "defender": "#2e6f95"}


def plot_scene(frame: Frame, team_of: dict[int, int], attacking_team: int, runner_id: int, defender_id: int,
               correction_xy: tuple[float, float] | None = None, title: str = "", ax=None,
               pitch_length: float = 105.0, pitch_width: float = 68.0, zoom: float | None = 25.0):
    """Draw one tracking frame. ``zoom``: half-size in metres of the window around ball and runner."""
    pitch = Pitch(pitch_type="skillcorner", pitch_length=pitch_length, pitch_width=pitch_width,
                  line_color="#9aa5a0", pitch_color="white", linewidth=1)
    if ax is None:
        _, ax = pitch.draw(figsize=(7, 5))
    else:
        pitch.draw(ax=ax)
    for pid, x, y in zip(frame.player_id, frame.x, frame.y):
        side = "att" if team_of.get(int(pid)) == attacking_team else "def"
        size = 140 if pid in (runner_id, defender_id) else 60
        ec = "black" if pid in (runner_id, defender_id) else "none"
        ax.scatter(x, y, s=size, c=COLORS[side], edgecolors=ec, linewidths=1.5, zorder=4)
    bx, by, _ = frame.ball
    ax.scatter(bx, by, s=50, c="white", edgecolors=COLORS["ball"], linewidths=1.5, zorder=5)
    rx, ry = frame.position(runner_id)
    dx, dy = frame.position(defender_id)
    cx, cy, r = (bx + rx) / 2, (by + ry) / 2, np.hypot(rx - bx, ry - by) / 2
    ax.add_patch(Circle((cx, cy), r, fc=COLORS["red"], ec=COLORS["red"], alpha=0.12, zorder=2))
    ax.add_patch(Circle((cx, cy), r, fc="none", ec=COLORS["red"], lw=1.2, zorder=3))
    ax.plot([bx, dx, rx], [by, dy, ry], color="#555555", lw=0.8, ls="--", zorder=3)
    if correction_xy is not None and not np.isnan(correction_xy[0]):
        ax.add_patch(FancyArrowPatch((dx, dy), correction_xy, arrowstyle="-|>", mutation_scale=10,
                                     color="black", lw=1.4, zorder=6))
    if zoom:
        mx, my = (bx + rx + dx) / 3, (by + ry + dy) / 3
        ax.set_xlim(mx - zoom, mx + zoom)
        ax.set_ylim(my - zoom * 0.75, my + zoom * 0.75)
    ax.set_title(title, fontsize=8)
    return ax


def scene_grid(n: int, ncols: int = 3, size: tuple[float, float] = (5.0, 3.8)):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size[0] * ncols, size[1] * nrows))
    return fig, np.atleast_1d(axes).ravel()
