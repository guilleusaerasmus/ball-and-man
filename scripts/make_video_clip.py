"""Render the video's key animation (1920x1080 MP4, needs ffmpeg) from the official tracking + pose data.

Stages: the run plays out until the pass -> the Thales circle appears -> the defender's head cone (pose)
appears -> the correction that restores split vision. No broadcast footage is used.

Usage: python scripts/make_video_clip.py OUT.mp4 [--match 1996435 --event 1_363]
``render_scene`` is reused by ``make_video.py`` with the timings of the voice-over.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Circle, FancyArrowPatch, Wedge
from mplsoccer import Pitch

from ballyouman.data import POSE_MATCH_IDS
from ballyouman.figures import ATT, DEF, FIG1_SCENE, INK, PHI, RED, _scene_row
from ballyouman.io import load_match_meta, load_tracking_frames
from ballyouman.models import pose_pair_table
from ballyouman.zones import correction_distance

FPS = 10  # tracking frame rate: one video frame per tracking frame while the play runs
PRE_S, FADE_S, HOLD_S = 4.0, 0.8, 2.2


DEFAULT_STAGES = (("circle", FADE_S + HOLD_S), ("cone", FADE_S + HOLD_S), ("fix", FADE_S + HOLD_S))


def render_scene(out: str | Path, match_id: int = FIG1_SCENE[0], event_id: str = FIG1_SCENE[1],
                 pre_s: float = PRE_S, stages: tuple[tuple[str, float], ...] = DEFAULT_STAGES) -> float:
    """Render the scene to ``out``; ``pre_s`` seconds of play up to the pass (0 = none), then each overlay
    stage (``circle``, ``cone``, ``fix``) for its duration in seconds. Earlier overlays stay visible.
    Returns the clip length in seconds."""
    tables = {m: pose_pair_table(m, method="zonal") for m in POSE_MATCH_IDS}
    r = _scene_row(tables, match_id, event_id)
    mid, f_pass = int(r.match_id), int(r.frame)
    meta = load_match_meta(mid)
    team_of = meta.team_of()
    play = list(range(f_pass - int(round(pre_s * FPS)), f_pass + 1)) if pre_s > 0 else []
    frames = load_tracking_frames(mid, set(play) | {f_pass})
    play = [f for f in play if f in frames and frames[f].ball is not None]
    rid, did = int(r.player_id), int(r.defender_id)
    bx, by, rx, ry, dx, dy = r.ball_x, r.ball_y, r.runner_x, r.runner_y, r.def_x, r.def_y
    dist, px, py = correction_distance(dx, dy, bx, by, rx, ry, r.goal_x)
    cx, cy, rad = (bx + rx) / 2, (by + ry) / 2, np.hypot(rx - bx, ry - by) / 2

    pitch = Pitch(pitch_type="skillcorner", pitch_length=meta.pitch_length, pitch_width=meta.pitch_width,
                  line_color="#aab4af", pitch_color="white", linewidth=1.2)
    fig, ax = pitch.draw(figsize=(12.8, 7.2))
    fig.set_dpi(150)
    m = np.mean([[bx, by], [rx, ry], [dx, dy]], axis=0)
    half = max(rad + 6, 13)
    ax.set_xlim(m[0] - half * 16 / 9 * 0.8, m[0] + half * 16 / 9 * 0.8)
    ax.set_ylim(m[1] - half * 0.8, m[1] + half * 0.8)
    caption = ax.text(0.5, 0.95, "", transform=ax.transAxes, ha="center", va="top", fontsize=20, color=INK,
                      weight="bold", zorder=10)
    dyn: list = []

    def draw_players(f: int) -> None:
        fr = frames[f]
        for pid, x, y in zip(fr.player_id, fr.x, fr.y):
            key = int(pid) in (rid, did)
            c = ATT if team_of.get(int(pid)) == int(r.team_id) else DEF
            dyn.append(ax.scatter(x, y, s=260 if key else 110, c=c, alpha=1 if key else 0.4,
                                  edgecolors=INK if key else "none", linewidths=2, zorder=6))
        for pid, lab in ((rid, "runner"), (did, "defender")):
            p = fr.position(pid)
            if p:
                dyn.append(ax.text(p[0] + 1.2, p[1] + 1.2, lab, fontsize=14, weight="bold", color=INK, zorder=8))
        b = fr.ball
        dyn.append(ax.scatter(b[0], b[1], s=120, c="white", edgecolors=INK, linewidths=2, zorder=7))

    n_fade = int(FADE_S * FPS)
    seq = [("play", k) for k in range(len(play))]
    for stage, secs in stages:
        seq += [(stage, k) for k in range(int(round(secs * FPS)))]

    def update(i: int):
        for a in dyn:
            a.remove()
        dyn.clear()
        stage, k = seq[i]
        if stage == "play":
            draw_players(play[k])
            caption.set_text("the pass" if play[k] == f_pass else "")
            return
        draw_players(f_pass)
        alpha = {s: 1.0 for s in ("circle", "cone", "fix")}
        order = ["circle", "cone", "fix"]
        for s in order[order.index(stage) + 1:]:
            alpha[s] = 0.0
        alpha[stage] = min(1.0, (k + 1) / n_fade)
        if alpha["circle"]:
            dyn.append(ax.add_patch(Circle((cx, cy), rad, fc=RED, alpha=0.08 * alpha["circle"], lw=0, zorder=1)))
            dyn.append(ax.add_patch(Circle((cx, cy), rad, fc="none", ec=RED, lw=2.5, alpha=alpha["circle"],
                                           zorder=2)))
        if alpha["cone"]:
            dyn.append(ax.add_patch(Wedge((dx, dy), 9, r.head_yaw - PHI, r.head_yaw + PHI, fc=DEF,
                                          alpha=0.2 * alpha["cone"], lw=0, zorder=2)))
        if alpha["fix"] and not np.isnan(px):
            dyn.append(ax.add_patch(FancyArrowPatch((dx, dy), (px, py), arrowstyle="-|>", mutation_scale=22,
                                                    color=INK, lw=2.5, alpha=alpha["fix"], zorder=9)))
            dyn.append(ax.scatter(px, py, s=260, facecolors="white", edgecolors=DEF, linewidths=2.5,
                                  alpha=alpha["fix"], zorder=8))
        caption.set_text({"circle": "inside this circle he cannot see both",
                          "cone": "body pose: his head is on the ball",
                          "fix": f"{dist:.1f} m back: ball and runner in view"}[stage])

    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])

    anim = FuncAnimation(fig, update, frames=len(seq), blit=False)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out), writer=writer, dpi=150)
    plt.close(fig)
    return len(seq) / FPS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--match", type=int, default=FIG1_SCENE[0])
    ap.add_argument("--event", default=FIG1_SCENE[1])
    args = ap.parse_args()
    secs = render_scene(args.out, args.match, args.event)
    print(f"{secs:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
