"""Animate one real goal-bound run with split vision measured live (README GIF and video opening).

Every frame is drawn from the official SkillCorner tracking (10 fps, interpolated for smooth playback) and
body pose (25 fps): the Thales circle of the ball-runner segment, coloured by the responsible defender's zone;
the split-vision angle (SVA) read-out; and the defender's head cone from pose. At the pass the play pauses
on the smallest move that would have restored split vision, then runs on to the shot. No broadcast footage.

Usage:
  python scripts/make_hero.py outputs/fig1_hero.gif            # README figure 1 (looping GIF)
  python scripts/make_hero.py ../video/hero.mp4 --video        # 1920x1080, 30 fps, for the pitch video
  [--match 1996435 --event 1_267]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.patches import Circle, FancyArrowPatch, Wedge
from mplsoccer import Pitch

from ballyouman import data
from ballyouman.data import POSE_MATCH_IDS
from ballyouman.figures import PHI, _scene_row
from ballyouman.geometry import split_vision_angle
from ballyouman.impact import V_STAR_PASS
from ballyouman.io import load_events, load_match_meta, load_tracking_frames
from ballyouman.models import SMOOTH_HALF_WINDOW, pose_pair_table
from ballyouman.pose import cached_orientation, smooth_yaw, tracking_to_pose_frame
from ballyouman.zones import correction_distance

# A behind run in the match first opened for the H1 test: received, and the receiver's pass is scored
# 1.1 s later. Chosen on 2026-12-16 among threat runs in red at the pass with a measured head (see NOTES.md).
HERO = (1996435, "1_267")
BG, PITCH_LINE, TXT, DIM = "#0e1a14", "#3f5a4c", "#f2f5f3", "#9fb0a7"
ATT_C, DEF_C, BALL_C = "#ff5a5f", "#4cc3ff", "#ffffff"
ZONE_C = {"green": "#3ddc84", "amber": "#ffb020", "red": "#ff3b30"}
PRE_RUN_S, AFTER_SHOT_S = 2.0, 1.2
PAUSE_PASS_S, PAUSE_END_S = 2.6, 1.4


@dataclass
class Scene:
    frames: dict
    seq: list[float]            # tracking frame (float, interpolated) shown on each output frame
    pause: dict[int, str]       # output index -> stage shown while the play is paused
    yaw: dict[int, float]       # pose frame -> smoothed head yaw of the defender
    rid: int
    did: int
    att_team: int
    team_of: dict[int, int]
    f_pass: int
    f_recv: int
    f_shot: int
    fix: tuple[float, float, float]
    head_runner: float
    meta: object


def match_title(match_id: int) -> str:
    """"Home score–score Away" with the teams' short names, from the official match metadata."""
    m = json.loads(data.match_file(match_id, "match").read_text(encoding="utf-8"))
    return (f"{m['home_team']['short_name']} {m['home_team_score']}–{m['away_team_score']} "
            f"{m['away_team']['short_name']}")


def _zone(sva: float) -> str:
    return "red" if sva > 90 else "amber" if sva > V_STAR_PASS else "green"


def build_scene(match_id: int, event_id: str, fps: int, pause_pass_s: float = PAUSE_PASS_S,
                pause_end_s: float = PAUSE_END_S) -> Scene:
    tables = {m: pose_pair_table(m, method="zonal") for m in POSE_MATCH_IDS}
    r = _scene_row(tables, match_id, event_id)
    ev = load_events(match_id)
    run = ev[ev.event_id == event_id].iloc[0]
    after = ev[(ev.frame_start > int(r.frame)) & (ev.event_type == "player_possession")
               & (ev.end_type == "shot")].sort_values("frame_start")
    f_pass = int(r.frame)
    f_recv = int(run.frame_end)  # the runner receives: split vision is no longer about this run
    f_shot = int(after.frame_start.iloc[0]) if len(after) else f_recv + 10
    f0, f1 = int(run.frame_start) - int(PRE_RUN_S * 10), f_shot + int(AFTER_SHOT_S * 10)
    frames = load_tracking_frames(match_id, set(range(f0, f1 + 1)))
    meta = load_match_meta(match_id)
    did = int(r.defender_id)
    pose_frames = {tracking_to_pose_frame(f) + k for f in range(f0, f1 + 1)
                   for k in range(-SMOOTH_HALF_WINDOW, SMOOTH_HALF_WINDOW + 1)}
    ori = cached_orientation(match_id, pose_frames, tag=f"hero_{event_id}")
    ori = ori[ori.player_id == did]
    yaw = {tracking_to_pose_frame(f): smooth_yaw(ori, did, tracking_to_pose_frame(f), SMOOTH_HALF_WINDOW)
           for f in range(f0, f1 + 1)}
    fix = correction_distance(r.def_x, r.def_y, r.ball_x, r.ball_y, r.runner_x, r.runner_y, r.goal_x)
    step = 10 / fps
    seq, pause = [], {}
    t = float(f0)
    while t <= f1:
        seq.append(t)
        if abs(t - f_pass) < step / 2:
            for _ in range(int(pause_pass_s * fps)):
                pause[len(seq)] = "pass"
                seq.append(float(f_pass))
        t += step
    for _ in range(int(pause_end_s * fps)):
        pause[len(seq)] = "end"
        seq.append(seq[-1])
    return Scene(frames, seq, pause, yaw, int(r.player_id), did, int(r.team_id), meta.team_of(), f_pass, f_recv,
                 f_shot, fix, float(r.head_runner_angle), meta)


def _interp(frames: dict, t: float):
    """Players {id: (x, y)} and ball (x, y) at fractional tracking frame t (linear between frames)."""
    a, b = int(np.floor(t)), int(np.ceil(t))
    fa, fb = frames.get(a), frames.get(b)
    if fa is None or fb is None:
        f = fa or fb
        if f is None:
            return {}, None
        return {int(p): (x, y) for p, x, y in zip(f.player_id, f.x, f.y)}, f.ball[:2] if f.ball else None
    w = t - a
    pa = {int(p): (x, y) for p, x, y in zip(fa.player_id, fa.x, fa.y)}
    pb = {int(p): (x, y) for p, x, y in zip(fb.player_id, fb.x, fb.y)}
    pos = {p: ((1 - w) * pa[p][0] + w * pb[p][0], (1 - w) * pa[p][1] + w * pb[p][1]) for p in pa if p in pb}
    ball = None
    if fa.ball and fb.ball:
        ball = ((1 - w) * fa.ball[0] + w * fb.ball[0], (1 - w) * fa.ball[1] + w * fb.ball[1])
    return pos, ball


def _smooth(a: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average with edge padding (n output frames)."""
    if n < 2:
        return a
    pad = np.pad(a, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, np.ones(n) / n, mode="valid")


def _camera(s: Scene, fps: int) -> list[tuple[float, float, float]]:
    """A broadcast-like camera: follows ball, runner and defender while the play runs (keeping all three in
    shot) and pushes in on the defender while the play is paused at the pass. Returns (cx, cy, half-width)."""
    cx, cy, hw = [], [], []
    for i, t in enumerate(s.seq):
        pos, ball = _interp(s.frames, t)
        pts = [p for p in (pos.get(s.rid), pos.get(s.did), ball) if p]
        pts = np.array(pts) if pts else np.array([[0.0, 0.0]])
        lo, hi = pts.min(0), pts.max(0)
        # keep the action between the read-out (top 22 % of the frame) and the banner (bottom 14 %)
        pad_x, min_hw = (3.0, 12.0) if s.pause.get(i) == "pass" else (7.0, 20.0)  # push in at the pass
        h = max(min_hw, (hi[0] - lo[0]) / 2 + pad_x, (hi[1] - lo[1] + 5) / 0.64 / 2 * 16 / 9)
        height = 2 * h * 9 / 16
        bottom = lo[1] - 1 - 0.14 * height - (0.64 * height - (hi[1] - lo[1] + 5)) / 2
        cx.append((lo[0] + hi[0]) / 2)
        cy.append(bottom + height / 2)
        hw.append(h)
    n = max(1, int(0.6 * fps))
    return list(zip(_smooth(np.array(cx), n), _smooth(np.array(cy), n), _smooth(np.array(hw), n)))


def render(scene: Scene, out: Path, video: bool, fps: int) -> float:
    s = scene
    size, dpi = ((12.8, 7.2), 150) if video else ((8.0, 4.5), 100)
    pitch = Pitch(pitch_type="skillcorner", pitch_length=s.meta.pitch_length, pitch_width=s.meta.pitch_width,
                  pitch_color=BG, line_color=PITCH_LINE, linewidth=1.4, goal_type="box")
    fig, ax = pitch.draw(figsize=size)
    fig.set_facecolor(BG)
    fig.subplots_adjust(0, 0, 1, 1)
    cams = _camera(s, fps)
    k = 1.6 if video else 1.0  # font scale

    hud = ax.text(0.025, 0.95, "", transform=ax.transAxes, fontsize=22 * k, weight="bold", color=TXT,
                  va="top", family="DejaVu Sans Mono", zorder=20)
    hud2 = ax.text(0.025, 0.84, "", transform=ax.transAxes, fontsize=11 * k, color=DIM, va="top", zorder=20)
    banner = ax.text(0.5, 0.06, "", transform=ax.transAxes, fontsize=15 * k, weight="bold", color=TXT,
                     ha="center", va="bottom", zorder=20,
                     bbox=dict(boxstyle="round,pad=0.45", fc=BG, ec="none", alpha=0.85))
    ax.text(0.985, 0.025, f"{match_title(s.meta.match_id)} · A-League 2024/25 · SkillCorner tracking + body pose",
            transform=ax.transAxes,
            fontsize=7.5 * k, color=DIM, ha="right", va="bottom", zorder=20)
    dyn: list = []
    trail: list[tuple[float, float]] = []
    dist, px, py = s.fix

    def update(i: int):
        for a in dyn:
            a.remove()
        dyn.clear()
        t = s.seq[i]
        stage = s.pause.get(i)
        cx, cy, hw = cams[i]
        ax.set_xlim(cx - hw, cx + hw)
        ax.set_ylim(cy - hw * 9 / 16, cy + hw * 9 / 16)
        pos, ball = _interp(s.frames, t)
        rp, dp = pos.get(s.rid), pos.get(s.did)
        if stage is None and rp:
            trail.append(rp)
            del trail[:-25]
        if len(trail) > 1:
            tx, ty = zip(*trail)
            dyn.append(ax.plot(tx, ty, color=ATT_C, lw=2 * k, alpha=0.45, zorder=3)[0])
        live = t <= s.f_pass  # split vision is measured up to the pass; then the ball is in flight
        if not live:
            hud.set_text("")
            hud2.set_text("")
        if live and rp and dp and ball:
            sva = float(split_vision_angle(dp[0], dp[1], ball[0], ball[1], rp[0], rp[1]))
            z = _zone(sva)
            c = ZONE_C[z]
            mx, my = (ball[0] + rp[0]) / 2, (ball[1] + rp[1]) / 2
            rad = np.hypot(rp[0] - ball[0], rp[1] - ball[1]) / 2
            dyn.append(ax.add_patch(Circle((mx, my), rad, fc=c, alpha=0.13 if z == "red" else 0.05, lw=0,
                                           zorder=1)))
            dyn.append(ax.add_patch(Circle((mx, my), rad, fc="none", ec=c, lw=2.2 * k, alpha=0.9, zorder=2)))
            for q in (ball, rp):
                dyn.append(ax.plot([dp[0], q[0]], [dp[1], q[1]], color=c, lw=1.1 * k, ls=(0, (3, 3)),
                                   alpha=0.8, zorder=3)[0])
            yw = s.yaw.get(tracking_to_pose_frame(int(round(t))), np.nan)
            if not np.isnan(yw):
                dyn.append(ax.add_patch(Wedge(dp, 7.5, yw - PHI, yw + PHI, fc=DEF_C, alpha=0.22, lw=0, zorder=2)))
            hud.set_text(f"SVA {sva:5.0f}°")
            hud.set_color(c)
            hud2.set_text({"green": "ball and runner both in view", "amber": "only peripherally",
                           "red": "inside the circle: can't keep both in front of him"}[z])
            if stage == "pass" and not np.isnan(s.head_runner):
                hud2.set_text(f"body pose: head on the ball, runner {s.head_runner:.0f}° away from it")
        for pid, (x, y) in pos.items():
            key = pid in (s.rid, s.did)
            col = ATT_C if s.team_of.get(pid) == s.att_team else DEF_C
            dyn.append(ax.scatter(x, y, s=(230 if key else 95) * k * k, c=col, alpha=1 if key else 0.55,
                                  edgecolors=TXT if key else "none", linewidths=1.8 * k, zorder=6))
        for pid, other, lab in ((s.rid, s.did, "runner"), (s.did, s.rid, "defender")):
            if pid in pos:  # push each label away from the other key player so they never overlap
                x, y = pos[pid]
                ox, oy = pos.get(other, (x - 1, y - 1))
                v = np.array([x - ox, y - oy])
                v = v / (np.linalg.norm(v) or 1.0) * 12 * k
                dyn.append(ax.annotate(lab, (x, y), xytext=(float(v[0]), float(v[1])), textcoords="offset points",
                                       fontsize=11 * k, weight="bold", color=TXT, zorder=8,
                                       ha="left" if v[0] >= 0 else "right", va="bottom" if v[1] >= 0 else "top"))
        if ball:
            dyn.append(ax.scatter(*ball, s=80 * k * k, c=BALL_C, edgecolors="#111", linewidths=1.2, zorder=7))
        if stage == "pass" and not np.isnan(px) and dp:
            dyn.append(ax.add_patch(FancyArrowPatch(dp, (px, py), arrowstyle="-|>", mutation_scale=18 * k,
                                                    color=TXT, lw=2.2 * k, zorder=9)))
            dyn.append(ax.scatter(px, py, s=260 * k * k, facecolors="none", edgecolors=DEF_C, linewidths=2.2 * k,
                                  linestyle="--", zorder=10))
            banner.set_text(f"THE PASS · {dist:.1f} m would have kept both in view")
        elif stage == "end" or t >= s.f_shot:
            banner.set_text(f"he receives, and {(s.f_shot - s.f_recv) / 10:.1f} s later his pass is scored")
        elif t > s.f_recv:
            banner.set_text("he receives in behind")
        elif t > s.f_pass:
            banner.set_text("at the pass, no defender who could intervene had both in view")
        else:
            banner.set_text("")

    writer = (FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"]) if video
              else PillowWriter(fps=fps))
    anim = FuncAnimation(fig, update, frames=len(s.seq), blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out), writer=writer, dpi=dpi, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    return len(s.seq) / fps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--video", action="store_true", help="1920x1080 MP4 at 30 fps instead of a README GIF")
    ap.add_argument("--match", type=int, default=HERO[0])
    ap.add_argument("--event", default=HERO[1])
    args = ap.parse_args()
    fps = 30 if args.video else 15
    scene = build_scene(args.match, args.event, fps)
    secs = render(scene, Path(args.out), args.video, fps)
    print(f"{secs:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
