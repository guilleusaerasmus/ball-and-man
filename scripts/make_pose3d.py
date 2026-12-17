"""The hero run in 3D: every player's skeleton as measured by SkillCorner body pose, in the team's kit colour.

Plays the two seconds before the pass in slow motion, freezes at the pass, then swings the camera to the
defender and shows his head cone (+-60 degrees around the ear-midpoint -> nose direction): the ball is in it,
the runner is not. Everything drawn is official data: pose joints (x, y on the pitch, z height, metres),
tracking for the ball, and the kit colours and team names from the match metadata. No logos.

Usage: python scripts/make_pose3d.py OUT.mp4 [--seconds 12] [--still DIR]
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from make_hero import BG, DIM, PITCH_LINE, TXT, ZONE_C, build_scene, match_title
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Rectangle

from ballyouman import data
from ballyouman.pose import tracking_to_pose_frame

HERO = (1996435, "1_267")
FPS = 30
PHI = 60.0
GRASS = "#13261c"
PRE_PASS_S = 2.0       # match time shown before the pass
SLOWMO_SHARE = 0.55    # share of the clip spent playing up to the pass; the rest is the frozen pass
MAX_ERR_CM = 25.0      # draw a joint only if SkillCorner's p90 error is below this
BONES = [("neck", "midHip"), ("lShoulder", "rShoulder"), ("lHip", "rHip"),
         ("lShoulder", "lElbow"), ("lElbow", "lWrist"), ("rShoulder", "rElbow"), ("rElbow", "rWrist"),
         ("lHip", "lKnee"), ("lKnee", "lAnkle"), ("rHip", "rKnee"), ("rKnee", "rAnkle"),
         ("lAnkle", "lBigToe"), ("rAnkle", "rBigToe")]
_FRAME_RE = re.compile(rb'"frame":\s*(\d+)')


def load_pose(match_id: int, frames: set[int]) -> dict[int, dict]:
    """{pose_frame: {"players": {pid: {joint: (x, y, z)}}, "ball": (x, y, z) | None}}."""
    out: dict[int, dict] = {}
    with zipfile.ZipFile(data.pose_file(match_id)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".jsonl"))
        with zf.open(name) as fh:
            for line in fh:
                m = _FRAME_RE.search(line, 0, 64)
                if not m or int(m.group(1)) not in frames:
                    continue
                rec = json.loads(line)
                players = {}
                for p in rec.get("player_data") or []:
                    j = p.get("joints") or {}
                    pts = {k: tuple(v["xyz"]) for k, v in j.items()
                           if v and v.get("xyz") is not None and v.get("p90_mae_cm", 1e9) <= MAX_ERR_CM}
                    if pts:
                        players[int(p["player_id"])] = pts
                b = rec.get("ball_data") or {}
                ball = (b["x"], b["y"], b.get("z") or 0.11) if b.get("x") is not None else None
                out[int(rec["frame"])] = {"players": players, "ball": ball}
    return out


def _head(j: dict) -> np.ndarray | None:
    ears = [j[k] for k in ("lEar", "rEar") if k in j]
    if ears:
        return np.mean(ears, axis=0)
    return np.array(j["nose"]) if "nose" in j else None


def _pitch_lines(length: float, width: float) -> list[np.ndarray]:
    hl, hw = length / 2, width / 2
    lines = [np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw], [-hl, -hw]]), np.array([[0, -hw], [0, hw]])]
    for s in (-1, 1):
        x0 = s * hl
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):
            lines.append(np.array([[x0, -half], [x0 - s * depth, -half], [x0 - s * depth, half], [x0, half]]))
        a = np.linspace(-0.93, 0.93, 40)  # penalty arc outside the box
        arc = np.column_stack([x0 - s * 11 - s * 9.15 * np.cos(a), 9.15 * np.sin(a)])
        lines.append(arc[np.abs(arc[:, 0]) <= hl - 16.5])
    t = np.linspace(0, 2 * np.pi, 120)
    lines.append(np.column_stack([9.15 * np.cos(t), 9.15 * np.sin(t)]))
    out = []
    for ln in lines:  # densify so that clipping to the view window keeps smooth pieces
        dense = [ln[0]]
        for a, b in zip(ln[:-1], ln[1:]):
            n = max(2, int(np.hypot(*(b - a)) / 0.5))
            dense.extend(np.linspace(a, b, n)[1:])
        out.append(np.array(dense))
    return out


def _ease(x: np.ndarray | float):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def render(out: Path, seconds: float = 12.0, still_dir: Path | None = None, video: bool = True) -> Path:
    s = build_scene(*HERO, fps=10, pause_pass_s=0.0, pause_end_s=0.0)
    meta = s.meta
    raw = json.loads(data.match_file(HERO[0], "match").read_text(encoding="utf-8"))
    kit = {raw["home_team"]["id"]: raw["home_team_kit"], raw["away_team"]["id"]: raw["away_team_kit"]}
    names = {raw["home_team"]["id"]: raw["home_team"]["short_name"], raw["away_team"]["id"]: raw["away_team"]["short_name"]}
    score = match_title(HERO[0])
    def_team = next(t for t in kit if t != s.att_team)

    pf_pass = tracking_to_pose_frame(s.f_pass)
    pf0 = pf_pass - int(PRE_PASS_S * 25)
    pose = load_pose(HERO[0], set(range(pf0, pf_pass + 1)))
    yaw = s.yaw.get(pf_pass, np.nan)
    if not np.isfinite(yaw):
        raise SystemExit("no smoothed head yaw for the defender at the pass")

    n = int(seconds * FPS)
    n_play = int(SLOWMO_SHARE * n)
    play_pf = np.linspace(pf0, pf_pass, n_play).round().astype(int)
    pf_of = np.concatenate([play_pf, np.full(n - n_play, pf_pass)])

    def at(pf: int) -> dict:
        while pf not in pose and pf > pf0:
            pf -= 1
        return pose[pf]

    last = at(pf_pass)
    dj, rj = last["players"].get(s.did), last["players"].get(s.rid)
    if dj is None or rj is None:
        raise SystemExit("defender or runner has no pose at the pass")
    dpos = np.mean([dj[k][:2] for k in ("lAnkle", "rAnkle") if k in dj], axis=0)
    rpos = np.mean([rj[k][:2] for k in ("lAnkle", "rAnkle") if k in rj], axis=0)
    ball_pass = np.array(last["ball"][:2]) if last["ball"] else np.array(s.frames[s.f_pass].ball[:2])

    # camera: wide on ball + runner + defender while the play runs, then close on defender and runner
    def window(points: list[np.ndarray], pad: float, min_half: float) -> tuple[np.ndarray, float]:
        p = np.array(points)
        c = (p.min(axis=0) + p.max(axis=0)) / 2
        return c, max(min_half, float(np.max(p.max(axis=0) - p.min(axis=0))) / 2 + pad)

    wide_c, wide_h = window([dpos, rpos, ball_pass], 6.0, 14.0)
    near_c, near_h = window([dpos, rpos], 3.5, 6.0)
    side = np.degrees(np.arctan2(*(rpos - ball_pass)[::-1]))  # bearing ball -> runner
    az0 = side - 110.0
    lines = _pitch_lines(meta.pitch_length if hasattr(meta, "pitch_length") else raw["pitch_length"],
                         raw["pitch_width"])

    fig = plt.figure(figsize=(12.8, 7.2), dpi=150, facecolor=BG)
    ax = fig.add_axes((-0.08, -0.12, 1.16, 1.24), projection="3d")
    ax.set_facecolor(BG)
    fig.text(0.035, 0.93, "Tracking knows where he stands. Not what he can see.", fontsize=24, weight="bold",
             color=TXT, va="top")
    fig.text(0.035, 0.875, f"{score}  ·  A-League 2024/25  ·  every player's skeleton from SkillCorner body pose",
             fontsize=13, color=DIM, va="top")
    for k, (team, role) in enumerate(((s.att_team, "attacking"), (def_team, "defending"))):
        fig.patches.append(Rectangle((0.035, 0.115 - k * 0.045), 0.014, 0.025, transform=fig.transFigure,
                                         fc=kit[team]["jersey_color"], ec="none"))
        fig.text(0.056, 0.127 - k * 0.045, f"{names[team]} ({role})", fontsize=13, color=TXT, va="center")
    stage = fig.text(0.965, 0.115, "", fontsize=16, color=TXT, ha="right", va="center", weight="bold")
    stage2 = fig.text(0.965, 0.07, "", fontsize=14, color=DIM, ha="right", va="center")

    def draw(i: int):
        ax.cla()
        ax.computed_zorder = False  # draw in the order given: grass, lines, cone, players
        ax.set_axis_off()
        ax.set_facecolor(BG)
        u = _ease((i - n_play) / (0.45 * (n - n_play))) if i >= n_play else 0.0
        c = (1 - u) * wide_c + u * near_c
        h = (1 - u) * wide_h + u * near_h
        zt = max(0.42 * h, 3.0)
        ax.set_xlim(c[0] - h, c[0] + h)
        ax.set_ylim(c[1] - h, c[1] + h)
        ax.set_zlim(0, zt)
        ax.set_box_aspect((1, 1, zt / h), zoom=1.45)
        az = az0 + 35 * _ease(i / n) + 25 * u
        ax.view_init(elev=24 - 6 * u, azim=az)
        x0, x1, y0, y1 = c[0] - h, c[0] + h, c[1] - h, c[1] + h

        def inside(x, y):
            return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)

        def clipped(p0: np.ndarray, p1: np.ndarray, k: int = 80) -> np.ndarray:
            """Points along p0 -> p1 (3D) with those outside the view window set to NaN."""
            pts = np.linspace(p0, p1, k)
            pts[~inside(pts[:, 0], pts[:, 1])] = np.nan
            return pts

        gx, gy = np.meshgrid([x0, x1], [y0, y1])
        ax.plot_surface(gx, gy, np.zeros_like(gx), color=GRASS, shade=False, lw=0, zorder=0)
        for ln in lines:
            m = inside(ln[:, 0], ln[:, 1])
            if m.any():
                xs, ys = np.where(m, ln[:, 0], np.nan), np.where(m, ln[:, 1], np.nan)
                ax.plot(xs, ys, np.full(len(xs), 0.01), color=PITCH_LINE, lw=1.8, zorder=1)
        fr = at(int(pf_of[i]))
        frozen = i >= n_play
        if frozen:  # head cone on the grass and the two sight lines, fading in
            a = min(1.0, (i - n_play) / (0.25 * (n - n_play)))
            r = max(1.0, h - float(np.max(np.abs(dpos - c))) - 0.4)  # the cone stays inside the window
            th = np.radians(np.linspace(yaw - PHI, yaw + PHI, 50))
            cx = np.concatenate([[dpos[0]], dpos[0] + r * np.cos(th), [dpos[0]]])
            cy = np.concatenate([[dpos[1]], dpos[1] + r * np.sin(th), [dpos[1]]])
            ax.plot_trisurf(cx[:-1], cy[:-1], np.full(len(cx) - 1, 0.02), color=ZONE_C["green"],
                            alpha=0.18 * a, lw=0, shade=False, zorder=2)
            ax.plot(cx, cy, np.full(len(cx), 0.03), color=ZONE_C["green"], lw=1.6, alpha=0.85 * a, zorder=3)
            head = _head(dj)
            for tgt, col in ((np.array([*ball_pass, 0.11]), ZONE_C["green"]), (np.array(rj["neck"]), ZONE_C["red"])):
                ax.plot(*clipped(head, tgt).T, color=col, lw=2.6, ls=(0, (5, 3)), alpha=a, zorder=6)
            if a >= 1:
                stage.set_text("At the pass: the ball is inside his head cone, the runner is not")
                stage2.set_text(f"head ±{PHI:.0f}°  ·  runner {s.head_runner:.0f}° away from where he is looking")
            else:
                stage.set_text("The pass")
                stage2.set_text("")
        else:
            stage.set_text(f"{(pf_of[i] - pf_pass) / 25:+.1f} s to the pass  ·  slow motion")
            stage2.set_text("")
        for pid, j in fr["players"].items():
            team = s.team_of.get(pid)
            if team not in kit:
                continue
            anchor = np.array(j.get("midHip", next(iter(j.values()))))
            if not inside(anchor[0], anchor[1]):
                continue
            key = pid in (s.did, s.rid)
            # nearer the camera -> drawn later (zorder 4..5)
            zo = 4 + 0.5 * (1 + np.tanh(((anchor[0] - c[0]) * np.cos(np.radians(az)) + (anchor[1] - c[1]) * np.sin(np.radians(az))) / h))
            col = kit[team]["jersey_color"]
            lw = 4.2 if key else 2.6
            alpha = 1.0 if key or not frozen else 0.45
            for a_, b_ in BONES:
                if a_ in j and b_ in j:
                    ax.plot(*np.column_stack([j[a_], j[b_]]), color=col, lw=lw, alpha=alpha,
                            solid_capstyle="round", zorder=zo)
            hd = _head(j)
            if hd is not None:
                if "neck" in j:
                    ax.plot(*np.column_stack([j["neck"], hd]), color=col, lw=lw, alpha=alpha, zorder=zo)
                ax.scatter(*hd, s=110 if key else 55, color=col, edgecolors=kit[team]["number_color"],
                           linewidths=1.2, alpha=alpha, depthshade=False, zorder=zo + 0.01)
            if key and hd is not None:
                label = "runner" if pid == s.rid else "defender"
                lift = 0.3 if pid == s.did else 0.7
                ax.text(hd[0], hd[1], hd[2] + lift, label, color=TXT, fontsize=15, weight="bold", ha="center", zorder=8)
        if fr["ball"] is not None and inside(fr["ball"][0], fr["ball"][1]):
            ax.scatter(*fr["ball"], s=70, color="white", edgecolors="#111", depthshade=False, zorder=7)
            ax.plot([fr["ball"][0]] * 2, [fr["ball"][1]] * 2, [0, fr["ball"][2]], color=DIM, lw=0.8, zorder=7)

    if still_dir:
        still_dir.mkdir(parents=True, exist_ok=True)
        for i in (0, n_play // 2, n_play, n - 1):
            draw(i)
            fig.savefig(still_dir / f"pose3d_{i:03d}.png", dpi=75, facecolor=BG)
    if not video:
        plt.close(fig)
        return out
    anim = FuncAnimation(fig, draw, frames=n, blit=False)
    anim.save(str(out), writer=FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]),
              dpi=150, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--still", help="also save a few stills here (for review)")
    ap.add_argument("--stills-only", action="store_true", help="only the stills, no video")
    a = ap.parse_args()
    render(Path(a.out), a.seconds, Path(a.still) if a.still else None, video=not a.stills_only)


if __name__ == "__main__":
    main()
