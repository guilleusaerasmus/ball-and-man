"""Build the silent picture track of the pitch video (1920x1080, 30 fps, needs ffmpeg).

Everything on screen is generated from the official SkillCorner data and this repository's outputs, apart from
one labelled geometry diagram; no broadcast footage. The segments follow the voice-over in GUION_VIDEO.md:

  hero        a real goal-bound run with split vision measured live (scripts/make_hero.py)
  title       the question: tracking knows where a defender stands, not what he can see
  thales      the geometry: a defender walks into the circle on ball and runner, the angle passes 90 degrees
  zones       green / amber / red on the angle scale, and how the 1,673 threat runs split at the pass
  responsible who owns the runner: lane rule on the last line, man rule in front of it (labelled diagram)
  pose        pose as the teacher: cross-match AUC of the model, the angle, a baseline and a placebo
  curve       P(runner outside the head cone | SVA) on both pose matches, drawn left to right
  categories  the smallest correction, as coaching categories, bars growing
  unwatched   share of threat runs that no defender who could intervene had in view, counted up
  forest      impact on completed passes (forest plot), revealed top to bottom
  terminal    `ballyouman annotate` and the new columns
  closing     what is solid, what is next, and the repository

Numbers are read from outputs/*.json, so the video always matches the README. Slides get a reveal and a slow
push-in so that nothing on screen stands still. Next to the video it writes OUT.timeline.json (start and
length of every scene), which the voice-over mix uses to place each line.

Usage: python scripts/make_video.py OUT.mp4 [--repo-url github.com/user/ball-and-man] [--keep DIR]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from make_hero import BG, DIM, TXT, ZONE_C, build_scene, render
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Arc, Circle, Rectangle

import ballyouman.figures as figs
from ballyouman.annotate import annotate_runs
from ballyouman.data import POSE_MATCH_IDS
from ballyouman.geometry import bearing_deg, split_vision_angle
from ballyouman.impact import V_STAR_PASS
from ballyouman.models import pose_pair_table

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
W, H, FPS = 1920, 1080, 30
MAX_SECONDS = 180  # the CFP allows a video of at most three minutes
SLIDE_IN = (8.0, 4.5)  # inches at 240 dpi -> 1920x1080
DPI = 240
GREEN_T = "#7fd19b"
# (segment, seconds or None for rendered clips, reveal) in playing order.
# reveal = (direction, region as fractions x0, y0 from the top-left, start s, duration s) or None
TIMELINE = (
    ("hero", None, None),
    ("title", 11.5, ("down", 0.0, 0.55, 1.2, 2.5)),
    ("thales", None, None),
    ("zones", 16.5, ("right", 0.0, 0.3, 0.8, 6.0)),
    ("responsible", 14.5, ("down", 0.0, 0.2, 0.5, 6.0)),
    ("pose", 18.5, ("right", 0.36, 0.25, 0.8, 7.0)),
    ("curve", 14.5, ("right", 0.06, 0.2, 0.6, 5.5)),
    ("categories", 17.5, ("right", 0.195, 0.2, 0.6, 5.0)),
    ("unwatched", None, None),
    ("forest", 19.0, ("down", 0.0, 0.2, 0.6, 5.0)),
    ("terminal", 15.5, ("down", 0.0, 0.26, 0.4, 4.0)),
    ("closing", 10.0, ("down", 0.0, 0.3, 0.6, 3.5)),
)
UNWATCHED_SECONDS = 11.0


def _json(name: str) -> dict:
    with open(OUTPUTS / name, encoding="utf-8") as fh:
        return json.load(fh)


def _primary_auc() -> tuple[float, float, float]:
    """Tracking-only model AUC on the unseen match (phi 60, pass), both directions, and the best baseline."""
    rows = [r for r in _json("h1.json")["h1"] if r["phi"] == 60.0 and r["instant"] == "pass"]
    a, b = sorted((r["M_xy"]["auc"] for r in rows), reverse=True)
    base = max(r["B1_facing"]["auc"] for r in rows)
    return a, b, base


def _dark_figures() -> None:
    """Restyle the README plotting functions for the dark video (they read these module globals at call time)."""
    figs.INK, figs.MUTED = TXT, DIM
    plt.rcParams.update({"axes.facecolor": BG, "figure.facecolor": BG, "savefig.facecolor": BG,
                         "text.color": TXT, "axes.labelcolor": TXT, "xtick.color": DIM, "ytick.color": DIM,
                         "axes.edgecolor": DIM, "legend.labelcolor": TXT})


def _slide(headline: str, sub: str | None = None):
    fig = plt.figure(figsize=SLIDE_IN, dpi=DPI, facecolor=BG)
    fig.text(0.05, 0.93, headline, fontsize=15, weight="bold", color=TXT, va="top")
    if sub:
        fig.text(0.05, 0.855, sub, fontsize=9.5, color=DIM, va="top")
    return fig


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    return path


def slide_title(path: Path) -> Path:
    h3 = _json("h3.json")
    fig = plt.figure(figsize=SLIDE_IN, dpi=DPI, facecolor=BG)
    fig.text(0.05, 0.80, "Ball and Man", fontsize=34, weight="bold", color=TXT, va="top")
    fig.text(0.05, 0.60, "can the defender see both?", fontsize=20, color=ZONE_C["red"], va="top")
    fig.text(0.05, 0.42, "Tracking knows where every defender stands.", fontsize=13, color=TXT, va="top")
    fig.text(0.05, 0.34, "Not what he can see.", fontsize=13, color=TXT, weight="bold", va="top")
    fig.text(0.05, 0.12, f"SkillCorner open data  ·  A-League 2024/25  ·  {h3['n_matches']} matches  ·  "
             f"{h3['n']:,} threat runs  ·  body pose on 2 matches", fontsize=9, color=DIM)
    return _save(fig, path)


def slide_zones(path: Path) -> Path:
    h1, h3 = _json("h1.json"), _json("h3.json")
    vstar = np.mean([v for k, v in h1["v_star"].items() if k.endswith("|pass|phi60")])
    fig = _slide("Three zones, measured at the pass",
                 f"the amber line ({vstar:.0f}°) is where pose says the runner leaves a ±60° head cone half of "
                 "the time; 90° is the circle")
    ax = fig.add_axes((0.05, 0.42, 0.9, 0.3))
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 1)
    ax.axis("off")
    spans = [("green", 0, vstar, "both in central vision"), ("amber", vstar, 90, "peripheral"),
             ("red", 90, 180, "inside the circle: one is behind his eyes")]
    for z, a, b, label in spans:
        ax.add_patch(Rectangle((a, 0.45), b - a, 0.35, fc=ZONE_C[z], ec=BG, lw=2))
        ax.text((a + b) / 2, 0.30, label, ha="center", va="top", fontsize=9 if z != "amber" else 7.5, color=TXT)
        ax.text((a + b) / 2, 0.625, z, ha="center", va="center", fontsize=11, weight="bold", color=BG)
    for v in (0, vstar, 90, 180):
        ax.text(v, 0.86, f"{v:.0f}°", ha="center", va="bottom", fontsize=10, color=TXT)
    n, zc = h3["n"], h3["zone_counts"]
    bx = fig.add_axes((0.05, 0.1, 0.9, 0.17))
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    bx.axis("off")
    bx.text(0, 1.0, f"{n:,} targeted threat runs at the pass", fontsize=10, color=DIM, va="bottom")
    left = 0.0
    for z in ("green", "amber", "red"):
        w = zc[z] / n
        bx.add_patch(Rectangle((left, 0.1), w, 0.7, fc=ZONE_C[z], ec=BG, lw=2))
        bx.text(left + w / 2, 0.45, f"{w:.0%}", ha="center", va="center", fontsize=13, weight="bold", color=BG)
        left += w
    return _save(fig, path)


def slide_responsible(path: Path) -> Path:
    """Labelled diagram of the responsibility rule (synthetic positions)."""
    fig = _slide("Whose runner is it?", "diagram, not match data  ·  the nearest defender is often not the right one")
    ax = fig.add_axes((0.03, 0.04, 0.6, 0.76))
    ax.set_xlim(2, 62)
    ax.set_ylim(-30, 30)
    ax.set_aspect("equal")
    ax.axis("off")
    lanes = [-28, -14, 0, 14, 28]
    for k in range(4):
        ax.add_patch(Rectangle((36, lanes[k]), 26, 14, fc=TXT, alpha=0.05 if k % 2 else 0.1, lw=0))
    ax.plot([60, 60], [-28, 28], color=DIM, lw=1.5)
    ax.plot([60, 62], [-4, -4], color=DIM, lw=1.5)
    ax.plot([60, 62], [4, 4], color=DIM, lw=1.5)
    ax.plot([45, 45], [-28, 28], color=DIM, lw=1, ls=(0, (2, 3)))
    ax.text(45, 29, "last line", ha="center", va="bottom", fontsize=8, color=DIM)
    backs = [(45, -21), (45, -7), (45, 7), (45, 21)]
    mids = [(29, -9), (29, 9)]
    for p in backs + mids:
        ax.scatter(*p, s=90, c="#4cc3ff", edgecolors=TXT, lw=1, zorder=4)
    # run A attacks the last line in lane 3 -> lane rule; run B in front of the line -> man rule
    ra0, ra1 = (37, 3.0), (56, 10)
    rb0, rb1 = (14, -15), (24, -22)
    for (p0, p1), owner, col, tag in [((ra0, ra1), backs[2], GREEN_T, "A"), ((rb0, rb1), mids[0], "#ffb347", "B")]:
        ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="-|>", color="#ff5a5f", lw=2, mutation_scale=14))
        ax.scatter(*p0, s=110, c="#ff5a5f", edgecolors=TXT, lw=1, zorder=5)
        ax.text(p0[0] - 1.5, p0[1] + 1.5, tag, fontsize=11, weight="bold", color="#ff5a5f", ha="right")
        ax.scatter(*owner, s=420, facecolors="none", edgecolors=col, lw=2.5, zorder=6)
        ax.plot([owner[0], p0[0]], [owner[1], p0[1]], color=col, lw=1.6, ls=(0, (3, 2)), zorder=3)
    tx = 0.66
    fig.text(tx, 0.70, "A  attacks the last line", fontsize=11.5, weight="bold", color=GREEN_T, va="top")
    fig.text(tx, 0.635, "→ the back-line defender whose\n    lane he is in (a zonal back four)",
             fontsize=9.5, color=TXT, va="top", linespacing=1.4)
    fig.text(tx, 0.44, "B  runs in front of the line", fontsize=11.5, weight="bold", color="#ffb347", va="top")
    fig.text(tx, 0.375, "→ man-oriented: the defender\n    tracking him", fontsize=9.5, color=TXT, va="top",
             linespacing=1.4)
    fig.text(tx, 0.16, "the rule used is kept in the\noutput column responsibility_rule", fontsize=8.5,
             color=DIM, va="top", family="monospace", linespacing=1.4)
    return _save(fig, path)


def slide_pose(path: Path) -> Path:
    h1 = _json("h1.json")
    rows = sorted((r for r in h1["h1"] if r["phi"] == 60.0 and r["instant"] == "pass"), key=lambda r: r["test"])
    fig = _slide("Pose as the teacher: does tracking predict what he sees?",
                 "head direction from SkillCorner body pose · train on one match, test on the other · "
                 "1 = perfect, 0.5 = chance")
    ax = fig.add_axes((0.36, 0.13, 0.58, 0.62))
    items = [("M_xy", "tracking-only model"), ("B0_sva", "split-vision angle alone"),
             ("B1_facing", "where he is moving (baseline)"), ("placebo", "placebo: angle to a random attacker")]
    for k, (key, label) in enumerate(items):
        for j, r in enumerate(rows):
            v = r[key]["auc"]
            y = len(items) - 1 - k + (0.18 if j == 0 else -0.18)
            col = GREEN_T if key in ("M_xy", "B0_sva") else DIM
            ax.barh(y, v, height=0.32, color=col, alpha=1.0 if j == 0 else 0.6)
            ax.text(v - 0.012, y, f"{v:.2f}", va="center", ha="right", fontsize=9, weight="bold", color=BG)
        fig.text(0.34, 0.13 + 0.62 * (len(items) - 1 - k + 0.5) / len(items), label, ha="right", va="center",
                 fontsize=10, color=TXT)
    ax.axvline(0.8, color=ZONE_C["amber"], lw=1.4, ls=(0, (4, 3)))
    ax.text(0.805, len(items) - 0.35, "pass bar, set in advance", fontsize=8.5, color=ZONE_C["amber"], ha="left")
    ax.axvline(0.5, color=DIM, lw=1, ls=":")
    ax.set_xlim(0.3, 1.05)
    ax.set_ylim(-0.6, len(items) - 0.2)
    ax.set_yticks([])
    ax.tick_params(labelsize=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(f"AUC at the pass  (upper bar: tested on {rows[0]['test']}, lower: on {rows[1]['test']})",
                  fontsize=8.5, color=DIM)
    return _save(fig, path)


def slide_closing(path: Path, repo_url: str | None) -> Path:
    fig = plt.figure(figsize=SLIDE_IN, dpi=DPI, facecolor=BG)
    fig.text(0.05, 0.86, "Ball and Man", fontsize=28, weight="bold", color=TXT, va="top")
    lines = [("✓", "one angle, from tracking alone, checked against body pose on an unseen match"),
             ("✓", "the smallest fix for every exposed defender, as a coaching label"),
             ("✓", "a pre-registered impact test, reported as it came out"),
             ("→", "next: SkillCorner's full catalogue, to see which unseen runs get found")]
    for k, (mark, text) in enumerate(lines):
        y = 0.62 - k * 0.1
        fig.text(0.05, y, mark, fontsize=13, color=GREEN_T if mark == "✓" else ZONE_C["amber"], va="top")
        fig.text(0.09, y, text, fontsize=12, color=TXT, va="top")
    if repo_url:
        fig.text(0.05, 0.13, repo_url, fontsize=14, family="monospace", color=GREEN_T)
    fig.text(0.05, 0.07, "open source · MIT licence · SkillCorner × PySport Analytics Cup 2.0", fontsize=9.5,
             color=DIM)
    return _save(fig, path)


def render_unwatched(path: Path, seconds: float = UNWATCHED_SECONDS) -> Path:
    """Count up the share of threat runs that no defender who could intervene had in view, filling a 10x10 grid."""
    s2 = _json("secondary.json")["S2_team_unwatched"]
    share, n = float(s2["share_unwatched"]), int(s2["n"])
    k_red = round(share * 100)
    frames = int(seconds * FPS)
    count_end = int(2.5 * FPS)
    fig = plt.figure(figsize=(12.8, 7.2), dpi=150, facecolor=BG)
    fig.text(0.05, 0.92, "Zoom out to the team", fontsize=30, weight="bold", color=TXT, va="top")
    big = fig.text(0.05, 0.62, "", fontsize=110, weight="bold", color=ZONE_C["red"], va="center")
    fig.text(0.05, 0.38, "of threat runs: at the pass, no defender\nwho could intervene had both ball\n"
             "and runner in view", fontsize=21, color=TXT, va="top", linespacing=1.35)
    fig.text(0.05, 0.08, f"{n:,} targeted threat runs  ·  20 matches  ·  SkillCorner open data", fontsize=13,
             color=DIM)
    ax = fig.add_axes((0.6, 0.12, 0.34, 0.6))
    ax.set_xlim(-0.6, 9.6)
    ax.set_ylim(-0.6, 9.6)
    ax.set_aspect("equal")
    ax.axis("off")
    xs, ys = np.meshgrid(np.arange(10), np.arange(10)[::-1])
    dots = ax.scatter(xs.ravel(), ys.ravel(), s=260, c=[DIM] * 100, edgecolors="none")

    def update(i: int):
        prog = min(1.0, i / count_end)
        prog = prog * prog * (3 - 2 * prog)
        big.set_text(f"{share * 100 * prog:.0f} %")
        lit = round(k_red * prog)
        dots.set_color([ZONE_C["red"] if j < lit else "#2c3a33" for j in range(100)])

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(str(path), writer=FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]),
              dpi=150, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    return path


def slide_curve(path: Path) -> Path:
    a, b, base = _primary_auc()
    fig = _slide(f"Body pose confirms it: AUC {a:.2f} on an unseen match",
                 f"tracking alone vs head direction from SkillCorner body pose (reverse split {b:.2f}; "
                 f"where he faces: {base:.2f})")
    ax = fig.add_axes((0.1, 0.13, 0.84, 0.64))
    figs.plot_unseen_curve(ax, {m: pose_pair_table(m) for m in POSE_MATCH_IDS})
    ax.set_title("", loc="left")
    return _save(fig, path)


def slide_categories(path: Path) -> Path:
    o = _json("secondary.json")["S3_categories"]["overall"]
    fig = _slide("Coachable? A step, a readjustment, or a dilemma",
                 f"red-zone defenders at the pass: {o['body_shape']:.0%} one step, {o['readjust']:.0%} readjust, "
                 f"{o['dilemma']:.0%} no reachable fix (the most common case)")
    ax = fig.add_axes((0.2, 0.13, 0.74, 0.6))
    figs.plot_categories(ax, OUTPUTS)
    ax.set_title("", loc="left")
    return _save(fig, path)


def slide_forest(path: Path) -> Path:
    h3 = _json("h3.json")
    lo, hi = h3["ci95_gee"]
    fig = _slide("Does it cost passes? Not measurable on 20 matches",
                 f"pre-registered odds ratio {h3['or_red_vs_green']:.2f} (95 % CI {lo:.2f}–{hi:.2f}): "
                 "an honest null that needs SkillCorner's full catalogue")
    ax = fig.add_axes((0.25, 0.14, 0.62, 0.64))
    figs.plot_impact_forest(ax, OUTPUTS)
    ax.set_title("", loc="left")
    return _save(fig, path)


def slide_terminal(path: Path, repo_url: str | None) -> Path:
    match_id = 1925299
    df = annotate_runs(match_id)
    n_runs = df.event_id.nunique()
    cols = ["event_id", "instant", "split_vision_angle", "zone", "p_runner_unseen", "correction_distance_m",
            "correction_category"]
    red = df[(df.zone == "red") & (df.instant == "pass")]
    # one example of each coaching category, in the order the voice-over names them
    show = pd.DataFrame(pd.concat([red[red.correction_category == c].head(1)
                                   for c in ("body_shape", "readjust", "dilemma")])[cols])
    show["split_vision_angle"] = show["split_vision_angle"].round(0).astype(int)
    show["p_runner_unseen"] = show["p_runner_unseen"].round(2)
    show["correction_distance_m"] = show["correction_distance_m"].round(1)
    show.columns = ["event_id", "instant", "sva", "zone", "p_unseen", "fix_m", "category"]
    table = show.to_string(index=False, na_rep="–")
    fig = plt.figure(figsize=SLIDE_IN, dpi=DPI, facecolor=BG)
    fig.text(0.05, 0.92, "Open source: new columns for every SkillCorner match", fontsize=15, weight="bold",
             color=TXT, va="top")
    fig.text(0.05, 0.78, f"$ ballyouman annotate --matches {match_id} --out runs.csv", fontsize=10.5,
             family="monospace", color=GREEN_T, va="top")
    fig.text(0.05, 0.71, f"{len(df)} rows ({n_runs} runs, 1 match) -> runs.csv", fontsize=10.5,
             family="monospace", color=TXT, va="top")
    fig.text(0.05, 0.58, table, fontsize=10, family="monospace", color=TXT, va="top")
    footer = "MIT licence  ·  pip install -e .  ·  works with any kloppy tracking dataset"
    if repo_url:
        fig.text(0.05, 0.13, repo_url, fontsize=12, family="monospace", color=GREEN_T)
    fig.text(0.05, 0.07, footer, fontsize=9.5, family="monospace", color=DIM)
    return _save(fig, path)


def render_thales(path: Path, seconds: float = 13.0) -> Path:
    """Geometry diagram: a defender walks from outside the circle on ball and runner to inside it; the
    split-vision angle and the zone colour update live. Synthetic positions, labelled as such."""
    ball, runner = np.array([-11.0, -4.0]), np.array([11.0, 4.0])
    c, rad = (ball + runner) / 2, float(np.hypot(*(runner - ball)) / 2)
    path_pts = np.array([[-21.0, 7.0], [-11.0, 8.5], [-3.5, 6.0], [0.5, 2.5]])  # outside -> on -> inside
    n = int(seconds * FPS)
    walk = int(0.7 * n)
    tt = np.clip(np.arange(n) / walk, 0, 1)
    tt = tt * tt * (3 - 2 * tt)  # ease in-out
    seg = np.linspace(0, 1, len(path_pts))
    dpos = np.column_stack([np.interp(tt, seg, path_pts[:, 0]), np.interp(tt, seg, path_pts[:, 1])])

    fig = plt.figure(figsize=(12.8, 7.2), dpi=150, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_facecolor(BG)
    ax.set_xlim(-28, 28)
    ax.set_ylim(-16, 20)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.04, 0.93, "Ball and man: the geometry", transform=ax.transAxes, fontsize=30, weight="bold",
            color=TXT, va="top")
    ax.text(0.04, 0.84, "diagram, not match data", transform=ax.transAxes, fontsize=13, color=DIM, va="top")
    circle_fill = ax.add_patch(Circle(c, rad, fc=ZONE_C["red"], alpha=0.0, lw=0, zorder=1))
    circle = ax.add_patch(Circle(c, rad, fc="none", ec=DIM, lw=3, zorder=2))
    ax.scatter(*ball, s=260, c="white", edgecolors="#111", lw=2, zorder=6)
    ax.scatter(*runner, s=520, c="#ff5a5f", edgecolors=TXT, lw=2.5, zorder=6)
    ax.annotate("ball", ball, xytext=(-16, -24), textcoords="offset points", fontsize=20, color=TXT, ha="right")
    ax.annotate("runner", runner, xytext=(16, 10), textcoords="offset points", fontsize=20, color=TXT, weight="bold")
    readout = ax.text(0.96, 0.95, "", transform=ax.transAxes, fontsize=40, weight="bold", family="DejaVu Sans Mono",
                      va="top", ha="right", zorder=10)
    caption = ax.text(0.96, 0.83, "", transform=ax.transAxes, fontsize=19, color=TXT, va="top", ha="right", zorder=10)
    rule = ax.text(0.5, 0.06, "angle > 90°  ⇔  inside the circle whose diameter joins ball and runner",
                   transform=ax.transAxes, fontsize=19, color=TXT, ha="center", alpha=0.0, weight="bold")
    dyn: list = []

    def update(i: int):
        for a in dyn:
            a.remove()
        dyn.clear()
        d = dpos[i]
        sva = float(split_vision_angle(d[0], d[1], ball[0], ball[1], runner[0], runner[1]))
        z = "red" if sva > 90 else "amber" if sva > V_STAR_PASS else "green"
        col = ZONE_C[z]
        circle.set_edgecolor(col)
        circle_fill.set_alpha(0.14 if z == "red" else 0.0)
        for q in (ball, runner):
            dyn.append(ax.plot([d[0], q[0]], [d[1], q[1]], color=col, lw=2.2, ls=(0, (4, 3)), zorder=3)[0])
        a1 = float(bearing_deg(d[0], d[1], ball[0], ball[1]))
        a2 = float(bearing_deg(d[0], d[1], runner[0], runner[1]))
        lo, hi = sorted((a1, a2))
        if hi - lo > 180:
            lo, hi = hi, lo + 360
        dyn.append(ax.add_patch(Arc(d, 6, 6, theta1=lo, theta2=hi, color=col, lw=3, zorder=4)))
        dyn.append(ax.scatter(*d, s=520, c="#4cc3ff", edgecolors=TXT, lw=2.5, zorder=7))
        dyn.append(ax.annotate("defender", d, xytext=(18, 8), textcoords="offset points", fontsize=20,
                               color=TXT, weight="bold", zorder=8))
        readout.set_text(f"{sva:4.0f}°")
        readout.set_color(col)
        caption.set_text({"green": "outside the circle: ball and runner both in front of him",
                          "amber": "near the circle: one of them only at the edge of his view",
                          "red": "inside: keep one in view and the other is behind his eyes"}[z])
        rule.set_alpha(float(np.clip((i - walk) / (0.6 * FPS), 0, 1)))

    anim = FuncAnimation(fig, update, frames=n, blit=False)
    anim.save(str(path), writer=FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]),
              dpi=150, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    return path


def render_hero(path: Path) -> Path:
    scene = build_scene(1996435, "1_267", FPS, pause_pass_s=4.0, pause_end_s=2.6)
    render(scene, path, video=True, fps=FPS)
    return path


def _tool(name: str = "ffmpeg") -> str:
    exe = shutil.which(name)
    if not exe:
        raise SystemExit(f"{name} not found on PATH")
    return exe


def _duration(path: Path) -> float:
    probe = subprocess.run([_tool("ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                            str(path)], capture_output=True, text=True)
    return float(probe.stdout.strip() or "nan")


def _slide_chain(i: int, secs: float, reveal) -> str:
    """Still slide -> reveal (a background-coloured curtain slides off the plot region) -> slow push-in."""
    n = int(secs * FPS)
    chain = f"[{i}:v]scale={W}:{H},setsar=1,format=yuv420p"
    if reveal:
        direction, fx, fy, t0, dur = reveal
        x0, y0 = int(fx * W), int(fy * H)
        cw, ch = W - x0, H - y0
        prog = f"min(1,max(0,(t-{t0})/{dur}))"
        chain += (f"[s{i}];color=c=0x{BG[1:]}:s={cw}x{ch}:r={FPS}:d={secs}[c{i}];[s{i}][c{i}]overlay="
                  + (f"x='{x0}+{cw}*{prog}':y={y0}" if direction == "right" else f"x={x0}:y='{y0}+{ch}*{prog}'")
                  + ":eof_action=pass")
    chain += (f",scale={2 * W}:{2 * H},zoompan=z='1+0.035*on/{n}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
              f":d=1:s={W}x{H}:fps={FPS},fade=t=in:st=0:d=0.35[v{i}]")
    return chain


def assemble(segments: list[tuple[Path, float | None, tuple | None]], out: Path) -> None:
    """Concatenate rendered clips and animated slides into one 30 fps H.264 file."""
    args, chains = [_tool(), "-y", "-loglevel", "error"], []
    for i, (p, secs, reveal) in enumerate(segments):
        if secs is None:
            args += ["-i", str(p)]
            chains.append(f"[{i}:v]scale={W}:{H},fps={FPS},setsar=1,format=yuv420p[v{i}]")
        else:
            args += ["-loop", "1", "-framerate", str(FPS), "-t", f"{secs}", "-i", str(p)]
            chains.append(_slide_chain(i, secs, reveal))
    concat = "".join(f"[v{i}]" for i in range(len(segments))) + f"concat=n={len(segments)}:v=1:a=0[out]"
    args += ["-filter_complex", ";".join(chains + [concat]), "-map", "[out]", "-c:v", "libx264", "-crf", "18",
             "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    subprocess.run(args, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repo-url", help="shown on the last slide once the repository is public")
    ap.add_argument("--keep", help="also keep the individual segments in this directory")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _dark_figures()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(args.keep) if args.keep else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        makers = {
            "hero": render_hero, "title": slide_title, "thales": render_thales, "zones": slide_zones,
            "responsible": slide_responsible, "pose": slide_pose, "curve": slide_curve,
            "categories": slide_categories, "unwatched": render_unwatched, "forest": slide_forest,
            "terminal": lambda p: slide_terminal(p, args.repo_url),
            "closing": lambda p: slide_closing(p, args.repo_url),
        }
        segments, timeline, start = [], [], 0.0
        for name, secs, reveal in TIMELINE:
            path = work / (f"{name}.mp4" if secs is None else f"{name}.png")
            makers[name](path)
            segments.append((path, secs, reveal))
            length = _duration(path) if secs is None else secs
            timeline.append({"scene": name, "start": round(start, 3), "seconds": round(length, 3)})
            start += length
            print(f"  {name}: {path.name} ({length:.1f} s)")
        assemble(segments, out)
    dur = _duration(out)
    print(f"{dur:.1f} s -> {out}")
    with open(out.with_suffix(".timeline.json"), "w", encoding="utf-8") as fh:
        json.dump(timeline, fh, indent=1)
    if not dur <= MAX_SECONDS:
        raise SystemExit(f"video is {dur:.1f} s: the CFP allows at most {MAX_SECONDS} s")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
