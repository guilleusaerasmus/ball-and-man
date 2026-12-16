"""Build the silent picture track of the pitch video (1920x1080, 30 fps, needs ffmpeg).

Everything on screen is generated from the official SkillCorner data and this repository's outputs, apart from
one labelled geometry diagram; no broadcast footage. The segments follow the voice-over in GUION_VIDEO.md:

  hero        a real goal-bound run with split vision measured live (scripts/make_hero.py)
  thales      the geometry: a defender walks into the circle on ball and runner, the angle passes 90 degrees
  curve       pose confirms it: P(runner outside the head cone | SVA) on both pose matches, drawn left to right
  categories  the smallest correction, as coaching categories, bars growing
  forest      impact on completed passes (forest plot), revealed top to bottom
  terminal    `ballyouman annotate` and the new columns, line by line

Numbers are read from outputs/*.json, so the video always matches the README. Slides get a reveal and a slow
push-in so that nothing on screen stands still.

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
from matplotlib.patches import Arc, Circle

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
    ("thales", None, None),
    ("curve", 12.0, ("right", 0.06, 0.2, 0.6, 5.5)),
    ("categories", 12.0, ("right", 0.195, 0.2, 0.6, 3.5)),
    ("forest", 9.0, ("down", 0.0, 0.2, 0.6, 3.0)),
    ("terminal", 10.0, ("down", 0.0, 0.26, 0.4, 4.0)),
)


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


def render_thales(path: Path, seconds: float = 12.0) -> Path:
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
    scene = build_scene(1996435, "1_267", FPS, pause_pass_s=4.0, pause_end_s=2.0)
    render(scene, path, video=True, fps=FPS)
    return path


def _tool(name: str = "ffmpeg") -> str:
    exe = shutil.which(name)
    if not exe:
        raise SystemExit(f"{name} not found on PATH")
    return exe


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
            "hero": render_hero, "thales": render_thales,
            "curve": slide_curve, "categories": slide_categories, "forest": slide_forest,
            "terminal": lambda p: slide_terminal(p, args.repo_url),
        }
        segments = []
        for name, secs, reveal in TIMELINE:
            path = work / (f"{name}.mp4" if secs is None else f"{name}.png")
            makers[name](path)
            segments.append((path, secs, reveal))
            print(f"  {name}: {path.name}")
        assemble(segments, out)
    probe = subprocess.run([_tool("ffprobe"), "-v", "error", "-show_entries",
                            "format=duration", "-of", "csv=p=0", str(out)], capture_output=True, text=True)
    dur = float(probe.stdout.strip() or "nan")
    print(f"{dur:.1f} s -> {out}")
    if not dur <= MAX_SECONDS:
        raise SystemExit(f"video is {dur:.1f} s: the CFP allows at most {MAX_SECONDS} s")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
