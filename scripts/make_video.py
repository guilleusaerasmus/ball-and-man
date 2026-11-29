"""Build the silent picture track of the 60-second pitch video (1920x1080, 30 fps, needs ffmpeg).

Everything on screen is generated from the official SkillCorner data and this repository's outputs;
no broadcast footage. The segments follow the voice-over in GUION_VIDEO.md:

  0-26 s   the real run plays out, the Thales circle appears, then the defender's head cone (pose)
  26-32 s  pose confirms the geometry: P(runner unseen | SVA) on both pose matches
  32-38 s  the smallest correction that restores split vision
  38-44 s  coaching categories by run subtype
  44-52 s  impact on completed passes (forest plot)
  52-58 s  `ballyouman annotate` and the new columns

Numbers are read from outputs/*.json, so the video always matches the README.

Usage: python scripts/make_video.py OUT.mp4 [--repo-url github.com/user/ball-you-man] [--keep DIR]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from make_video_clip import render_scene

from ballyouman.annotate import annotate_runs
from ballyouman.data import POSE_MATCH_IDS
from ballyouman.figures import INK, MUTED, plot_categories, plot_impact_forest, plot_unseen_curve
from ballyouman.models import pose_pair_table

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
W, H, FPS = 1920, 1080, 30
SLIDE_IN = (8.0, 4.5)  # inches at 240 dpi -> 1920x1080; README font sizes become legible on screen
DPI = 240
# (segment, seconds) in playing order; scene segments are rendered, slides are still images
TIMELINE = (("scene_a", None), ("curve", 6.0), ("scene_b", None), ("categories", 6.0), ("forest", 8.0),
            ("terminal", 6.0))
SCENE_A = {"pre_s": 8.0, "stages": (("circle", 12.0), ("cone", 6.0))}
SCENE_B = {"pre_s": 0.0, "stages": (("fix", 6.0),)}


def _json(name: str) -> dict:
    with open(OUTPUTS / name, encoding="utf-8") as fh:
        return json.load(fh)


def _primary_auc() -> tuple[float, float]:
    """Tracking-only model AUC on the unseen match, primary setting (phi 60, pass), both directions."""
    rows = [r for r in _json("h1.json")["h1"] if r["phi"] == 60.0 and r["instant"] == "pass"]
    a, b = sorted((r["M_xy"]["auc"] for r in rows), reverse=True)
    return a, b


def _slide(headline: str, sub: str | None = None):
    fig = plt.figure(figsize=SLIDE_IN, dpi=DPI, facecolor="white")
    fig.text(0.05, 0.93, headline, fontsize=15, weight="bold", color=INK, va="top")
    if sub:
        fig.text(0.05, 0.855, sub, fontsize=9.5, color=MUTED, va="top")
    return fig


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def slide_curve(path: Path) -> Path:
    a, b = _primary_auc()
    fig = _slide(f"Body pose confirms it: AUC {a:.2f} on an unseen match",
                 f"tracking-only geometry vs head direction from SkillCorner body pose (reverse split: {b:.2f})")
    ax = fig.add_axes((0.1, 0.13, 0.84, 0.64))
    plot_unseen_curve(ax, {m: pose_pair_table(m) for m in POSE_MATCH_IDS})
    ax.set_title("", loc="left")
    return _save(fig, path)


def slide_categories(path: Path) -> Path:
    o = _json("secondary.json")["S3_categories"]["overall"]
    fig = _slide("Body shape, readjust, or a real dilemma",
                 f"red-zone defenders at the pass: {o['body_shape']:.0%} body shape, {o['readjust']:.0%} readjust, "
                 f"{o['dilemma']:.0%} dilemma")
    ax = fig.add_axes((0.2, 0.13, 0.74, 0.6))
    plot_categories(ax, OUTPUTS)
    ax.set_title("", loc="left")
    return _save(fig, path)


def slide_forest(path: Path) -> Path:
    h3 = _json("h3.json")
    lo, hi = h3["ci95_gee"]
    fig = _slide("Does it cost passes? Not measurable on 20 matches",
                 f"pre-registered odds ratio {h3['or_red_vs_green']:.2f} (95 % CI {lo:.2f}–{hi:.2f}): "
                 "an honest null that needs SkillCorner's full catalogue")
    ax = fig.add_axes((0.25, 0.14, 0.62, 0.64))
    plot_impact_forest(ax, OUTPUTS)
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
    bg, fg, green = "#151a18", "#e6ebe8", "#7fd19b"
    fig = plt.figure(figsize=SLIDE_IN, dpi=DPI, facecolor=bg)
    fig.text(0.05, 0.92, "Open source: new columns for every SkillCorner match", fontsize=15, weight="bold",
             color=fg, va="top")
    fig.text(0.05, 0.78, f"$ ballyouman annotate --matches {match_id} --out runs.csv", fontsize=10.5,
             family="monospace", color=green, va="top")
    fig.text(0.05, 0.71, f"{len(df)} rows ({n_runs} runs, 1 match) -> runs.csv", fontsize=10.5,
             family="monospace", color=fg, va="top")
    fig.text(0.05, 0.58, table, fontsize=10, family="monospace", color=fg, va="top")
    footer = "MIT licence  ·  pip install -e .  ·  works with any kloppy tracking dataset"
    if repo_url:
        footer = f"{repo_url}  ·  " + footer
    fig.text(0.05, 0.07, footer, fontsize=9.5, family="monospace", color=MUTED)
    return _save(fig, path)


def _tool(name: str = "ffmpeg") -> str:
    exe = shutil.which(name)
    if not exe:
        raise SystemExit(f"{name} not found on PATH")
    return exe


def assemble(segments: list[tuple[Path, float | None]], out: Path) -> None:
    """Concatenate clips and still slides (with a short fade-in) into one 30 fps H.264 file."""
    args, chains = [_tool(), "-y", "-loglevel", "error"], []
    for i, (p, secs) in enumerate(segments):
        if secs is None:
            args += ["-i", str(p)]
            chains.append(f"[{i}:v]scale={W}:{H},fps={FPS},setsar=1,format=yuv420p[v{i}]")
        else:
            args += ["-loop", "1", "-framerate", str(FPS), "-t", f"{secs}", "-i", str(p)]
            chains.append(f"[{i}:v]scale={W}:{H},fps={FPS},setsar=1,format=yuv420p,fade=t=in:st=0:d=0.4[v{i}]")
    concat = "".join(f"[v{i}]" for i in range(len(segments))) + f"concat=n={len(segments)}:v=1:a=0[out]"
    args += ["-filter_complex", ";".join(chains + [concat]), "-map", "[out]", "-c:v", "libx264", "-crf", "18",
             "-preset", "medium", "-movflags", "+faststart", str(out)]
    subprocess.run(args, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repo-url", help="shown on the last slide once the repository is public")
    ap.add_argument("--keep", help="also keep the individual segments in this directory")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(args.keep) if args.keep else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        makers = {
            "scene_a": lambda p: render_scene(p, **SCENE_A),
            "scene_b": lambda p: render_scene(p, **SCENE_B),
            "curve": slide_curve, "categories": slide_categories, "forest": slide_forest,
            "terminal": lambda p: slide_terminal(p, args.repo_url),
        }
        segments = []
        for name, secs in TIMELINE:
            path = work / (f"{name}.mp4" if secs is None else f"{name}.png")
            makers[name](path)
            segments.append((path, secs))
            print(f"  {name}: {path.name}")
        assemble(segments, out)
    probe = subprocess.run([_tool("ffprobe"), "-v", "error", "-show_entries",
                            "format=duration", "-of", "csv=p=0", str(out)], capture_output=True, text=True)
    dur = float(probe.stdout.strip() or "nan")
    print(f"{dur:.1f} s -> {out}")
    if not dur <= 60:
        raise SystemExit(f"video is {dur:.1f} s: the pitch must be at most 60 s")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
