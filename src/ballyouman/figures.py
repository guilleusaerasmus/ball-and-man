"""README figures.

Figure 1 (``fig1_split_vision.png``):
  A. one real red-zone scene from a body-pose match: Thales circle of the ball-runner segment, the
     defender's head cone measured from pose, and the smallest correction that restores split vision;
  B. pose-measured P(runner unseen | SVA) in both pose matches, with the frozen zone thresholds.
Figure 2 (``fig2_impact.png``):
  A. effect estimates (odds ratios, 95 % CI) of the primary and secondary impact analyses;
  B. coaching categories for red-zone defenders, by run subtype.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.patches import Circle, FancyArrowPatch, Wedge
from matplotlib.ticker import NullFormatter
from mplsoccer import Pitch

from .data import POSE_MATCH_IDS
from .impact import V_STAR_PASS
from .io import load_match_meta, load_tracking_frames
from .models import pose_pair_table
from .zones import correction_distance

# Scene chosen on 2026-11-14 among 7 pose-match red-zone, fixable, head-measured threat runs
FIG1_SCENE = (1996435, "1_363")
PHI = 60.0
INK, MUTED, GRID = "#1d2522", "#6b7570", "#d9dfdc"
ATT, DEF, RED, GREEN, AMBER = "#d1495b", "#2e6f95", "#c2412d", "#2c8a57", "#b97f07"
SUBTYPE_LABEL = {"behind": "in behind", "run_ahead_of_the_ball": "ahead of the ball",
                 "cross_receiver": "cross receiver", "overlap": "overlap", "underlap": "underlap",
                 "pulling_half_space": "half-space"}


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)


def _scene_row(pose_tables: dict[int, pd.DataFrame], match_id: int, event_id: str) -> pd.Series:
    t = pose_tables[match_id]
    r = t[(t.event_id == event_id) & (t.instant == "pass")]
    if r.empty:
        raise ValueError(f"scene {match_id}/{event_id} not found at pass time")
    return r.iloc[0]


def plot_scene_panel(ax, r: pd.Series, data_dir: Path | None = None) -> None:
    mid, f = int(r.match_id), int(r.frame)
    meta = load_match_meta(mid, data_dir)
    team_of = meta.team_of()
    frames = load_tracking_frames(mid, set(range(f - 20, f + 1, 2)), data_dir)
    pitch = Pitch(pitch_type="skillcorner", pitch_length=meta.pitch_length, pitch_width=meta.pitch_width,
                  line_color="#aab4af", pitch_color="white", linewidth=1)
    pitch.draw(ax=ax)
    rid, did = int(r.player_id), int(r.defender_id)
    bx, by, rx, ry, dx, dy = r.ball_x, r.ball_y, r.runner_x, r.runner_y, r.def_x, r.def_y
    # runner trail over the last 2 s
    trail = [frames[k].position(rid) for k in sorted(frames) if frames[k].position(rid)]
    if len(trail) > 1:
        tx, ty = zip(*trail)
        ax.plot(tx, ty, color=ATT, lw=1.2, ls=":", zorder=3)
    fr = frames[f]
    for pid, x, y in zip(fr.player_id, fr.x, fr.y):
        if int(pid) in (rid, did):
            continue
        ax.scatter(x, y, s=34, c=ATT if team_of.get(int(pid)) == int(r.team_id) else DEF, alpha=0.35,
                   lw=0, zorder=3)
    # Thales circle: inside it, the defender cannot have ball and runner in the same view
    cx, cy, rad = (bx + rx) / 2, (by + ry) / 2, np.hypot(rx - bx, ry - by) / 2
    ax.add_patch(Circle((cx, cy), rad, fc=RED, alpha=0.07, lw=0, zorder=1))
    ax.add_patch(Circle((cx, cy), rad, fc="none", ec=RED, lw=1.4, zorder=2))
    # head cone from body pose (+-60 deg around head yaw)
    ax.add_patch(Wedge((dx, dy), 8.5, r.head_yaw - PHI, r.head_yaw + PHI, fc=DEF, alpha=0.16, lw=0, zorder=2))
    hy = np.radians(r.head_yaw)
    ax.text(dx + 5.5 * np.cos(hy), dy + 5.5 * np.sin(hy), f"head view\n(pose, ±{int(PHI)}°)", ha="center",
            va="center", fontsize=7.5, color=DEF, zorder=8)
    ax.plot([dx, bx], [dy, by], color=MUTED, lw=0.8, ls="--", zorder=3)
    ax.plot([dx, rx], [dy, ry], color=MUTED, lw=0.8, ls="--", zorder=3)
    dist, px, py = correction_distance(dx, dy, bx, by, rx, ry, r.goal_x)
    if not np.isnan(px) and dist > 0:
        ax.add_patch(FancyArrowPatch((dx, dy), (px, py), arrowstyle="-|>", mutation_scale=11, color=INK,
                                     lw=1.4, zorder=7))
        ax.scatter(px, py, s=110, facecolors="white", edgecolors=DEF, linewidths=1.6, ls="--", zorder=6)
    ax.scatter(rx, ry, s=120, c=ATT, edgecolors=INK, linewidths=1.4, zorder=6)
    ax.scatter(dx, dy, s=120, c=DEF, edgecolors=INK, linewidths=1.4, zorder=6)
    ax.scatter(bx, by, s=55, c="white", edgecolors=INK, linewidths=1.4, zorder=7)
    def label(text: str, x: float, y: float, fx: float, fy: float, **kw) -> None:
        """Annotate (x, y) with the text pushed away from (fx, fy), so key labels never overlap."""
        v = np.array([x - fx, y - fy])
        v = v / (np.linalg.norm(v) or 1.0) * 13.0
        ax.annotate(text, (x, y), xytext=(float(v[0]), float(v[1])), textcoords="offset points", zorder=8,
                    ha="left" if v[0] >= 0 else "right", va="bottom" if v[1] >= 0 else "top",
                    **{"color": INK, "fontsize": 8.5, **kw})

    label("runner", rx, ry, dx, dy, weight="bold")
    label("defender", dx, dy, rx, ry, weight="bold")
    label("ball", bx, by, cx, cy)
    if not np.isnan(px) and dist > 0:
        label(f"{dist:.1f} m restores\nsplit vision", px, py, dx, dy, color=DEF, fontsize=8)
    ang = np.radians(-60)
    ax.annotate("cannot see both\ninside this circle", (cx + rad * np.cos(ang), cy + rad * np.sin(ang)),
                xytext=(8, -2), textcoords="offset points", fontsize=8, color=RED, va="top", zorder=8)
    m = np.mean([[bx, by], [rx, ry], [dx, dy]], axis=0)
    half = max(rad + 5, 11)
    ax.set_xlim(m[0] - half * 1.25, m[0] + half * 1.25)
    ax.set_ylim(m[1] - half * 0.85, m[1] + half * 0.85)
    arrow = "attacking →" if r.goal_x > 0 else "← attacking"
    ax.text(0.02, 0.03, f"{arrow}   SVA {r.sva:.0f}°   head-to-runner {r.head_runner_angle:.0f}°",
            transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.set_title("A  A real pass: the runner is behind the defender's gaze", loc="left", fontsize=10,
                 color=INK, weight="bold")


def plot_unseen_curve(ax, pose_tables: dict[int, pd.DataFrame]) -> None:
    ax.axvspan(0, V_STAR_PASS, color=GREEN, alpha=0.07, lw=0)
    ax.axvspan(V_STAR_PASS, 90, color=AMBER, alpha=0.09, lw=0)
    ax.axvspan(90, 180, color=RED, alpha=0.07, lw=0)
    bins = np.arange(0, 181, 15)
    grid = np.linspace(0, 180, 200)
    for (mid, t), mk, ls in zip(pose_tables.items(), ("o", "s"), ("-", "--")):
        s = t[(t.instant == "pass") & t.head_yaw.notna()]
        y = (s.head_runner_angle > PHI).astype(float)
        b = pd.cut(s.sva, bins)
        g = y.groupby(b, observed=True).agg(["mean", "size"])
        g = g[g["size"] >= 10]
        mids = [iv.mid for iv in g.index]
        se = np.sqrt(g["mean"] * (1 - g["mean"]) / g["size"])
        ax.errorbar(mids, g["mean"], yerr=1.96 * se, fmt=mk, ms=4, color=INK, alpha=0.75, lw=0.8, capsize=0,
                    zorder=4, label=f"match {mid} (n={len(s)})")
        fit = sm.Logit(y, sm.add_constant(s[["sva"]].astype(float))).fit(disp=0)
        ax.plot(grid, fit.predict(sm.add_constant(pd.DataFrame({"sva": grid}))), color=INK, ls=ls, lw=1.1,
                alpha=0.8, zorder=3)
    for x, name, c in ((V_STAR_PASS / 2, "green", GREEN), ((V_STAR_PASS + 90) / 2, "amber", AMBER),
                       (135, "red", RED)):
        ax.text(x, 1.04, name, ha="center", fontsize=8.5, color=c, weight="bold")
    ax.set_xlim(0, 180)
    ax.set_ylim(-0.02, 1.1)
    ax.set_xticks([0, 30, 60, int(V_STAR_PASS), 90, 120, 150, 180])
    ax.set_xlabel("split-vision angle at pass time (tracking only), degrees")
    ax.set_ylabel(f"runner outside head cone (±{int(PHI)}°, pose)")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    ax.set_title("B  Geometry predicts what the head sees", loc="left", fontsize=10, color=INK, weight="bold")
    _style(ax)


def make_figure1(out_path: Path, data_dir: Path | None = None) -> Path:
    pose_tables = {m: pose_pair_table(m, data_dir) for m in POSE_MATCH_IDS}
    scene_tables = {m: pose_pair_table(m, data_dir, method="zonal") for m in POSE_MATCH_IDS}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.9), gridspec_kw={"width_ratios": [1.15, 1]})
    plot_scene_panel(a, _scene_row(scene_tables, *FIG1_SCENE), data_dir)
    plot_unseen_curve(b, pose_tables)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _load_json(outputs: Path, name: str) -> dict:
    with open(outputs / name, encoding="utf-8") as fh:
        return json.load(fh)


def plot_impact_forest(a, outputs: Path) -> None:
    """Odds ratios (95 % CI) of the primary and secondary impact analyses."""
    h3, sec = _load_json(outputs, "h3.json"), _load_json(outputs, "secondary.json")
    rows = [("H3 red vs green\n(primary, pre-registered)", h3["or_red_vs_green"], h3["ci95_gee"], INK),
            ("S1 red vs green\n(zonal responsibility)", sec["S1_zonal"]["or_red_vs_green"], sec["S1_zonal"]["ci95"],
             MUTED),
            ("S2 nobody can see\nball and runner", sec["S2_team_unwatched"]["or_unwatched"],
             sec["S2_team_unwatched"]["ci95"], MUTED)]
    s4 = outputs / "s4_zonal_phi60.json"
    if s4.is_file():
        d = _load_json(outputs, s4.name)
        rows.append((f"S4 unseen by the head\n(pose, n={d['n']})", d["or_unseen"], d["ci95"], MUTED))
    ys = np.arange(len(rows))[::-1]
    for y, (_, est, ci, c) in zip(ys, rows):
        a.plot(ci, [y, y], color=c, lw=2)
        a.scatter(est, y, s=40, color=c, zorder=3)
        a.text(ci[1] * 1.04, y, f"{est:.2f} [{ci[0]:.2f}–{ci[1]:.2f}]", va="center", fontsize=8, color=c)
    a.axvline(1, color=MUTED, lw=0.8, ls="--")
    a.set_xscale("log")
    a.set_xticks([0.5, 0.75, 1, 1.5, 2, 3])
    a.set_xticklabels(["0.5", "0.75", "1", "1.5", "2", "3"])
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_yticks(ys)
    a.set_yticklabels([r[0] for r in rows], fontsize=8)
    a.set_xlabel("odds ratio of completing the pass, beyond SkillCorner xPass")
    a.set_title("A  Impact: no robust effect on 20 matches", loc="left", fontsize=10,
                color=INK, weight="bold")
    _style(a)


def plot_categories(b, outputs: Path) -> None:
    """Coaching categories of red-zone defenders at pass time, by run subtype."""
    sec = _load_json(outputs, "secondary.json")
    cats = pd.DataFrame(sec["S3_categories"]["by_subtype"]).T
    cats = cats.reindex(columns=["body_shape", "readjust", "dilemma"]).fillna(0)
    cats = cats.div(cats.sum(axis=1), axis=0)  # shares are rounded in the JSON; renormalise each bar
    cats.index = [SUBTYPE_LABEL.get(i, i) for i in cats.index]
    cats = cats.sort_values("dilemma")
    left = np.zeros(len(cats))
    for col, c, name in (("body_shape", GREEN, "body shape (≤1 m)"), ("readjust", AMBER, "readjust (1–3 m, ≥1 s)"),
                         ("dilemma", RED, "dilemma")):
        b.barh(cats.index, cats[col], left=left, color=c, alpha=0.85 if col != "dilemma" else 0.35, label=name,
               height=0.65)
        left += cats[col].to_numpy()
    b.set_xlim(0, 1)
    b.set_xlabel("share of red-zone defenders at pass time")
    b.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    b.set_title("B  How much of it is coachable?", loc="left", fontsize=10, color=INK, weight="bold", pad=22)
    b.tick_params(axis="y", labelsize=8)
    _style(b)


def make_figure2(outputs: Path, out_path: Path) -> Path:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1, 1.1]})
    plot_impact_forest(a, outputs)
    plot_categories(b, outputs)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
