"""H1: does XY geometry predict pose-measured blindness, and does it generalise across matches?

Label (pose): the runner is *unseen* when he lies outside +-``phi`` of the defender's smoothed head yaw.
Scores compared on the held-out match:
* ``B0_sva``      - the split-vision angle alone (no fitting);
* ``B1_facing``   - angle between the defender's facing proxy (velocity heading if moving >= 1 m/s,
                    else the bearing to the ball) and the runner: the obvious XY baseline;
* ``placebo``     - split-vision angle towards a random other attacker (should carry little signal);
* ``M_xy``        - logistic model on XY features, fitted on the other match.
AUC uncertainty: bootstrap over possessions (cluster resampling) of the held-out match.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata

from .data import POSE_MATCH_IDS
from .geometry import angle_between_deg, split_vision_angle
from .pose import cached_orientation, smooth_yaw, tracking_to_pose_frame
from .runs import build_run_table

FEATURES = ["sva", "sva_sq", "log_dist_def_runner", "log_dist_def_ball", "facing_runner_angle"]
SMOOTH_HALF_WINDOW = 2  # pose frames (+-0.08 s)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC (ties count 1/2); NaN if a class is empty."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cluster_bootstrap_auc(scores: np.ndarray, labels: np.ndarray, clusters: np.ndarray,
                          n_boot: int = 1000, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    idx_by = {c: np.flatnonzero(clusters == c) for c in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by[c] for c in pick])
        vals.append(auc(scores[idx], labels[idx]))
    vals = np.array(vals)
    vals = vals[~np.isnan(vals)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def pose_pair_table(match_id: int, data_dir: Path | None = None, method: str = "hungarian",
                    seed: int = 7) -> pd.DataFrame:
    """Run table for one pose match with smoothed defender head yaw and placebo angle."""
    runs = build_run_table(match_id, data_dir)
    runs = runs[(runs.method == method) & runs.paired_within_max].copy()
    runs["pose_frame"] = runs.frame.astype(int).map(tracking_to_pose_frame)
    frames = {int(f) + k for f in runs.pose_frame for k in range(-SMOOTH_HALF_WINDOW, SMOOTH_HALF_WINDOW + 1)}
    ori = cached_orientation(match_id, frames, data_dir, tag="h1")
    ori = ori.set_index(["player_id"]).sort_index()
    yaws = []
    for r in runs.itertuples():
        sub = ori.loc[[r.defender_id]].reset_index() if r.defender_id in ori.index else ori.iloc[0:0].reset_index()
        yaws.append(smooth_yaw(sub, r.defender_id, r.pose_frame, SMOOTH_HALF_WINDOW))
    runs["head_yaw"] = yaws
    # placebo: angle at the defender between the ball and a random other attacker of the runner's team
    from .io import load_match_meta, load_tracking_frames
    meta = load_match_meta(match_id, data_dir)
    team_of, gk = meta.team_of(), set(meta.players.loc[meta.players.is_gk, "player_id"])
    frames_xy = load_tracking_frames(match_id, set(runs.frame.astype(int)), data_dir)
    rng = np.random.default_rng(seed)
    plac = []
    for r in runs.itertuples():
        fr = frames_xy[int(r.frame)]
        cand = [int(p) for p in fr.player_id
                if team_of.get(int(p)) == r.team_id and int(p) != r.player_id and int(p) not in gk]
        if not cand:
            plac.append(np.nan)
            continue
        ox, oy = fr.position(int(rng.choice(cand)))
        plac.append(float(split_vision_angle(r.def_x, r.def_y, r.ball_x, r.ball_y, ox, oy)))
    runs["placebo_sva"] = plac
    runs["head_runner_angle"] = angle_between_deg(runs.head_yaw, runs.bearing_def_runner)
    runs["head_ball_angle"] = angle_between_deg(runs.head_yaw, runs.bearing_def_ball)
    runs["sva_sq"] = runs.sva ** 2 / 100.0
    runs["log_dist_def_runner"] = np.log1p(runs.dist_def_runner)
    runs["log_dist_def_ball"] = np.log1p(runs.dist_def_ball)
    return runs


def _fit_logit(train: pd.DataFrame, label: str) -> sm.discrete.discrete_model.BinaryResultsWrapper:
    X = sm.add_constant(train[FEATURES].astype(float))
    return sm.Logit(train[label].astype(float), X).fit(disp=0)


def v_star(df: pd.DataFrame, label: str) -> float:
    """SVA at which P(unseen | SVA) = 0.5 in a one-variable logistic fit."""
    res = sm.Logit(df[label].astype(float), sm.add_constant(df[["sva"]].astype(float))).fit(disp=0)
    return float(-res.params["const"] / res.params["sva"])


def run_h1(data_dir: Path | None = None, phis: tuple[float, ...] = (45.0, 60.0, 90.0),
           instants: tuple[str, ...] = ("start", "pass"), n_boot: int = 1000,
           out_path: Path | None = None) -> dict:
    a_id, b_id = POSE_MATCH_IDS
    tables = {m: pose_pair_table(m, data_dir) for m in (a_id, b_id)}
    results: dict = {"coverage": {}, "h1": [], "v_star": {}, "h2": {}}
    for m, t in tables.items():
        results["coverage"][m] = {inst: {"pairs": int((t.instant == inst).sum()),
                                         "with_head_yaw": int(((t.instant == inst) & t.head_yaw.notna()).sum())}
                                  for inst in instants}
    for phi in phis:
        lab = f"unseen_{int(phi)}"
        for t in tables.values():
            t[lab] = t.head_runner_angle > phi
        for inst in instants:
            for train_id, test_id in ((a_id, b_id), (b_id, a_id)):
                tr = tables[train_id]
                te = tables[test_id]
                tr = tr[(tr.instant == inst) & tr.head_yaw.notna()].dropna(subset=FEATURES)
                te = te[(te.instant == inst) & te.head_yaw.notna()].dropna(subset=FEATURES)
                y = te[lab].to_numpy()
                clusters = te.associated_player_possession_event_id.to_numpy()
                model = _fit_logit(tr, lab)
                scores = {
                    "M_xy": model.predict(sm.add_constant(te[FEATURES].astype(float), has_constant="add")).to_numpy(),
                    "B0_sva": te.sva.to_numpy(),
                    "B1_facing": te.facing_runner_angle.to_numpy(),
                }
                pl = te.placebo_sva.to_numpy()
                row = {"phi": phi, "instant": inst, "train": train_id, "test": test_id, "n_test": len(te),
                       "unseen_rate": float(y.mean())}
                for name, s in scores.items():
                    lo, hi = cluster_bootstrap_auc(s, y, clusters, n_boot)
                    row[name] = {"auc": round(auc(s, y), 3), "ci95": [round(lo, 3), round(hi, 3)]}
                ok = ~np.isnan(pl)
                row["placebo"] = {"auc": round(auc(pl[ok], y[ok]), 3)}
                results["h1"].append(row)
            for m, t in tables.items():
                sub = t[(t.instant == inst) & t.head_yaw.notna()]
                results["v_star"][f"{m}|{inst}|phi{int(phi)}"] = round(v_star(sub, lab), 1)
    for m, t in tables.items():
        for inst in instants:
            sub = t[(t.instant == inst) & t.head_yaw.notna()]
            split = sub[sub.sva > 90]
            results["h2"][f"{m}|{inst}"] = {
                "n_split_gt90": len(split),
                "head_closer_to_ball": round(float((split.head_ball_angle < split.head_runner_angle).mean()), 3),
            }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, default=str)
    return results
