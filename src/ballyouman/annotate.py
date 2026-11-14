"""New event columns for any match with tracking: does the responsible defender see ball and runner?

One row per off-ball run and instant (``start``, ``pass``), keyed by SkillCorner's ``event_id``:

* ``defender_id``, ``responsibility_rule`` ("lane" on the last line, "man" in front of it) and
  ``dist_def_runner`` (the analyses keep pairs within 15 m);
* ``split_vision_angle`` (degrees) and ``zone`` (green / amber / red; thresholds frozen after H1);
* ``p_runner_unseen``: probability that the runner is outside the defender's head cone (±60°), from a
  tracking-only logistic model calibrated on the two body-pose matches (``unseen_model.json``);
* ``correction_distance_m`` and ``correction_category`` (pass instant, red zone only);
* ``collectively_unwatched``: no defender who could intervene can see both ball and runner.

Only tracking and events are needed, so it runs on every SkillCorner match, not just the pose ones.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .runs import build_run_table
from .zones import RED, correction_category, correction_distance, zone

UNSEEN_MODEL_FILE = Path(__file__).with_name("unseen_model.json")
V_STAR = {"start": 59.0, "pass": 68.0}  # frozen after H1 (docs/PREREGISTRATION.md)
FEATURES = ["sva", "sva_sq", "log_dist_def_runner", "log_dist_def_ball", "facing_runner_angle"]
COLUMNS = ["match_id", "event_id", "instant", "frame", "player_id", "event_subtype", "is_threat", "defender_id",
           "responsibility_rule", "dist_def_runner", "split_vision_angle", "zone", "p_runner_unseen", "correction_distance_m",
           "correction_category", "collectively_unwatched"]


def _features(t: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"sva": t.sva, "sva_sq": t.sva ** 2 / 100.0,
                         "log_dist_def_runner": np.log1p(t.dist_def_runner),
                         "log_dist_def_ball": np.log1p(t.dist_def_ball),
                         "facing_runner_angle": t.facing_runner_angle}, index=t.index).astype(float)


def fit_unseen_model(data_dir: Path | None = None, phi: float = 60.0, out_path: Path | None = None) -> dict:
    """Pool both pose matches and fit the tracking-only model of pose-measured 'unseen', per instant."""
    from .data import POSE_MATCH_IDS
    from .models import pose_pair_table

    t = pd.concat([pose_pair_table(m, data_dir) for m in POSE_MATCH_IDS], ignore_index=True)
    t = t[t.head_yaw.notna()].dropna(subset=FEATURES)
    model: dict = {"phi": phi, "features": FEATURES, "trained_on": list(POSE_MATCH_IDS), "pairing": "hungarian",
                   "instants": {}}
    for inst, g in t.groupby("instant"):
        res = sm.Logit((g.head_runner_angle > phi).astype(float), sm.add_constant(_features(g))).fit(disp=0)
        model["instants"][inst] = {"n": len(g), "coef": {k: float(v) for k, v in res.params.items()}}
    if out_path is not None:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(model, fh, indent=2)
    return model


def load_unseen_model(path: Path = UNSEEN_MODEL_FILE) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def p_runner_unseen(t: pd.DataFrame, model: dict) -> np.ndarray:
    out = np.full(len(t), np.nan)
    X = _features(t)
    for inst, spec in model["instants"].items():
        m = (t.instant == inst).to_numpy() & X.notna().all(axis=1).to_numpy()
        coef = spec["coef"]
        eta = coef["const"] + sum(coef[f] * X.loc[m, f].to_numpy() for f in model["features"])
        out[m] = 1.0 / (1.0 + np.exp(-eta))
    return out


def annotate_runs(match_id: int, data_dir: Path | None = None, method: str = "zonal",
                  model: dict | None = None) -> pd.DataFrame:
    t = build_run_table(match_id, data_dir, methods=(method,)).reset_index(drop=True)
    model = model or load_unseen_model()
    t["split_vision_angle"] = t.sva
    t["zone"] = [str(zone(s, V_STAR[i])) for s, i in zip(t.sva, t.instant)]
    t["p_runner_unseen"] = p_runner_unseen(t, model)
    t["responsibility_rule"] = t.zonal_rule if method == "zonal" else method
    dist, cat = [], []
    for r in t.itertuples():
        if r.instant != "pass" or r.zone != RED:
            dist.append(np.nan)
            cat.append(None)
            continue
        d = correction_distance(r.def_x, r.def_y, r.ball_x, r.ball_y, r.runner_x, r.runner_y, r.goal_x)[0]
        dist.append(d)
        cat.append(correction_category(d, (r.pp_frame_end - r.frame_start) / 10.0))
    t["correction_distance_m"] = dist
    t["correction_category"] = cat
    t["collectively_unwatched"] = t.team_unwatched
    return t[COLUMNS]
