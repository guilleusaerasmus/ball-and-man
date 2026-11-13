"""Build the analysis table: one row per (off-ball run, instant, pairing method).

Instants:
* ``start``: the run's ``frame_start``;
* ``pass``: ``frame_end`` of the associated player possession (when the carrier releases the ball).
Runs are joined to possessions by ``associated_player_possession_event_id`` (never by frame window:
most runs start before or after the possession window).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import angle_between_deg, bearing_deg, split_vision_angle
from .io import THREAT_SUBTYPES, defended_goal_x, load_events, load_match_meta, load_tracking_frames
from .pairing import hungarian_pairs, nearest_defender, nearest_goal_side_defender
from .responsibility import collectively_unwatched, zonal_responsible

VELOCITY_LAG = 2  # tracking frames (0.2 s) used for finite-difference velocity
MAX_PAIR_DISTANCE_M = 15.0
PAIRING_METHODS = ("hungarian", "nearest", "nearest_goal_side", "zonal")

RUN_COLUMNS = ["event_id", "player_id", "team_id", "event_subtype", "frame_start", "frame_end", "period",
               "attacking_side", "targeted", "received", "received_in_space", "dangerous", "xthreat",
               "lead_to_shot", "lead_to_goal", "xpass_completion", "speed_avg", "n_simultaneous_runs", "third_start",
               "channel_start", "team_out_of_possession_phase_type", "associated_player_possession_event_id"]
POSSESSION_COLUMNS = {"frame_end": "pp_frame_end", "possession_epv_for_start": "pp_epv_start",
                      "overall_pressure_start": "pp_pressure_start", "player_id": "pp_carrier_id"}


def _runs_with_possession(ev: pd.DataFrame) -> pd.DataFrame:
    runs = ev.loc[ev.event_type == "off_ball_run", [c for c in RUN_COLUMNS if c in ev.columns]].copy()
    pp = ev.loc[ev.event_type == "player_possession",
                ["event_id"] + [c for c in POSSESSION_COLUMNS if c in ev.columns]].rename(
        columns={"event_id": "associated_player_possession_event_id", **POSSESSION_COLUMNS})
    runs = runs.merge(pp, on="associated_player_possession_event_id", how="left", validate="many_to_one")
    runs["is_threat"] = runs.event_subtype.isin(THREAT_SUBTYPES)
    return runs


def build_run_table(match_id: int, data_dir: Path | None = None,
                    methods: tuple[str, ...] = PAIRING_METHODS) -> pd.DataFrame:
    meta = load_match_meta(match_id, data_dir)
    team_of = meta.team_of()
    gk = set(meta.players.loc[meta.players.is_gk, "player_id"])
    runs = _runs_with_possession(load_events(match_id, data_dir))

    instants = {"start": runs.frame_start.to_numpy()}
    if "pp_frame_end" in runs:
        instants["pass"] = runs.pp_frame_end.to_numpy()
    need: set[int] = set()
    for arr in instants.values():
        for f in arr[~pd.isna(arr)].astype(int):
            need.update((int(f), int(f) - VELOCITY_LAG))
    frames = load_tracking_frames(match_id, need, data_dir)

    out = []
    for i, run in enumerate(runs.itertuples(index=False)):
        rid, team = int(run.player_id), int(run.team_id)
        goal_x = defended_goal_x(run.attacking_side, meta.pitch_length)
        for instant, arr in instants.items():
            f = arr[i]
            if pd.isna(f) or int(f) not in frames:
                continue
            fr, prev = frames[int(f)], frames.get(int(f) - VELOCITY_LAG)
            if fr.ball is None or fr.position(rid) is None:
                continue
            bx, by, ball_det = fr.ball
            rx, ry = fr.position(rid)
            team_arr = np.array([team_of.get(int(p), -1) for p in fr.player_id])
            is_gk = np.isin(fr.player_id, list(gk))
            dmask = (team_arr != team) & (team_arr != -1) & ~is_gk
            amask = (team_arr == team) & ~is_gk
            d_ids, dx, dy = fr.player_id[dmask], fr.x[dmask], fr.y[dmask]
            pairs = {}
            if "hungarian" in methods:
                pairs["hungarian"] = hungarian_pairs(fr.player_id[amask], fr.x[amask], fr.y[amask],
                                                     d_ids, dx, dy, goal_x).get(rid)
            if "nearest" in methods:
                pairs["nearest"] = nearest_defender(rx, ry, d_ids, dx, dy)
            if "nearest_goal_side" in methods:
                pairs["nearest_goal_side"] = nearest_goal_side_defender(rx, ry, d_ids, dx, dy, goal_x)
            zonal_rule = "none"
            if "zonal" in methods:
                man_pick = pairs.get("hungarian") if "hungarian" in pairs else hungarian_pairs(
                    fr.player_id[amask], fr.x[amask], fr.y[amask], d_ids, dx, dy, goal_x).get(rid)
                pairs["zonal"], zonal_rule = zonal_responsible(rx, ry, d_ids, dx, dy, goal_x, man_pick)
            unwatched, n_cand = collectively_unwatched(rx, ry, bx, by, dx, dy, goal_x)
            for method, did in pairs.items():
                if did is None:
                    continue
                k = int(np.flatnonzero(fr.player_id == did)[0])
                px, py = fr.x[k], fr.y[k]
                d_speed, d_heading = np.nan, np.nan
                r_speed = np.nan
                if prev is not None:
                    pp = prev.position(did)
                    if pp is not None:
                        vx, vy = (px - pp[0]) / (VELOCITY_LAG / 10), (py - pp[1]) / (VELOCITY_LAG / 10)
                        d_speed, d_heading = float(np.hypot(vx, vy)), float(np.degrees(np.arctan2(vy, vx)))
                    rp = prev.position(rid)
                    if rp is not None:
                        r_speed = float(np.hypot(rx - rp[0], ry - rp[1]) / (VELOCITY_LAG / 10))
                b_db = float(bearing_deg(px, py, bx, by))
                b_dr = float(bearing_deg(px, py, rx, ry))
                facing = d_heading if (not np.isnan(d_speed) and d_speed >= 1.0) else b_db
                out.append({
                    **run._asdict(), "instant": instant, "frame": int(f), "method": method,
                    "defender_id": did, "def_x": px, "def_y": py, "runner_x": rx, "runner_y": ry,
                    "ball_x": bx, "ball_y": by, "goal_x": goal_x,
                    "sva": float(split_vision_angle(px, py, bx, by, rx, ry)),
                    "dist_def_runner": float(np.hypot(px - rx, py - ry)),
                    "dist_def_ball": float(np.hypot(px - bx, py - by)),
                    "dist_runner_ball": float(np.hypot(rx - bx, ry - by)),
                    "dist_runner_goal": float(np.hypot(goal_x - rx, ry)),
                    "bearing_def_ball": b_db, "bearing_def_runner": b_dr,
                    "def_speed": d_speed, "def_heading": d_heading, "runner_speed": r_speed,
                    "facing_runner_angle": float(angle_between_deg(facing, b_dr)),
                    "def_detected": bool(fr.is_detected[k]),
                    "runner_detected": bool(fr.is_detected[int(np.flatnonzero(fr.player_id == rid)[0])]),
                    "ball_detected": ball_det,
                    "paired_within_max": float(np.hypot(px - rx, py - ry)) <= MAX_PAIR_DISTANCE_M,
                    "zonal_rule": zonal_rule if method == "zonal" else None,
                    "team_unwatched": unwatched, "n_candidate_defenders": n_cand,
                })
    df = pd.DataFrame(out)
    df.insert(0, "match_id", match_id)
    return df
