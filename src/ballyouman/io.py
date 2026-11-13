"""Loaders for SkillCorner open data (match metadata, dynamic events, tracking frames).

Conventions (see docs/DATA.md):
* tracking coordinates are metres, origin at the pitch centre; event x/y are NOT used for geometry
  because they are not scaled to the pitch;
* tracking frames run at 10 fps and do not restart between periods;
* booleans in the events CSV are the strings "True"/"False"; empty means missing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import data

_FRAME_RE = re.compile(rb'"frame":\s*(\d+)')

BOOL_COLUMNS = (
    "targeted", "received", "received_in_space", "dangerous", "lead_to_shot", "lead_to_goal",
    "break_defensive_line", "push_defensive_line", "intended_run_behind", "fully_extrapolated",
)
THREAT_SUBTYPES = frozenset({"behind", "run_ahead_of_the_ball", "cross_receiver", "overlap",
                             "underlap", "pulling_half_space"})


@dataclass(frozen=True)
class MatchMeta:
    match_id: int
    players: pd.DataFrame  # player_id, team_id, number, acronym, position_group, is_gk, name
    home_team_id: int
    away_team_id: int
    home_team_side: tuple[str, ...]  # per period: "left_to_right" / "right_to_left"
    pitch_length: float
    pitch_width: float

    def team_of(self) -> dict[int, int]:
        return dict(zip(self.players.player_id, self.players.team_id))


@dataclass(frozen=True)
class Frame:
    frame: int
    period: int | None
    ball: tuple[float, float, bool] | None  # x, y, is_detected
    player_id: np.ndarray
    x: np.ndarray
    y: np.ndarray
    is_detected: np.ndarray

    def position(self, player_id: int) -> tuple[float, float] | None:
        idx = np.flatnonzero(self.player_id == player_id)
        return (float(self.x[idx[0]]), float(self.y[idx[0]])) if idx.size else None


def load_match_meta(match_id: int, data_dir: Path | None = None) -> MatchMeta:
    with open(data.match_file(match_id, "match", data_dir), encoding="utf-8") as fh:
        m = json.load(fh)
    rows = []
    for p in m["players"]:
        role = p.get("player_role") or {}
        rows.append({
            "player_id": int(p["id"]), "team_id": int(p["team_id"]), "number": p.get("number"),
            "acronym": role.get("acronym"), "position_group": role.get("position_group"),
            "is_gk": role.get("acronym") == "GK",
            "name": p.get("short_name") or p.get("last_name"),
        })
    return MatchMeta(
        match_id=match_id, players=pd.DataFrame(rows),
        home_team_id=int(m["home_team"]["id"]), away_team_id=int(m["away_team"]["id"]),
        home_team_side=tuple(m.get("home_team_side") or ()),
        pitch_length=float(m.get("pitch_length") or 105.0), pitch_width=float(m.get("pitch_width") or 68.0),
    )


def load_events(match_id: int, data_dir: Path | None = None) -> pd.DataFrame:
    ev = pd.read_csv(data.match_file(match_id, "dynamic_events", data_dir), low_memory=False)
    for col in BOOL_COLUMNS:
        if col in ev.columns:
            ev[col] = ev[col].map({True: True, False: False, "True": True, "False": False})
    ev["match_id"] = match_id
    return ev


def load_tracking_frames(match_id: int, frames: set[int] | None = None,
                         data_dir: Path | None = None) -> dict[int, Frame]:
    """Parse tracking frames (all if ``frames`` is None). Empty frames (no players) are skipped."""
    out: dict[int, Frame] = {}
    with open(data.match_file(match_id, "tracking", data_dir), "rb") as fh:
        for line in fh:
            if frames is not None:
                m = _FRAME_RE.search(line, 0, 64)
                if not m or int(m.group(1)) not in frames:
                    continue
            rec = json.loads(line)
            pdata = rec.get("player_data") or []
            if not pdata:
                continue
            b = rec.get("ball_data") or {}
            ball = (float(b["x"]), float(b["y"]), bool(b.get("is_detected"))) if b.get("x") is not None else None
            out[int(rec["frame"])] = Frame(
                frame=int(rec["frame"]), period=rec.get("period"), ball=ball,
                player_id=np.array([p["player_id"] for p in pdata], dtype=np.int64),
                x=np.array([p["x"] for p in pdata], dtype=float),
                y=np.array([p["y"] for p in pdata], dtype=float),
                is_detected=np.array([bool(p.get("is_detected")) for p in pdata]),
            )
    return out


def defended_goal_x(attacking_side: str, pitch_length: float = 105.0) -> float:
    """x of the goal defended by the team OUT of possession, given the attackers' ``attacking_side``."""
    if attacking_side == "left_to_right":
        return pitch_length / 2.0
    if attacking_side == "right_to_left":
        return -pitch_length / 2.0
    raise ValueError(f"unexpected attacking_side {attacking_side!r}")
