"""Split vision for any kloppy ``TrackingDataset`` (SkillCorner, Metrica, Tracab, Second Spectrum, ...).

The run-level analysis of this package needs SkillCorner's dynamic events, but the geometry does not:
for one tracking frame, :func:`frame_split_vision` returns the split-vision angle of every defender
towards every attacker, so any provider supported by kloppy gets the same metric.

    from kloppy import skillcorner
    ds = skillcorner.load(meta_data="match.json", raw_data="tracking.jsonl")
    df = frame_split_vision(ds.frames[1000], attacking_team=ds.metadata.teams[0],
                            pitch_dimensions=ds.metadata.pitch_dimensions)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .geometry import split_vision_angle

COLUMNS = ["frame_id", "defender_id", "attacker_id", "split_vision_angle", "inside_thales_circle",
           "dist_def_attacker", "dist_def_ball"]


def _is_goalkeeper(player) -> bool:
    pos = getattr(player, "starting_position", None)
    if pos is None:
        return False
    from kloppy.domain import PositionType

    return pos == PositionType.Goalkeeper or (hasattr(pos, "is_subtype_of")
                                              and pos.is_subtype_of(PositionType.Goalkeeper))


def _metric(point, pitch_dimensions):
    """Point in metres: unchanged for metric pitches, else mapped to a standard IFAB pitch."""
    from kloppy.domain import Unit

    if pitch_dimensions is None or pitch_dimensions.unit == Unit.METERS:
        return float(point.x), float(point.y)
    m = pitch_dimensions.to_metric_base(point, pitch_length=pitch_dimensions.pitch_length or 105.0,
                                        pitch_width=pitch_dimensions.pitch_width or 68.0)
    return float(m.x), float(m.y)


def frame_split_vision(frame, attacking_team, pitch_dimensions=None,
                       include_goalkeepers: bool = False) -> pd.DataFrame:
    """One row per (defender, attacker) pair in a kloppy ``Frame``; empty if the ball is missing."""
    if frame.ball_coordinates is None:
        return pd.DataFrame(columns=COLUMNS)
    bx, by = _metric(frame.ball_coordinates, pitch_dimensions)
    att, dfn = [], []
    for player, pdata in frame.players_data.items():
        if pdata.coordinates is None or (not include_goalkeepers and _is_goalkeeper(player)):
            continue
        x, y = _metric(pdata.coordinates, pitch_dimensions)
        (att if player.team == attacking_team else dfn).append((player.player_id, x, y))
    if not att or not dfn:
        return pd.DataFrame(columns=COLUMNS)
    a_id, ax, ay = (np.array(v) for v in zip(*att))
    d_id, dx, dy = (np.array(v) for v in zip(*dfn))
    DX, AX = np.meshgrid(dx, ax, indexing="ij")
    DY, AY = np.meshgrid(dy, ay, indexing="ij")
    sva = split_vision_angle(DX, DY, bx, by, AX, AY)
    return pd.DataFrame({
        "frame_id": frame.frame_id,
        "defender_id": np.repeat(d_id, len(a_id)),
        "attacker_id": np.tile(a_id, len(d_id)),
        "split_vision_angle": sva.ravel(),
        "inside_thales_circle": (sva > 90).ravel(),
        "dist_def_attacker": np.hypot(DX - AX, DY - AY).ravel(),
        "dist_def_ball": np.hypot(DX - bx, DY - by).ravel(),
    }, columns=COLUMNS)
