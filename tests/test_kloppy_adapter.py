"""kloppy adapter: cross-checked against the package's own run table on a real SkillCorner frame."""

import numpy as np
import pytest

pytest.importorskip("kloppy")

from ballyouman.data import match_file
from ballyouman.kloppy_adapter import frame_split_vision
from ballyouman.runs import build_run_table

MATCH = 1925299


@pytest.mark.skipif(not match_file(MATCH, "tracking").is_file(), reason="open data not downloaded")
def test_matches_run_table_sva():
    from kloppy import skillcorner

    row = build_run_table(MATCH, methods=("hungarian",)).query("instant == 'pass'").iloc[0]
    ds = skillcorner.load(meta_data=str(match_file(MATCH, "match")), raw_data=str(match_file(MATCH, "tracking")),
                          limit=int(row.frame) + 5, coordinates="skillcorner")
    frame = next(f for f in ds.frames if f.frame_id == int(row.frame))
    team = next(t for t in ds.metadata.teams if str(t.team_id) == str(int(row.team_id)))
    df = frame_split_vision(frame, team, ds.metadata.pitch_dimensions)
    pair = df[(df.defender_id.astype(str) == str(int(row.defender_id)))
              & (df.attacker_id.astype(str) == str(int(row.player_id)))]
    assert len(pair) == 1
    assert np.isclose(pair.split_vision_angle.iloc[0], row.sva, atol=0.5)
    assert pair.inside_thales_circle.iloc[0] == (row.sva > 90)
