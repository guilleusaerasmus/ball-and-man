import numpy as np
import pandas as pd

from ballyouman.annotate import load_unseen_model, p_runner_unseen


def _pairs(sva):
    n = len(sva)
    return pd.DataFrame({"instant": ["pass"] * n, "sva": sva, "dist_def_runner": [5.0] * n,
                         "dist_def_ball": [20.0] * n, "facing_runner_angle": [90.0] * n})


def test_packaged_model_is_complete():
    m = load_unseen_model()
    assert set(m["instants"]) == {"start", "pass"}
    for spec in m["instants"].values():
        assert set(spec["coef"]) == {"const", *m["features"]}


def test_p_unseen_rises_with_split_vision_angle():
    p = p_runner_unseen(_pairs([20.0, 68.0, 120.0, 170.0]), load_unseen_model())
    assert np.all(np.diff(p) > 0)
    assert p[0] < 0.2 and p[-1] > 0.9


def test_p_unseen_missing_features_stay_missing():
    t = _pairs([30.0, 100.0])
    t.loc[0, "facing_runner_angle"] = np.nan
    p = p_runner_unseen(t, load_unseen_model())
    assert np.isnan(p[0]) and not np.isnan(p[1])
