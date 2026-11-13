"""Head and shoulder orientation from the SkillCorner body-pose release.

Pose runs at 25 fps and is aligned to tracking by ``pose_frame = 2.5 * tracking_frame`` (frame 0 is
shared). Joints are produced separately from XY tracking and exist only for players detected on
screen; ``joints`` is null otherwise. The ``z`` coordinate is relative to the player and is not used.

Head yaw = planar direction from the ear midpoint to the nose. With ears only ~18 cm apart and joint
errors of ~7 cm, single-frame yaw is noisy: use :func:`smooth_yaw` (circular mean over a short window).
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .geometry import wrap_deg

POSE_PER_TRACKING_FRAME = 2.5
POSE_FPS = 25
MAX_JOINT_ERR_CM = 15.0
MIN_NOSE_OFFSET_M = 0.03
_FRAME_RE = re.compile(rb'"frame":\s*(\d+)')


def tracking_to_pose_frame(tracking_frame: int) -> int:
    """Nearest pose frame for a tracking frame (odd tracking frames fall on .5 and are rounded up)."""
    return math.floor(tracking_frame * POSE_PER_TRACKING_FRAME + 0.5)


def _joint(j: dict, name: str, max_err: float) -> tuple[float, float] | None:
    p = j.get(name)
    if not p or p.get("xyz") is None or p.get("p90_mae_cm", 1e9) > max_err:
        return None
    return float(p["xyz"][0]), float(p["xyz"][1])


def head_yaw(joints: dict, max_err_cm: float = MAX_JOINT_ERR_CM) -> tuple[float, bool] | None:
    """(yaw_deg, used_fallback) from ear midpoint -> nose; falls back to eye midpoint -> nose."""
    nose = _joint(joints, "nose", max_err_cm)
    if nose is None:
        return None
    for left, right, fallback in (("lEar", "rEar", False), ("lEye", "rEye", True)):
        a, b = _joint(joints, left, max_err_cm), _joint(joints, right, max_err_cm)
        if a is None or b is None:
            continue
        mx, my = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
        dx, dy = nose[0] - mx, nose[1] - my
        if math.hypot(dx, dy) >= MIN_NOSE_OFFSET_M:
            return math.degrees(math.atan2(dy, dx)), fallback
    return None


def shoulder_yaw(joints: dict, max_err_cm: float = MAX_JOINT_ERR_CM) -> float | None:
    """Torso heading as in SkillCorner's tutorial: shoulder axis rotated +90 deg; width 0.15-0.60 m."""
    a, b = _joint(joints, "lShoulder", max_err_cm), _joint(joints, "rShoulder", max_err_cm)
    if a is None or b is None:
        return None
    fx, fy = -(b[1] - a[1]), b[0] - a[0]
    if not 0.15 <= math.hypot(fx, fy) <= 0.60:
        return None
    return math.degrees(math.atan2(fy, fx))


def extract_orientation(match_id: int, pose_frames: set[int] | None = None,
                        data_dir: Path | None = None) -> pd.DataFrame:
    """Stream the pose zip and return one row per (pose_frame, player) with joints.

    Columns: pose_frame, player_id, x, y, head_yaw, head_fallback, shoulder_yaw.
    ``head_yaw`` / ``shoulder_yaw`` are NaN when gating fails.
    """
    rows = []
    with zipfile.ZipFile(data.pose_file(match_id, data_dir)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".jsonl"))
        with zf.open(name) as fh:
            for line in fh:
                if pose_frames is not None:
                    m = _FRAME_RE.search(line, 0, 64)
                    if not m or int(m.group(1)) not in pose_frames:
                        continue
                rec = json.loads(line)
                f = int(rec["frame"])
                for p in rec.get("player_data") or []:
                    j = p.get("joints")
                    if not j:
                        continue
                    hy = head_yaw(j)
                    sy = shoulder_yaw(j)
                    rows.append((f, int(p["player_id"]), p.get("x"), p.get("y"),
                                 hy[0] if hy else np.nan, bool(hy and hy[1]),
                                 sy if sy is not None else np.nan))
    return pd.DataFrame(rows, columns=["pose_frame", "player_id", "x", "y", "head_yaw", "head_fallback",
                                       "shoulder_yaw"])


def cached_orientation(match_id: int, pose_frames: set[int], data_dir: Path | None = None,
                       tag: str = "runs") -> pd.DataFrame:
    """:func:`extract_orientation` with a parquet cache keyed by ``tag``; re-extracts if frames are missing."""
    cache = (data_dir or data.default_data_dir()) / "cache" / f"pose_{match_id}_{tag}.parquet"
    frames_file = cache.with_suffix(".frames.json")
    if cache.is_file() and frames_file.is_file():
        with open(frames_file, encoding="utf-8") as fh:
            done = set(json.load(fh))
        if pose_frames <= done:
            df = pd.read_parquet(cache)
            return df[df.pose_frame.isin(pose_frames)].reset_index(drop=True)
    df = extract_orientation(match_id, pose_frames, data_dir)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    with open(frames_file, "w", encoding="utf-8") as fh:
        json.dump(sorted(pose_frames), fh)
    return df


def smooth_yaw(df: pd.DataFrame, player_id: int, pose_frame: int, half_window: int = 2,
               min_valid: int = 3, column: str = "head_yaw") -> float:
    """Circular mean of ``column`` for one player over pose_frame +- half_window (NaN if too few valid)."""
    sel = df[(df.player_id == player_id) & df.pose_frame.between(pose_frame - half_window,
                                                                  pose_frame + half_window)][column]
    vals = sel.dropna().to_numpy()
    if vals.size < min_valid:
        return float("nan")
    a = np.radians(vals)
    return float(wrap_deg(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))))
