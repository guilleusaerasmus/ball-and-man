# Data: what we use and the traps we handle

Only the official open data of the Analytics Cup 2.0 is used. Nothing from it is committed to this repository; `ballyouman download` (or `reproduce`) fetches it at run time.

| Source | Content | Pinned version | Used for |
|---|---|---|---|
| [SkillCorner/opendata](https://github.com/SkillCorner/opendata) | 20 A-League 2024/25 matches: broadcast tracking (10 fps), dynamic events v3, match metadata | commit `4340d27` (2026-09-14) | everything |
| [SkillCorner/opendata-bodypose](https://huggingface.co/datasets/SkillCorner/opendata-bodypose) | 3D body pose, 25 fps, matches 1925299 and 1996435 | revision `a62e1ec` | calibration (H1, H2, S4) |

Every file is checked after download: the size and JSON/CSV validity for tracking and events, and sha256 for pose. Downloads are atomic (`.part` file, then rename), so an interrupted run never leaves a corrupt file behind.

## Traps, and how the code handles them

| # | Trap | Handling (module) |
|---|---|---|
| 1 | Tracking files are in Git LFS: the `raw.githubusercontent.com` URL returns a 133-byte pointer | Download from `media.githubusercontent.com`; pointer detection (`data`) |
| 2 | Off-ball runs only exist when the runner is a passing option, on screen and in open play: no set pieces | Claims are conditional: "given a viable run…" |
| 3 | Event `x`/`y` are not in pitch metres | Positions always come from the tracking frame (`runs`) |
| 4 | A run starts before the pass; 63 % of runs start outside their possession window | Join by `associated_player_possession_event_id`, measure at two instants: run start and pass (`runs`) |
| 5 | Attacking direction flips at half-time | Defended goal from `attacking_side` per event; checked: the defending goalkeeper is on the defended-goal side in 496/496 cases (`io`) |
| 6 | EPV, pressure and xPass live on the possession row, not the run row | Explicit join, missing values kept as missing (`runs`) |
| 7 | Booleans are stored as text; empty means missing | Explicit parser (`io`) |
| 8 | No goalkeeper flag | `player_role.acronym == "GK"`; goalkeepers are never paired (`io`) |
| 9 | 22 % of tracking frames have no players | Frames without ball or runner are excluded and counted |
| 10 | Pose exists mostly near the ball (camera view) | Our population (runs near the ball) is where pose exists; coverage is reported |
| 11 | Head-yaw noise | Joint error p90 ≤ 15 cm, nose offset ≥ 3 cm, ear-midpoint → nose, circular mean over ±2 pose frames (`pose`) |
| 12 | Head is not gaze: eyes can rotate about 15–20° without the head | Fields of view of ±45°, ±60° (primary) and ±90° |
| 13 | Pose runs at 25 fps, tracking at 10 fps, and pose timestamps cannot align them | Alignment by frame only: `pose_frame = floor(2.5 × frame + 0.5)` (`pose`) |
| 14 | Windows default encoding breaks `match.json` (accented names) | Always `encoding="utf-8"`; CI runs on Windows |
| 15 | Data was refreshed upstream (v3, Sep 2026) | Commit and revision pinned (`data`) |

## Numbers (20 matches)
- 9,898 off-ball runs in the events, of which 9,892 are measurable (ball and runner present in the tracking frame at run start or pass).
- 5,229 threat runs (5,223 measurable): `behind`, `run_ahead_of_the_ball`, `cross_receiver`, `overlap`, `underlap` and `pulling_half_space`.
- About 89 % of runs have the runner camera-detected; only 6 % have the runner more than 30 m from the ball.
- 1,673 targeted threat runs with a responsible defender within 15 m at pass time (the H3 population).
