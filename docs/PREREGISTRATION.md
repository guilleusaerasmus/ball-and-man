# Pre-registration — Ball-You-Man

Draft v0.1, written 2026-11-13 **before** any modelled outcome analysis. Will be frozen in a git commit before the H3 code is run.

## Transparency note: what had been looked at before this document
- **Pose match 1925299** (exploration on 12–13 Nov 2026):
  - head-yaw coverage;
  - SVA vs pose-measured blindness (AUC ≈ 0.90);
  - V\* estimates;
  - head priority to the ball;
  - one crude split of `dangerous` by zone.
- **All 20 matches** (13 Nov 2026): crude, unadjusted rates of `received`, `dangerous` and `targeted` by zone (green / amber / red), at run start and at pass time.
  - Lesson: `dangerous` rises with SVA, and that is largely by construction, because runs in behind put the defender between ball and runner.
  - Consequence: `dangerous` and `xthreat` are **not** used as impact outcomes.

No model with covariates, no test, and nothing on H3 or H4 had been estimated.

## Definitions (fixed)
- **Unit**: (off-ball run, responsible defender) at two instants. `start` = the run's `frame_start`. `pass` = `frame_end` of the associated player possession, joined by `associated_player_possession_event_id`.
- **Threat runs**: subtypes `behind`, `run_ahead_of_the_ball`, `cross_receiver`, `overlap`, `underlap` and `pulling_half_space`.
- **Responsible defender** (primary): Hungarian assignment of outfield defenders to outfield attackers.
  - Cost = distance from the defender to a point 1.5 m from the attacker towards the centre of the goal he attacks.
  - Pair kept if the distance is ≤ 15 m.
  - Sensitivity: nearest defender; nearest goal-side defender.
- **SVA**: angle at the defender between the ball and the runner (tracking XY only).
- **Zones**:
  - green SVA ≤ V\*₆₀;
  - amber V\*₆₀ < SVA ≤ 90;
  - red SVA > 90 (inside the Thales circle of the ball–runner segment).
  - V\*₆₀ is calibrated with pose (φ = 60°) and frozen after H1.
  - Frozen value: **68°** at the `pass` instant (68.1° and 67.2° in the two pose matches); **59°** at `start` (57.2° and 61.4°).
  - At φ = 90°, V\* is 91–93.5° in both matches, so the red zone matches the Thales circle (outputs/h1.json, 2026-11-13).
- **Unseen (pose)**: runner outside ±φ of the defender's head yaw. Head yaw is the ear midpoint → nose, joints with p90 error ≤ 15 cm, circular mean over ±2 pose frames. φ = 60° primary; 45° and 90° as sensitivity.

## Hypotheses
**H1 (measurement, primary).** An XY logistic model predicts pose-measured *unseen* on the other pose match (train A → test B and B → A).
- Features: SVA, SVA², log distances defender–runner and defender–ball, facing–runner angle.
- Success: AUC ≥ 0.80 in both directions **and** ≥ 0.05 above B1 (a facing proxy from velocity heading), at the `pass` instant, φ = 60.
- The placebo (SVA towards a random other attacker) is reported.

**H2 (behaviour).** When SVA > 90, the head is closer to the ball than to the runner in ≥ 80 % of pairs in each pose match.

**H3 (impact, primary).** Among **targeted threat runs** (a pass was played to the runner):
- Hypothesis: being in the **red zone** at the `pass` instant (vs green) is associated with completion **above SkillCorner's expected completion**.
- Model: logistic GEE (exchangeable within match) of `received` on `zone` + `logit(xpass_completion)` + subtype + distance runner–goal + distance defender–runner + pressure on the carrier (from the possession) + out-of-possession phase.
- Effect: OR(red vs green). Two-sided 95 % CI, plus a match-level cluster bootstrap (2,000 replicates).
- Reported as is if null, together with the minimum detectable effect.

**H4 (exploratory).**
- H3 effect by subtype (`behind`, `cross_receiver`).
- Avoidable vs dilemma, using the correction distance with a threshold of 2 m.
- Pose-based *unseen* instead of zone (2 matches only).

**H5 (exploratory).** Split-half (odd/even match) repeatability of the per-defender red-zone exposure rate, for defenders with ≥ 30 threat runs faced.

## Exclusions
- Frames without the ball or the runner.
- Pairs beyond 15 m, reported separately.
- Goalkeepers are never defenders.
- Missing `xpass_completion` or pressure: complete cases, with the count reported.
