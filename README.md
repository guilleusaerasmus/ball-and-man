# Ball and Man: can the defender see both?

Every coach shouts it: *ball and man*. Tracking data knows where every defender stands, but not what he can see. Ball and Man measures, from tracking alone, whether the defender responsible for a run can keep both the ball and the runner in front of him. It checks this against SkillCorner body pose and says how many metres would have fixed it.

![Figure 1](outputs/fig1_hero.gif)

*Fig. 1. A real run in behind. The circle joins ball and runner, coloured by the defender's zone. At the pass he is inside it; pose puts his head on the ball, the runner 101° away. A 2.5 m step goal-side keeps both in view. The receiver sets up a goal.*

## One angle, one circle

The **split-vision angle** (SVA) is the angle, at the defender, between the ball and the runner. By Thales' theorem, the SVA exceeds 90° exactly when the defender stands **inside the circle whose diameter joins ball and runner** (Fig. 1). From inside it, keeping one in view means turning the head away from the other.

We split it into three zones at the pass:
- **green**: ball and runner both in central vision;
- **amber**: only peripherally;
- **red**: inside the circle. Exposed, not necessarily wrong: it is also where passing lanes get cut.

The amber threshold (68°) is not a guess. It is where pose says the runner leaves a ±60° head cone half of the time.

## Pose as the teacher

SkillCorner released body pose for two matches. The head direction (ear midpoint → nose) tells us whether the runner was inside the defender's head cone at the pass. We trained on one match and tested on the other, in both directions. The pass bar (AUC ≥ 0.80 both ways) was set in advance, and match 1996435 was first opened for this test; 1925299 had been explored. AUC is 1 for perfect ranking and 0.5 for chance.

- **The angle alone, with no fitting:** AUC 0.94 and 0.91.
- **Tracking-only model:** 0.96 (95 % CI 0.94–0.97) and 0.94 (0.92–0.96).
- **Baseline**, the direction the defender is moving: 0.79 and 0.75.
- **Placebo**, the angle towards a random other attacker: 0.47 and 0.49.
- **Defenders watch the ball:** inside the circle, the head points closer to the ball than to the runner in 90–97 % of cases.

So a tracking-only rule scales from 2 pose matches to every match SkillCorner tracks.

## Does it cost completed passes? Not measurably, yet

We asked whether a red-zone defender at the pass makes the pass more likely to be completed than **xPass** (SkillCorner's expected completion) predicts. The sample is 1,673 targeted threat runs from 20 matches, controlled for xPass, run type, distances, pressure and phase.

![Figure 2](outputs/fig2_impact.png)

- **Pre-registered result: null.** Odds ratio 0.85 (95 % CI 0.69–1.04). With 20 matches, only effects above 1.34 were detectable.
- **Seven analysis choices** ([robustness](docs/ROBUSTNESS.md)) give odds ratios from 0.76 to 1.11; only one (nearest goal-side defender, 0.76) excludes 1. No robust effect.
- **A plausible, untested reason:** inside the circle the defender is also near the passing lane, so what he loses in sight he may win back by cutting the pass.

The *measurement* is solid; the *consequence* needs more matches than the open data has, and completion may be the wrong outcome: losing sight of a runner may matter most for which runs get found at all.

## Who is responsible? A coach's rule

The nearest defender is often not the right one. Runs that attack the **last line** belong to the back-line defender whose **lane** contains the runner, the zonal logic of a back four. Runs in front of the line are man-oriented.

## From metric to coaching

For a red-zone defender, a grid search finds the **smallest move** that restores split vision while staying goal-side, keeping the mark and staying with the play. Each case gets a coaching label (Fig. 2B; overall 17 %, 19 % and 64 %):
- **Body shape** (≤ 1 m): one step or an open stance. A habit, coachable on the training ground.
- **Readjust** (1–3 m, with ≥ 1 s available): a few steps while tracking the runner.
- **Dilemma**: no reachable spot under these constraints. A team-shape question rather than an individual error, and the most common case.

## New columns for every SkillCorner match

```bash
ballyouman annotate --matches 1925299 --out runs.csv
```

For every off-ball run, at its start and at the pass, it writes these columns, keyed by `event_id`:
- `defender_id` and `responsibility_rule`: the responsible defender, and whether the "lane" or "man" rule picked him;
- `split_vision_angle` and `zone`: the SVA in degrees, and green, amber or red;
- `p_runner_unseen`: calibrated on pose, needs tracking only;
- `correction_distance_m` and `correction_category`: the smallest move that restores split vision, and its coaching label;
- `collectively_unwatched`: no defender who could intervene can see both.

They drop straight into SkillCorner's dynamic events.

**Any provider.** For a frame of any [kloppy](https://kloppy.pysport.org) tracking dataset (SkillCorner, Metrica, Tracab, Second Spectrum and others), `ballyouman.kloppy_adapter.frame_split_vision` returns the angle for every defender–attacker pair. It is tested against our own pipeline.

## Reproduce

From a clone of this repository, with Python ≥ 3.11. The official data is downloaded and verified at run time (pinned commit, sha256), and nothing from it is stored in this repository.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[viz]"
ballyouman reproduce --fast   # tracking only (~45 min, mostly bootstrap): H3, S1-S3, figure 2
ballyouman reproduce          # + body pose (1.3 GB): H1, H2, S4, figure 1
python scripts/make_hero.py outputs/fig1_hero.gif   # the animated figure 1 (body pose)
```

`submission.ipynb` walks through the same pipeline with its outputs saved. CI runs the tests on Windows and Linux and the fast reproduction weekly.

## Rigour

- [Pre-registration](docs/PREREGISTRATION.md), committed before the impact analysis, with amendments dated and labelled.
- Cross-match validation, baselines, a placebo and bootstrap intervals clustered by possession and by match.
- The [data traps we handle](docs/DATA.md), such as Git LFS pointers, half-time direction flips and unscaled event coordinates.

**Limitations.**
- Pose covers 2 matches, and mostly players near the ball (camera view).
- Head yaw is not gaze.
- Runs exist only when the runner is a passing option, so we condition on viable runs.
- Set pieces are absent.
- Responsibility is a model of coaching intent, not ground truth.

## Licence and data

Code under the MIT licence ([LICENSE.md](LICENSE.md)). Data: SkillCorner open data (A-League 2024/25) and SkillCorner body pose, used under their terms for the SkillCorner × PySport Analytics Cup 2.0.
