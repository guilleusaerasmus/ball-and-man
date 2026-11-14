# Ball-You-Man: can the defender see both the ball and his man?

Every coach shouts it: *ball and man*. Tracking data knows where every defender stands, but not what he can see. Ball-You-Man turns a 2,500-year-old theorem into a perception metric for every off-ball run, calibrates it with SkillCorner body pose, and tells the coach how many metres would have fixed it.

![Figure 1](outputs/fig1_split_vision.png)

## One angle, one circle

The **split-vision angle** (SVA) is the angle, at the defender, between the ball and the runner. By Thales' theorem, the SVA exceeds 90° exactly when the defender stands **inside the circle whose diameter joins ball and runner** (Fig. 1A). From inside it, keeping both in view means turning the head away from one of them.

We split it into three zones at the pass:
- **green**: ball and runner both in central vision;
- **amber**: only peripherally;
- **red**: inside the circle.

The amber threshold (68°) is not a guess. It is where pose says the runner leaves a ±60° head cone half of the time (Fig. 1B).

## Measuring perception without a camera on every head

SkillCorner released body pose for two matches. We use it as a **teacher**: the head yaw (ear midpoint → nose) says whether the runner is inside the defender's head cone at the moment of the pass. A tracking-only model is trained on one pose match and tested on the other (H1, pre-registered):

- **Tracking model, AUC on the held-out match:** 0.96 (95 % CI 0.94–0.97) and 0.94 (0.92–0.96).
- **Facing baseline** (where the defender's body is heading): 0.79 and 0.75.

- **The geometry alone carries the signal.** The SVA, with no fitting, beats the obvious baseline (where the defender's body is heading).
- **It is not trivially mechanical.** The SVA towards a random other attacker (placebo) predicts nothing.
- **Defenders watch the ball.** When the SVA exceeds 90°, the head is closer to the ball than to the runner in 90–97 % of cases (H2).
- **The circle is the edge of sight.** With the widest field (±90°), the 50 % point lands at 91–93.5° in both matches: the edge of the Thales circle.

Because the rule needs only tracking, it scales from 2 pose matches to every match SkillCorner tracks.

## Does it cost anything? An honest null

The pre-registered impact test (H3) asks whether a red-zone defender at the pass makes the pass more likely to be completed than SkillCorner's own expected completion (xPass) predicts. It uses 1,673 targeted threat runs from 20 matches, in a GEE logistic model clustered by match, adjusted for xPass, run type, distances, pressure and phase.

![Figure 2](outputs/fig2_impact.png)

- **Primary result: null.** Odds ratio 0.85 (95 % CI 0.69–1.04); match bootstrap 0.68–1.07.
- **Too few matches to see a small effect.** With 20 matches we could only detect an odds ratio of about 1.34.
- **Secondary analyses** (registered after seeing H3) point the other way, but not significantly:
  - with zonal responsibility, 1.11;
  - when nobody can see both, 1.22;
  - pose-measured "unseen", 1.24–1.39 on only 140 runs.

Across seven analysis choices the odds ratio ranges from 0.76 to 1.11 ([robustness](docs/ROBUSTNESS.md)). A plausible reason: inside the circle the defender is also near the passing lane, so what he loses in sight he may win back by cutting the pass.

We report this as it is: the *measurement* is solid, the *consequence* is not yet established. Detecting an odds ratio of 1.2 would take about 115 matches, a small fraction of SkillCorner's catalogue.

## Who is responsible? A coach's rule

The nearest defender is often not the right one. Runs that attack the **last line** belong to the back-line defender whose **lane** contains the runner, the zonal logic of a back four. Runs in front of the line are man-oriented. A visual audit found the lane rule right in 5 of 6 disagreements with a pure marking assignment. A blind expert validation of 40 clips is under way.

## From metric to coaching

For a red-zone defender, a grid search finds the **smallest move** that restores split vision while staying goal-side, keeping the mark and staying with the play. Each case gets a coaching label (Fig. 2B):
- **Body shape** (≤ 1 m): open up. A habit, coachable on the training ground.
- **Readjust** (1–3 m, with ≥ 1 s available): a few steps while tracking the runner.
- **Dilemma**: no reachable spot. A structural problem, not an individual error.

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

## Reproduce

From a clone of this repository, with Python ≥ 3.11. The official data is downloaded and verified at run time (pinned commit, sha256), and nothing from it is stored in this repository.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[viz]"
ballyouman reproduce --fast   # tracking only: H3, S1-S3, figure 2
ballyouman reproduce          # + body pose (1.3 GB): H1, H2, S4, figure 1
```

`submission.ipynb` walks through the same pipeline with its outputs saved. CI runs the tests on Windows and Linux and the fast reproduction weekly.

## Rigour

- [Pre-registration](docs/PREREGISTRATION.md), committed before the impact analysis, with amendments dated and labelled.
- Cross-match validation, baselines, a placebo and bootstrap intervals clustered by possession and by match.
- The [data traps we handle](docs/DATA.md), such as Git LFS pointers, half-time direction flips and unscaled event coordinates.

**Limitations.**
- Pose covers 2 matches, mostly near the ball.
- Head yaw is not gaze.
- Runs exist only when the runner is a passing option, so we condition on viable runs.
- Set pieces are absent.
- Responsibility is a model of coaching intent, not ground truth.

## Licence and data

Code under the MIT licence ([LICENSE.md](LICENSE.md)). Data: SkillCorner open data (A-League 2024/25) and SkillCorner body pose, used under their terms for the SkillCorner × PySport Analytics Cup 2.0.
