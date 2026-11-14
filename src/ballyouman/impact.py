"""H3/H4: is defender split vision at pass time associated with completion above expected?

Pre-registered in docs/PREREGISTRATION.md. Population: targeted threat runs, responsible defender
(Hungarian) within 15 m, measured at the ``pass`` instant. Outcome: ``received``. Offsetting
SkillCorner's own expected completion (``xpass_completion``) enters as a covariate on the logit scale.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from .data import MATCH_IDS
from .runs import build_run_table
from .zones import RED, correction_distance, zone

V_STAR_PASS = 68.0  # frozen after H1 (outputs/h1.json)
V_STAR_START = 59.0
FORMULA = ("received ~ C(zone, Treatment('green')) + logit_xpass + C(event_subtype) + dist_runner_goal"
           " + dist_def_runner + C(pressure) + C(phase)")


def h3_table(data_dir: Path | None = None, method: str = "hungarian",
             runs: pd.DataFrame | None = None, instant: str = "pass", v_star: float = V_STAR_PASS) -> pd.DataFrame:
    if runs is None:
        runs = pd.concat([build_run_table(m, data_dir) for m in MATCH_IDS], ignore_index=True)
    t = runs[(runs.method == method) & (runs.instant == instant) & runs.is_threat & runs.targeted.eq(True)
             & runs.paired_within_max].copy()
    t["zone"] = zone(t.sva.to_numpy(), v_star)
    x = t.xpass_completion.astype(float).clip(1e-3, 1 - 1e-3)
    t["logit_xpass"] = np.log(x / (1 - x))
    t["pressure"] = t.pp_pressure_start.fillna("missing")
    t["phase"] = t.team_out_of_possession_phase_type.fillna("missing")
    t["received"] = t.received.astype(float)
    return t.dropna(subset=["received", "logit_xpass", "dist_runner_goal", "dist_def_runner"])


def _fit_gee(t: pd.DataFrame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.gee(FORMULA, groups="match_id", data=t, family=sm.families.Binomial(),
                       cov_struct=sm.cov_struct.Exchangeable()).fit()


def _marginal_rd(res, t: pd.DataFrame) -> float:
    """Average predicted P(received) if every pair were red minus if every pair were green."""
    red, green = t.copy(), t.copy()
    red["zone"], green["zone"] = "red", "green"
    with np.errstate(over="ignore"), warnings.catch_warnings():  # degenerate bootstrap replicates
        warnings.simplefilter("ignore")
        return float(res.predict(red).mean() - res.predict(green).mean())


def run_h3(data_dir: Path | None = None, n_boot: int = 2000, seed: int = 11,
           runs: pd.DataFrame | None = None, out_path: Path | None = None) -> dict:
    t = h3_table(data_dir, runs=runs)
    res = _fit_gee(t)
    term = "C(zone, Treatment('green'))[T.red]"
    beta, se = float(res.params[term]), float(res.bse[term])
    out = {
        "n": len(t), "n_matches": int(t.match_id.nunique()),
        "zone_counts": t.zone.value_counts().to_dict(),
        "received_rate_by_zone": t.groupby("zone").received.mean().round(3).to_dict(),
        "xpass_mean_by_zone": t.groupby("zone").xpass_completion.mean().round(3).to_dict(),
        "or_red_vs_green": round(float(np.exp(beta)), 3),
        "ci95_gee": [round(float(np.exp(beta - 1.96 * se)), 3), round(float(np.exp(beta + 1.96 * se)), 3)],
        "p_gee": float(res.pvalues[term]),
        "or_amber_vs_green": round(float(np.exp(res.params["C(zone, Treatment('green'))[T.amber]"])), 3),
        "risk_difference_red_vs_green": round(_marginal_rd(res, t), 4),
        "mde_or_80pct_power": round(float(np.exp(2.8 * se)), 3),
    }
    rng = np.random.default_rng(seed)
    ids = t.match_id.unique()
    ors, rds = [], []
    failures = 0
    for _ in range(n_boot):
        pick = rng.choice(ids, size=ids.size, replace=True)
        bt = pd.concat([t[t.match_id == m].assign(match_id=f"{m}_{k}") for k, m in enumerate(pick)])
        try:
            r = _fit_gee(bt)
            ors.append(float(np.exp(r.params[term])))
            rds.append(_marginal_rd(r, bt))
        except (ValueError, np.linalg.LinAlgError):  # degenerate resample (e.g. a missing category)
            failures += 1
    ors_a, rds_a = np.asarray(ors), np.asarray(rds)
    finite = np.isfinite(ors_a) & np.isfinite(rds_a) & (ors_a > 0)
    failures += int((~finite).sum())
    ors, rds = ors_a[finite], rds_a[finite]
    out["bootstrap"] = {"replicates_ok": len(ors), "replicates_failed": failures, "replicates_requested": n_boot,
                        "or_ci95": [round(float(np.percentile(ors, 2.5)), 3), round(float(np.percentile(ors, 97.5)), 3)],
                        "rd_ci95": [round(float(np.percentile(rds, 2.5)), 4), round(float(np.percentile(rds, 97.5)), 4)]}
    # H4 (exploratory)
    h4 = {}
    for sub in ("behind", "cross_receiver", "run_ahead_of_the_ball"):
        s = t[t.event_subtype == sub]
        h4[sub] = {"n": len(s), "received_by_zone": s.groupby("zone").received.mean().round(3).to_dict(),
                   "xpass_by_zone": s.groupby("zone").xpass_completion.mean().round(3).to_dict()}
    red = t[t.zone == RED].copy()
    red["correction_m"] = [correction_distance(r.def_x, r.def_y, r.ball_x, r.ball_y, r.runner_x, r.runner_y,
                                               r.goal_x)[0] for r in red.itertuples()]
    red["kind"] = np.where(red.correction_m <= 2.0, "avoidable_le2m", "dilemma_or_far")
    h4["red_avoidable_vs_dilemma"] = {
        k: {"n": len(g), "received": round(float(g.received.mean()), 3),
            "xpass": round(float(g.xpass_completion.mean()), 3),
            "received_minus_xpass": round(float((g.received - g.xpass_completion).mean()), 3)}
        for k, g in red.groupby("kind")}
    out["h4_exploratory"] = h4
    out["residual_received_minus_xpass_by_zone"] = (t.received - t.xpass_completion).groupby(t.zone).mean().round(3).to_dict()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, default=str)
    return out


def run_secondary(data_dir: Path | None = None, runs: pd.DataFrame | None = None,
                  out_path: Path | None = None) -> dict:
    """Amendment A1 secondary analyses S1-S3 (GEE point estimates and 95% CIs; no bootstrap)."""
    from .zones import correction_category

    if runs is None:
        runs = pd.concat([build_run_table(m, data_dir) for m in MATCH_IDS], ignore_index=True)
    out: dict = {}
    term = "C(zone, Treatment('green'))[T.red]"
    z = h3_table(data_dir, method="zonal", runs=runs)
    r1 = _fit_gee(z)
    b, se = float(r1.params[term]), float(r1.bse[term])
    out["S1_zonal"] = {"n": len(z), "zone_counts": z.zone.value_counts().to_dict(),
                       "or_red_vs_green": round(float(np.exp(b)), 3),
                       "ci95": [round(float(np.exp(b - 1.96 * se)), 3), round(float(np.exp(b + 1.96 * se)), 3)],
                       "p": float(r1.pvalues[term])}
    t = h3_table(data_dir, method="hungarian", runs=runs)
    t["unwatched"] = t.team_unwatched.astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r2 = smf.gee(FORMULA.replace("C(zone, Treatment('green'))", "unwatched"), groups="match_id", data=t,
                     family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    b, se = float(r2.params["unwatched"]), float(r2.bse["unwatched"])
    out["S2_team_unwatched"] = {"n": len(t), "share_unwatched": round(float(t.unwatched.mean()), 3),
                                "received_minus_xpass": (t.received - t.xpass_completion).groupby(t.unwatched)
                                .mean().round(3).to_dict(),
                                "or_unwatched": round(float(np.exp(b)), 3),
                                "ci95": [round(float(np.exp(b - 1.96 * se)), 3), round(float(np.exp(b + 1.96 * se)), 3)],
                                "p": float(r2.pvalues["unwatched"])}
    red = runs[(runs.method == "zonal") & (runs.instant == "pass") & runs.is_threat & runs.paired_within_max
               & (runs.sva > 90)].copy()
    dt = (red.pp_frame_end - red.frame_start) / 10.0
    red["category"] = [correction_category(correction_distance(r.def_x, r.def_y, r.ball_x, r.ball_y, r.runner_x,
                                                               r.runner_y, r.goal_x)[0], t_av)
                       for r, t_av in zip(red.itertuples(), dt)]
    out["S3_categories"] = {"n_red": len(red),
                            "overall": red.category.value_counts(normalize=True).round(3).to_dict(),
                            "by_subtype": red.groupby("event_subtype").category.value_counts(normalize=True)
                            .round(2).unstack(fill_value=0).to_dict(orient="index")}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, default=str)
    return out


def run_s4(data_dir: Path | None = None, method: str = "zonal", phi: float = 60.0,
           out_path: Path | None = None) -> dict:
    """A1 / S4 (exploratory): pose-measured 'unseen' vs seen at pass time, pose matches only.

    Logistic regression of ``received`` on unseen + logit(xpass_completion), with standard errors
    clustered by possession (two matches are too few for match-level clustering).
    """
    from .data import POSE_MATCH_IDS
    from .models import pose_pair_table

    parts = [pose_pair_table(m, data_dir, method=method) for m in POSE_MATCH_IDS]
    t = pd.concat(parts, ignore_index=True)
    t = t[(t.instant == "pass") & t.is_threat & t.targeted.eq(True) & t.head_yaw.notna()].copy()
    t["unseen"] = (t.head_runner_angle > phi).astype(int)
    x = t.xpass_completion.astype(float).clip(1e-3, 1 - 1e-3)
    t["logit_xpass"] = np.log(x / (1 - x))
    t["received"] = t.received.astype(float)
    t = t.dropna(subset=["received", "logit_xpass"])
    res = smf.glm("received ~ unseen + logit_xpass", data=t, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": t.associated_player_possession_event_id.astype("category").cat.codes})
    b, se = float(res.params["unseen"]), float(res.bse["unseen"])
    out = {"method": method, "phi": phi, "n": len(t), "n_unseen": int(t.unseen.sum()),
           "received_rate": t.groupby("unseen").received.mean().round(3).to_dict(),
           "xpass_mean": t.groupby("unseen").xpass_completion.mean().round(3).to_dict(),
           "received_minus_xpass": (t.received - t.xpass_completion).groupby(t.unseen).mean().round(3).to_dict(),
           "or_unseen": round(float(np.exp(b)), 3),
           "ci95": [round(float(np.exp(b - 1.96 * se)), 3), round(float(np.exp(b + 1.96 * se)), 3)],
           "p": float(res.pvalues["unseen"]),
           "by_zone_unseen_rate": t.assign(z=zone(t.sva.to_numpy(), V_STAR_PASS)).groupby("z").unseen.mean()
           .round(3).to_dict()}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, default=str)
    return out


def run_robustness(data_dir: Path | None = None, runs: pd.DataFrame | None = None,
                   out_path: Path | None = None) -> dict:
    """H3 model (red vs green, GEE point estimate and 95% CI) under alternative analysis choices."""
    if runs is None:
        runs = pd.concat([build_run_table(m, data_dir) for m in MATCH_IDS], ignore_index=True)
    term = "C(zone, Treatment('green'))[T.red]"
    variants = {
        "primary (hungarian, pass)": dict(method="hungarian"),
        "zonal responsibility": dict(method="zonal"),
        "nearest defender": dict(method="nearest"),
        "nearest goal-side defender": dict(method="nearest_goal_side"),
        "runner and defender camera-detected": dict(method="hungarian", keep=lambda t: t.def_detected
                                                     & t.runner_detected),
        "pair within 10 m": dict(method="hungarian", keep=lambda t: t.dist_def_runner <= 10),
        "measured at run start (V* 59)": dict(method="hungarian", instant="start", v_star=V_STAR_START),
    }
    out = {}
    for name, v in variants.items():
        t = h3_table(data_dir, method=v["method"], runs=runs, instant=v.get("instant", "pass"),
                     v_star=v.get("v_star", V_STAR_PASS))
        if "keep" in v:
            t = t[v["keep"](t).astype(bool)]
        res = _fit_gee(t)
        b, se = float(res.params[term]), float(res.bse[term])
        out[name] = {"n": len(t), "share_red": round(float((t.zone == RED).mean()), 3),
                     "or_red_vs_green": round(float(np.exp(b)), 3),
                     "ci95": [round(float(np.exp(b - 1.96 * se)), 3), round(float(np.exp(b + 1.96 * se)), 3)]}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    return out
