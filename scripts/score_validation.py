"""Score the blind expert labels against what the algorithm says about each clip.

Questions on the labelling page (see make_validation_clips.py):
  a  Is D the right responsible defender?                          sí / no / ambiguo
  b  At the pass, could D have stood where he sees ball and runner? sí / no
  c  Would you mark it as a correctable defensive error?            sí / no

What the algorithm implies for each clip, from its stratum:
  a  always "sí" (D is the zonal pick)
  b  "no" only for red_dilemma (no reachable spot restores split vision), else "sí"
  c  "sí" only for red_fixable (red zone, fixable with body shape or a readjustment), else "no"

Usage: python scripts/score_validation.py LABELS.csv ANSWER_KEY.json [--out scores.json] [--n-boot 2000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = norm.ppf(0.5 + level / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def cohen_kappa(y1: np.ndarray, y2: np.ndarray) -> float:
    """Cohen's kappa for two binary raters; NaN when chance agreement is 1 (no variation)."""
    po = np.mean(y1 == y2)
    pe = np.mean(y1) * np.mean(y2) + np.mean(~y1) * np.mean(~y2)
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def binary_agreement(expert: pd.Series, algo: pd.Series, n_boot: int, seed: int) -> dict:
    e, a = expert.to_numpy(bool), algo.to_numpy(bool)
    n = len(e)
    if n == 0:
        return {"n": 0}
    agree = int(np.sum(e == a))
    rng = np.random.default_rng(seed)
    boots = [cohen_kappa(e[i], a[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    boots = np.array(boots)[~np.isnan(boots)]
    tp, fp = int(np.sum(e & a)), int(np.sum(~e & a))
    fn, tn = int(np.sum(e & ~a)), int(np.sum(~e & ~a))
    return {
        "n": n,
        "agreement": agree / n, "agreement_ci95": wilson(agree, n),
        "kappa": cohen_kappa(e, a),
        "kappa_ci95": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if len(boots) else None,
        "confusion": {"algo_yes_expert_yes": tp, "algo_yes_expert_no": fp,
                      "algo_no_expert_yes": fn, "algo_no_expert_no": tn},
    }


def responsibility(df: pd.DataFrame) -> dict:
    counts = df.a_responsible.value_counts().to_dict()
    decided = df.loc[df.a_responsible.isin(["sí", "no"])]
    k, n = int((decided.a_responsible == "sí").sum()), len(decided)
    return {"n": len(df), "counts": counts, "share_yes_of_decided": k / n if n else float("nan"),
            "share_yes_ci95": wilson(k, n)}


def score(labels: pd.DataFrame, key: pd.DataFrame, n_boot: int = 2000, seed: int = 2026) -> dict:
    df = key.merge(labels, on="clip_id", how="inner", validate="one_to_one")
    df = df.loc[df.a_responsible.ne("") | df.b_could_see_both.ne("") | df.c_correctable_error.ne("")]
    df["algo_b"] = df.stratum.ne("red_dilemma")
    df["algo_c"] = df.stratum.eq("red_fixable")
    df["is_cross"] = df.event_subtype.eq("cross_receiver")
    b = df.loc[df.b_could_see_both.isin(["sí", "no"])]
    c = df.loc[df.c_correctable_error.isin(["sí", "no"])]
    c_resp = c.loc[c.a_responsible.eq("sí")]
    out = {
        "n_labelled": len(df), "n_key": len(key),
        "a_responsible": {
            "all": responsibility(df),
            "by_rule": {str(r): responsibility(g) for r, g in df.groupby("zonal_rule")},
            "cross_receiver": responsibility(df.loc[df.is_cross]),
            "other_runs": responsibility(df.loc[~df.is_cross]),
        },
        "b_could_see_both": binary_agreement(b.b_could_see_both.eq("sí"), b.algo_b, n_boot, seed),
        "c_correctable": binary_agreement(c.c_correctable_error.eq("sí"), c.algo_c, n_boot, seed),
        "c_correctable_when_D_responsible": binary_agreement(c_resp.c_correctable_error.eq("sí"), c_resp.algo_c,
                                                             n_boot, seed),
        "by_stratum": {s: {"n": len(g),
                           "a_yes": int(g.a_responsible.eq("sí").sum()),
                           "b_yes": int(g.b_could_see_both.eq("sí").sum()),
                           "c_yes": int(g.c_correctable_error.eq("sí").sum())}
                       for s, g in df.groupby("stratum")},
        "disagreements": [
            {"clip_id": r.clip_id, "stratum": r.stratum, "subtype": r.event_subtype, "rule": r.zonal_rule,
             "a": r.a_responsible, "b": r.b_could_see_both, "c": r.c_correctable_error, "comment": r.comment}
            for r in df.itertuples()
            if r.a_responsible != "sí"
            or (r.b_could_see_both in ("sí", "no") and (r.b_could_see_both == "sí") != r.algo_b)
            or (r.c_correctable_error in ("sí", "no") and (r.c_correctable_error == "sí") != r.algo_c)
            or str(r.comment).strip()
        ],
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("answer_key")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    labels = pd.read_csv(args.labels, dtype=str, keep_default_na=False, encoding="utf-8")
    labels = pd.DataFrame({c: labels[c].str.strip() for c in labels.columns})
    key = pd.DataFrame(json.loads(Path(args.answer_key).read_text(encoding="utf-8")))
    res = score(labels, key, args.n_boot)
    text = json.dumps(res, indent=1, ensure_ascii=False, default=float)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    a = res["a_responsible"]["all"]
    print(f"labelled {res['n_labelled']}/{res['n_key']}")
    print(f"a responsible: {a['counts']}  yes of decided {a['share_yes_of_decided']:.0%} "
          f"[{a['share_yes_ci95'][0]:.0%}-{a['share_yes_ci95'][1]:.0%}]")
    for q in ("b_could_see_both", "c_correctable", "c_correctable_when_D_responsible"):
        r = res[q]
        if r["n"]:
            print(f"{q}: n={r['n']} agreement {r['agreement']:.0%} kappa {r['kappa']:.2f} {r['kappa_ci95']}")


if __name__ == "__main__":
    main()
