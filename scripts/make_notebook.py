"""Write submission.ipynb (the walkthrough the competition template asks for). Execute it afterwards with:

    jupyter nbconvert --to notebook --execute --inplace submission.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

CELLS = [
    ("md", """# Ball-You-Man: can the defender see both the ball and his man?

Walkthrough of the full pipeline on the official SkillCorner open data. Every number here comes from the
package in `src/ballyouman`. The command line `ballyouman reproduce` runs the same steps with more bootstrap
replicates; the README quotes those. Data is downloaded and verified on first use; nothing is stored in the repo."""),
    ("code", """import warnings
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

from ballyouman import data, impact, models, runs
from ballyouman.annotate import annotate_runs
from ballyouman.figures import make_figure1, make_figure2

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)
OUT = Path("outputs/notebook")
OUT.mkdir(parents=True, exist_ok=True)
data.download_all(pose=True)  # no-op when the verified files are already there
print("data in", data.default_data_dir())"""),
    ("md", """## 1. One row per off-ball run, defender and instant
Each run is measured at its start and at the pass (end of the associated possession), with four ways to
pick the responsible defender. Positions always come from the tracking frame, never from event x/y."""),
    ("code", """table = pd.concat([runs.build_run_table(m) for m in data.MATCH_IDS], ignore_index=True)
threat = table[table.is_threat & (table.method == "zonal") & (table.instant == "pass")]
print(f"{table.event_id.groupby(table.match_id).nunique().sum():,} runs in {table.match_id.nunique()} matches, "
      f"{threat.groupby('match_id').event_id.nunique().sum():,} threat runs")
table.groupby(["method", "instant"]).sva.describe().round(1)"""),
    ("md", """## 2. H1/H2: does tracking geometry predict what the head sees?
Pose is the teacher: the runner is *unseen* when he is outside ±φ of the defender's head yaw. Train on one
pose match, test on the other. Bootstrap CIs resample possessions."""),
    ("code", """h1 = models.run_h1(n_boot=300, out_path=OUT / "h1.json")
rows = [{"phi": r["phi"], "instant": r["instant"], "test match": r["test"], "n": r["n_test"],
         "M_xy AUC": r["M_xy"]["auc"], "CI95": r["M_xy"]["ci95"], "SVA alone": r["B0_sva"]["auc"],
         "facing baseline": r["B1_facing"]["auc"], "placebo": r["placebo"]["auc"]} for r in h1["h1"]]
display(pd.DataFrame(rows))
print("V* (50% unseen):", h1["v_star"])
print("H2, head closer to the ball than to the runner when SVA > 90:", h1["h2"])"""),
    ("code", """display(Image(make_figure1(OUT / "fig1_split_vision.png")))"""),
    ("md", """## 3. H3 (pre-registered) and secondary analyses
Targeted threat runs, responsible defender within 15 m, measured at the pass. Outcome: pass received,
adjusted for SkillCorner's own xPass and run context. GEE logistic model clustered by match."""),
    ("code", """h3 = impact.run_h3(n_boot=300, runs=table, out_path=OUT / "h3.json")
sec = impact.run_secondary(runs=table, out_path=OUT / "secondary.json")
for k in ("n", "zone_counts", "received_rate_by_zone", "xpass_mean_by_zone", "or_red_vs_green", "ci95_gee",
          "mde_or_80pct_power"):
    print(f"{k}: {h3[k]}")
print("bootstrap:", h3["bootstrap"])
print("S1 zonal:", sec["S1_zonal"]["or_red_vs_green"], sec["S1_zonal"]["ci95"])
print("S2 nobody sees both:", sec["S2_team_unwatched"]["or_unwatched"], sec["S2_team_unwatched"]["ci95"])
print("S3 red-zone categories:", sec["S3_categories"]["overall"])"""),
    ("code", """s4 = impact.run_s4(method="zonal", phi=60.0, out_path=OUT / "s4_zonal_phi60.json")
print({k: s4[k] for k in ("n", "n_unseen", "or_unseen", "ci95", "received_minus_xpass")})
display(Image(make_figure2(OUT, OUT / "fig2_impact.png")))"""),
    ("md", """## 4. New columns for any SkillCorner match
Tracking only: the pose-calibrated model ships as frozen coefficients (`src/ballyouman/unseen_model.json`)."""),
    ("code", """ann = annotate_runs(1886347)
ann[ann.instant == "pass"].head(8)"""),
    ("code", """p = ann[(ann.instant == "pass") & ann.is_threat & (ann.dist_def_runner <= 15)]
p.groupby("zone").agg(runs=("event_id", "size"), p_unseen=("p_runner_unseen", "mean"),
                      correction_m=("correction_distance_m", "median")).round(2)"""),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = Path(__file__).resolve().parents[1] / "submission.ipynb"
    nbf.write(nb, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
