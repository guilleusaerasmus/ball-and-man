"""Command line interface: ``ballyouman <command>``."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import data


def _cmd_download(args: argparse.Namespace) -> None:
    ids = tuple(args.matches) if args.matches else data.MATCH_IDS
    data.download_all(Path(args.data_dir) if args.data_dir else None, tracking=not args.no_tracking,
                      pose=args.pose, match_ids=ids)
    print(f"data ready in {Path(args.data_dir) if args.data_dir else data.default_data_dir()}")


def _cmd_reproduce(args: argparse.Namespace) -> None:
    import time

    import pandas as pd

    from . import impact, runs

    data_dir = Path(args.data_dir) if args.data_dir else None
    out = Path(args.out)
    full = not args.fast
    h1: dict = {}
    t0 = time.perf_counter()

    def step(msg: str) -> None:
        print(f"[{time.perf_counter() - t0:7.1f} s] {msg}", flush=True)

    step(f"data ({'tracking + body pose' if full else 'tracking only'})")
    data.download_all(data_dir, tracking=True, pose=full)
    step("run table: 20 matches x 2 instants x 4 pairing methods")
    table = pd.concat([runs.build_run_table(m, data_dir) for m in data.MATCH_IDS], ignore_index=True)
    step(f"H3 (primary impact), {args.n_boot} match-bootstrap replicates")
    h3 = impact.run_h3(data_dir, n_boot=args.n_boot, runs=table, out_path=out / "h3.json")
    step("secondary analyses S1-S3")
    sec = impact.run_secondary(data_dir, runs=table, out_path=out / "secondary.json")
    step("robustness of H3 to analysis choices")
    impact.run_robustness(data_dir, runs=table, out_path=out / "robustness.json")
    if full:
        from . import models

        step("H1/H2 (cross-match pose validation)")
        h1 = models.run_h1(data_dir, out_path=out / "h1.json")
        for method in ("zonal", "hungarian"):
            for phi in (60.0, 90.0):
                step(f"S4 pose unseen ({method}, phi={int(phi)})")
                impact.run_s4(data_dir, method=method, phi=phi, out_path=out / f"s4_{method}_phi{int(phi)}.json")
        from .annotate import fit_unseen_model

        step("tracking-only 'runner unseen' model, refitted on both pose matches")
        fit_unseen_model(data_dir, out_path=out / "unseen_model.json")
    try:
        from . import figures
    except ImportError:  # optional [viz] extra not installed
        step("figures skipped: install the 'viz' extra (pip install -e .[viz])")
    else:
        if full:
            step("figure 1")
            figures.make_figure1(out / "fig1_split_vision.png", data_dir)
        step("figure 2")
        figures.make_figure2(out, out / "fig2_impact.png")
    step("done")
    print("\nKey results")
    if full:
        main_h1 = [r for r in h1["h1"] if r["phi"] == 60.0 and r["instant"] == "pass"]
        for r in main_h1:
            print(f"  H1 {r['train']}->{r['test']}: AUC M_xy {r['M_xy']['auc']} {r['M_xy']['ci95']}, "
                  f"facing baseline {r['B1_facing']['auc']}, placebo {r['placebo']['auc']}")
    print(f"  H3 OR red vs green {h3['or_red_vs_green']} GEE CI {h3['ci95_gee']}, "
          f"bootstrap CI {h3['bootstrap']['or_ci95']} (n={h3['n']})")
    print(f"  S1 zonal OR {sec['S1_zonal']['or_red_vs_green']} {sec['S1_zonal']['ci95']}")
    print(f"  S2 unwatched OR {sec['S2_team_unwatched']['or_unwatched']} {sec['S2_team_unwatched']['ci95']}")
    print(f"  S3 red-zone categories {sec['S3_categories']['overall']}")
    print(f"outputs in {out.resolve()}")


def _cmd_annotate(args: argparse.Namespace) -> None:
    import pandas as pd

    from .annotate import annotate_runs

    data_dir = Path(args.data_dir) if args.data_dir else None
    ids = tuple(args.matches) if args.matches else data.MATCH_IDS
    data.download_all(data_dir, tracking=True, pose=False, match_ids=ids)
    df = pd.concat([annotate_runs(m, data_dir, method=args.method) for m in ids], ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} rows ({df.event_id.nunique()} runs, {len(ids)} matches) -> {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ballyouman", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("reproduce", help="download the data and regenerate every result and figure")
    r.add_argument("--fast", action="store_true",
                   help="tracking only: skip body pose (H1, S4, figure 1) and its 1.3 GB download")
    r.add_argument("--n-boot", type=int, default=2000, help="match-bootstrap replicates for H3 (default 2000)")
    r.add_argument("--data-dir", help="data directory (default: $BALLYOUMAN_DATA or a per-user cache)")
    r.add_argument("--out", default="outputs", help="output directory (default: ./outputs)")
    r.set_defaults(func=_cmd_reproduce)
    a = sub.add_parser("annotate", help="write the new per-run columns (CSV) for any match with tracking")
    a.add_argument("--matches", type=int, nargs="*", help="match ids (default: all 20)")
    a.add_argument("--method", default="zonal", choices=("zonal", "hungarian", "nearest", "nearest_goal_side"),
                   help="who is the responsible defender (default: zonal)")
    a.add_argument("--data-dir", help="data directory (default: $BALLYOUMAN_DATA or a per-user cache)")
    a.add_argument("--out", default="outputs/run_annotations.csv", help="CSV path")
    a.set_defaults(func=_cmd_annotate)
    p = sub.add_parser("download", help="download the official SkillCorner open data (pinned, verified)")
    p.add_argument("--data-dir", help="target directory (default: $BALLYOUMAN_DATA or a per-user cache)")
    p.add_argument("--matches", type=int, nargs="*", help="match ids (default: all 20)")
    p.add_argument("--pose", action="store_true", help="also download the two body-pose files (~1.3 GB)")
    p.add_argument("--no-tracking", action="store_true", help="skip tracking files (events only)")
    p.set_defaults(func=_cmd_download)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
