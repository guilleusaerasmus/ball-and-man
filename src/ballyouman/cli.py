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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ballyouman", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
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
