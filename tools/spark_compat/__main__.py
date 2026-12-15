"""Capture Spark Connect references once, then test the translator offline."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser(
        "capture", help="generate a new cache with local Spark"
    )
    capture.add_argument(
        "--archive", type=Path, help="use a local copy of the pinned Spark tar.gz"
    )
    capture.add_argument("--ansi", action=argparse.BooleanOptionalAction, default=True)
    run = commands.add_parser("run", help="replay cached plans without Spark")
    run.add_argument(
        "--raw", action="store_true", help="only translate original upstream plans"
    )
    run.add_argument("--case", default="", help="only names containing TEXT")
    run.add_argument("--family", help="only one operator family")
    run.add_argument(
        "--verbose", "-v", action="store_true", help="show individual outcomes"
    )
    run.add_argument("--report", type=Path, help="write a JSON report")
    run.add_argument(
        "--baseline", type=Path, help="fail on regressions rather than known gaps"
    )
    for sub in (capture, run):
        sub.add_argument("--cache", type=Path, default=Path("target/spark-compat"))
    args = parser.parse_args()
    if args.command == "capture":
        from .capture import generate

        generate(args.cache.resolve(), args.archive, args.ansi)
    else:
        from .replay import replay

        return replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
