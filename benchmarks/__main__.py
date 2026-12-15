"""``python -m benchmarks``: list, run or compare the benchmarks.

``list``
    Print each benchmark's name and what it measures.
``run``
    Measure the benchmarks, each in a fresh process, and write the results as
    JSON and, optionally, as a Markdown report.
``compare``
    Print, as Markdown, how one results file compares with another.
"""
import argparse
import fnmatch
import json
import os
import sys
from pathlib import Path

from benchmarks import harness

# the run the Benchmark workflow makes: about 270 benchmarks, each spending a
# 20 s budget on its repetitions plus about 5 s on its start-up, setup and
# first call, is about 110 minutes, which is the deadline below, inside the
# job's 120-minute limit; the budget is kept short so that the time goes on
# more benchmarks rather than longer ones: 20 s still gives each dozens to
# thousands of repetitions
BUDGET = 20.0
# the deadline stops the run before the job's limit, so that what was
# measured is still reported
DEADLINE = 110 * 60.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list", help="list the benchmarks")

    run = commands.add_parser("run", help="measure the benchmarks")
    run.add_argument(
        "patterns", nargs="*", metavar="PATTERN",
        help="run only the benchmarks whose names match one of these globs, "
             "such as 'attacks.*'"
    )
    run.add_argument(
        "--budget", type=float, default=BUDGET,
        help=f"seconds each benchmark spends repeating, after its setup and first "
             f"call; the same for every benchmark, so it sets how many repetitions "
             f"each gets, not how long one may take (default {BUDGET:g})"
    )
    run.add_argument(
        "--min-reps", type=int, default=harness.MIN_REPS,
        help=f"repetitions each benchmark runs, unless they pass twice its budget "
             f"(default {harness.MIN_REPS})"
    )
    run.add_argument(
        "--deadline", type=float, default=DEADLINE,
        help=f"seconds for the whole run; later benchmarks are skipped (default {DEADLINE:g})"
    )
    run.add_argument("--out", type=Path, help="write the results here, as JSON")
    run.add_argument("--markdown", type=Path, help="write the report here, as Markdown")
    run.add_argument("--baseline", type=Path, help="compare with this earlier results file in the report")

    compare = commands.add_parser("compare", help="compare two results files")
    compare.add_argument("old", type=Path)
    compare.add_argument("new", type=Path)

    worker = commands.add_parser("_worker")
    worker.add_argument("name")
    worker.add_argument("--budget", type=float, required=True)
    worker.add_argument("--min-reps", type=int, required=True)

    args = parser.parse_args(argv)

    if args.command == "_worker":
        harness.worker(args.name, args.budget, args.min_reps)
        return 0

    if args.command == "list":
        for name, bench in harness.load().items():
            print(f"{name}\n    {bench.description}")
        return 0

    if args.command == "compare":
        print(harness.render(harness.read(args.new), harness.read(args.old)))
        return 0

    # run: select, measure, then write and report
    names = list(harness.load())
    if args.patterns:
        names = [name for name in names if any(fnmatch.fnmatchcase(name, p) for p in args.patterns)]
        if not names:
            parser.error(f"no benchmark matches {' '.join(args.patterns)}")

    baseline = harness.read(args.baseline) if args.baseline else None
    report = harness.run(names, args.budget, args.min_reps, args.deadline)

    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = harness.render(report, baseline)
    if args.markdown:
        args.markdown.write_text(markdown, encoding="utf-8")
    else:
        print(markdown)

    if os.environ.get("GITHUB_ACTIONS") == "true":
        for line in harness.annotations(report):
            print(line)

    failed =[name for name, result in report["benchmarks"].items() if result["status"] == "error"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
