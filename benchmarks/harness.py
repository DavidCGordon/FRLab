"""Measuring the benchmarks, and reporting and comparing what was measured.

Each benchmark runs in a fresh Python process, so nothing one benchmark
compiled, cached or allocated changes what the next one measures, and each
process reports four separate times:

- ``import_s``: ``import FRLab``, cold;
- ``setup_s``: building the inputs (registers, keystreams), untimed in the
  results;
- ``first_s``: the first call, which pays for numba compiling whatever it
  touches first;
- the repetitions after it, the steady state, which is what a benchmark's
  headline number (the median) describes.

The budget is the seconds each benchmark spends on its repetitions, counted
from the end of the first call, with the garbage collection between
repetitions included. Repetitions start while the budget lasts, and at least
``min_reps`` run, unless that would pass a ceiling of twice the budget (or
`MIN_CEILING`, if more). The budget is the same for every benchmark, so a
fast one gathers thousands of samples and a slow one a handful; it limits
neither one repetition nor the whole run, which the deadline in `run` does.
Startup costs therefore cannot dominate the headline numbers, and are still
reported, because a user pays them too. docs/contributing/Benchmarks.md
("The budget") gives worked numbers.
"""
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

# The format of a results file. Raise it when a field changes meaning, so that
# `compare` can refuse files it would misread.
SCHEMA = 1

ROOT = Path(__file__).resolve().parents[1]

# A benchmark repeats at least this often, so that its median and spread mean
# something...
MIN_REPS = 5
# ...unless that would take more than twice its budget (and at least a
# minute): then it stops after the repetition that crosses that ceiling, so a
# regression that makes a repetition take minutes cannot spend the budgets of
# the benchmarks after it.
OVERRUN = 2.0
MIN_CEILING = 60.0
MAX_REPS = 100_000

# The dependencies whose versions a result depends on.
PACKAGES = ("FRLab", "numba", "llvmlite", "numpy", "galois", "python-sat", "sympy")


@dataclass(frozen=True)
class Benchmark:
    """One workload: its name, group, what it measures, and how to set it up.

    ``setup`` builds the inputs and returns the function that is timed. That
    function checks its own result (a recovered state, a known period), so a
    change that makes a benchmark faster by making it wrong fails instead.
    """

    name: str
    group: str
    description: str
    setup: Callable[[], Callable[[], None]]
    # Several seconds a repetition: the test that runs every benchmark once
    # marks these slow.
    slow: bool = False


REGISTRY: dict[str, Benchmark] = {}


def benchmark(description: str, *, slow: bool = False):
    """Register the decorated setup function as the benchmark ``suite.name``.

    The suite, which is also the benchmark's group, is the module it is
    defined in: ``registers.lfsr_period_compiled`` is ``lfsr_period_compiled``
    in ``benchmarks/suites/registers.py``.
    """
    def register(setup: Callable[[], Callable[[], None]]):
        group = setup.__module__.rsplit(".", 1)[-1]
        name = f"{group}.{setup.__name__}"
        if name in REGISTRY:
            raise ValueError(f"benchmark {name} is defined twice")
        REGISTRY[name] = Benchmark(name, group, description, setup, slow)
        return setup
    return register


def load() -> dict[str, Benchmark]:
    """Every benchmark, suite by suite in the order the run measures them."""
    import benchmarks.suites  # noqa: F401  (importing the suites registers them)
    return REGISTRY


# ── measuring one benchmark, in its own process ─────────────────────────────

def measure(bench: Benchmark, budget: float, min_reps: int = MIN_REPS) -> dict:
    """Set up ``bench``, call it once, then repeat it for ``budget`` seconds.

    :param bench: The benchmark.
    :type bench: Benchmark
    :param budget: Seconds of repetitions after the first call.
    :type budget: float
    :param min_reps: Repetitions to run, if they fit under the ceiling.
    :type min_reps: int
    :return: The times, in seconds, and summary statistics of the repetitions.
    :rtype: dict
    """
    start = time.perf_counter()
    run = bench.setup()
    setup_s = time.perf_counter() - start

    start = time.perf_counter()
    run()
    first_s = time.perf_counter() - start

    times: list[float] = []
    ceiling = max(OVERRUN * budget, MIN_CEILING)
    began = time.perf_counter()
    while len(times) < MAX_REPS:
        # Collect between repetitions, untimed, so one repetition's garbage is
        # not charged to the next.
        gc.collect()
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
        elapsed = time.perf_counter() - began
        if len(times) >= min_reps and elapsed >= budget:
            break
        if elapsed >= ceiling:
            break

    if len(times) >= 2:
        q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
    else:
        q1 = q3 = times[0]
    return {
        "status": "ok",
        "setup_s": setup_s,
        "first_s": first_s,
        "reps": len(times),
        "median_s": statistics.median(times),
        "mean_s": statistics.fmean(times),
        "min_s": min(times),
        "max_s": max(times),
        "stdev_s": statistics.stdev(times) if len(times) >= 2 else 0.0,
        "q1_s": q1,
        "q3_s": q3,
    }


def worker(name: str, budget: float, min_reps: int) -> None:
    """Measure one benchmark and print its result as one line of JSON.

    This runs in the fresh process `run` starts for each benchmark, so the
    import it times is cold.
    """
    start = time.perf_counter()
    import FRLab
    import_s = time.perf_counter() - start

    import logging
    FRLab.logging.level = logging.WARNING

    benchmarks = load()
    result = measure(benchmarks[name], budget, min_reps)
    result["import_s"] = import_s
    print(json.dumps(result))


# ── running them all ─────────────────────────────────────────────────────────

def _environment() -> dict:
    """What the numbers depend on besides the code: interpreter, CPU, packages."""
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    commit = os.environ.get("GITHUB_SHA")
    if not commit:
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "packages": packages,
        "commit": commit,
    }


def run(names: list[str], budget: float, min_reps: int, deadline: float) -> dict:
    """Measure each named benchmark in a fresh process, one after another.

    :param names: The benchmarks to run, in order.
    :type names: list[str]
    :param budget: Seconds of repetitions for each benchmark.
    :type budget: float
    :param min_reps: Repetitions each benchmark runs, unless they pass twice its budget.
    :type min_reps: int
    :param deadline: Seconds for the whole run. A benchmark not started by
        then is reported as skipped, and one still running is stopped.
    :type deadline: float
    :return: The results file's contents.
    :rtype: dict
    """
    benchmarks = load()
    started = time.perf_counter()
    results = {}
    for i, name in enumerate(names, 1):
        bench = benchmarks[name]
        entry = {"group": bench.group, "description": bench.description}
        remaining = deadline - (time.perf_counter() - started)
        if remaining <= 0:
            entry.update(status="skipped", detail="the run's deadline passed before it started")
            results[name] = entry
            print(f"[{i}/{len(names)}] {name}: skipped (deadline)", file=sys.stderr, flush=True)
            continue
        command = [sys.executable, "-m", "benchmarks", "_worker", name,
                   "--budget", str(budget), "--min-reps", str(min_reps)]
        try:
            process = subprocess.run(command, check=False, cwd=ROOT, capture_output=True, text=True,
                                     timeout=remaining)
        except subprocess.TimeoutExpired:
            entry.update(status="error", detail="stopped at the run's deadline")
        else:
            lines = [line for line in process.stdout.splitlines() if line.strip()]
            if process.returncode == 0 and lines:
                entry.update(json.loads(lines[-1]))
            else:
                tail = "\n".join((process.stderr or process.stdout).splitlines()[-15:])
                entry.update(status="error", detail=tail)
        results[name] = entry
        if entry["status"] == "ok":
            print(f"[{i}/{len(names)}] {name}: {_duration(entry['median_s'])} median of "
                  f"{entry['reps']} (first call {_duration(entry['first_s'])})", file=sys.stderr, flush=True)
        else:
            print(f"[{i}/{len(names)}] {name}: {entry['status']}\n{entry['detail']}", file=sys.stderr, flush=True)

    return {
        "schema": SCHEMA,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "budget_s": budget,
        "min_reps": min_reps,
        "total_s": time.perf_counter() - started,
        "environment": _environment(),
        "benchmarks": results,
    }


# ── reporting ────────────────────────────────────────────────────────────────

def _duration(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds * 1e6:.0f} µs"


def _spread(result: dict) -> float:
    """The interquartile range, relative to the median."""
    return (result["q3_s"] - result["q1_s"]) / result["median_s"]


# A change smaller than this is never reported as one: shared CI runners vary
# by a few percent from run to run however stable a benchmark is.
NOISE_FLOOR = 0.05


def change(old: dict, new: dict) -> str:
    """How ``new``'s median compares with ``old``'s, in words a table can hold.

    A change counts only when it exceeds both medians' relative spreads added
    together, and at least `NOISE_FLOOR`; anything smaller is reported as
    within noise.
    """
    ratio = new["median_s"] / old["median_s"]
    percent = (ratio - 1) * 100
    noise = max(NOISE_FLOOR, _spread(old) + _spread(new))
    if abs(ratio - 1) <= noise:
        return f"≈ ({percent:+.0f}%)"
    if ratio > 1:
        return f"**{percent:+.0f}% slower**"
    return f"{percent:+.0f}% faster"


def _describe(report: dict) -> str:
    env = report["environment"]
    packages = env["packages"]
    return (f"Python {env['python']} on {env['platform']}, {env['cpu']} ({env['cpu_count']} CPUs); "
            f"numba {packages.get('numba')}, numpy {packages.get('numpy')}")


def _version(report: dict) -> str:
    return report["environment"]["packages"].get("FRLab") or "unknown"


def render(report: dict, baseline: dict | None = None) -> str:
    """The report as Markdown: one row per benchmark, against ``baseline`` if given."""
    lines = [f"## Benchmarks: FRLab {_version(report)}", "", _describe(report) + ".", ""]
    lines.append(
        f"Each benchmark ran in a fresh process: after its first call, which "
        f"includes numba's compilation and is shown separately, it repeated for "
        f"{report['budget_s']:g} s and at least {report['min_reps']} times. "
        f"The median is of those repetitions, and the spread is half their "
        f"interquartile range, relative to the median. The whole run took {_duration(report['total_s'])}."
    )
    lines.append("")
    if baseline is not None:
        lines.append(f"Compared with FRLab {_version(baseline)}: {_describe(baseline)}.")
        if baseline["environment"]["cpu"] != report["environment"]["cpu"]:
            lines.append("")
            lines.append("> [!WARNING]")
            lines.append("> The baseline ran on a different CPU, so part of every change "
                         "below may be the hardware's.")
        lines.append("")

    header = "| Benchmark | Median | Spread | Reps | First call |"
    rule = "|---|---:|---:|---:|---:|"
    if baseline is not None:
        header += f" {_version(baseline)} | Change |"
        rule += "---:|---|"
    lines += [header, rule]
    old_results = baseline["benchmarks"] if baseline is not None else {}
    for name, result in report["benchmarks"].items():
        if result["status"] != "ok":
            row = f"| `{name}` | {result['status']} | | | |"
            if baseline is not None:
                row += " | |"
            lines.append(row)
            continue
        row = (f"| `{name}` | {_duration(result['median_s'])} | ±{_spread(result) * 50:.1f}% "
               f"| {result['reps']} | {_duration(result['first_s'])} |")
        if baseline is not None:
            old = old_results.get(name)
            if old is None or old.get("status") != "ok":
                row += " — | new |"
            else:
                row += f" {_duration(old['median_s'])} | {change(old, result)} |"
        lines.append(row)
    if baseline is not None:
        gone = [name for name in old_results if name not in report["benchmarks"]]
        if gone:
            lines += ["", "Only in the baseline: " + ", ".join(f"`{name}`" for name in gone) + "."]

    imports = [result["import_s"] for result in report["benchmarks"].values() if result["status"] == "ok"]
    if imports:
        lines += ["", (f"`import FRLab`, cold: {_duration(statistics.median(imports))} "
                       f"(median of the {len(imports)} benchmark processes).")]

    failed = {name: result for name, result in report["benchmarks"].items() if result["status"] != "ok"}
    for name, result in failed.items():
        lines += ["", f"**`{name}`: {result['status']}**", "", "```", result.get("detail", ""), "```"]

    lines += ["", "<details><summary>What each benchmark measures</summary>", ""]
    for name, result in report["benchmarks"].items():
        lines.append(f"- `{name}`: {result['description']}")
    lines += ["", "</details>", ""]
    return "\n".join(lines)


def read(path: Path) -> dict:
    """A results file, refused if it was written in another format."""
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != SCHEMA:
        raise ValueError(f"{path} has results format {report.get('schema')!r}; this harness reads {SCHEMA}")
    return report
