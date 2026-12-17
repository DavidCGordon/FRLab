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
import functools
import gc
import importlib
import json
import multiprocessing
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from multiprocessing import connection
from pathlib import Path

# the format of a results file: raise it when a field changes meaning, so that
# `compare` can refuse files it would misread
SCHEMA = 1

ROOT = Path(__file__).resolve().parents[1]

# a benchmark repeats at least this often, so that its median and spread mean
# something...
MIN_REPS = 5
# ...unless that would take more than twice its budget (and at least a
# minute): then it stops after the repetition that crosses that ceiling, so a
# regression that makes a repetition take minutes cannot spend the budgets of
# the benchmarks after it
OVERRUN = 2.0
MIN_CEILING = 60.0


def limit(budget: float) -> float:
    """Seconds a benchmark's whole process may take: its import, setup, first
    call and repetitions.

    Its repetitions stop themselves (above), but nothing else does: a setup or
    first call that hangs is stopped here, reported as an error, and the run
    goes on to the next benchmark, rather than spending the run's deadline.
    """
    return max(3 * budget, budget + 180)


MAX_REPS = 100_000

# the dependencies whose versions a result depends on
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
    # several seconds a repetition: the test that runs every benchmark once
    # marks these slow
    slow: bool = False
    # seconds one call may take before it is stopped and counted at this
    # value: for workloads whose time varies by orders of magnitude from one
    # call to the next, such as SAT solving (see `measure`)
    limit: float | None = None


REGISTRY: dict[str, Benchmark] = {}


def benchmark(
    description: str,
    *,
    cases: dict[str, dict] | None = None,
    slow: bool | Collection[str] = False,
    limit: float | None = None
):
    """Register the decorated setup function as the benchmark ``suite.name``.

    The suite, which is also the benchmark's group, is the module it is
    defined in: ``registers.lfsr_period_compiled`` is ``lfsr_period_compiled``
    in ``benchmarks/suites/registers.py``.

    With ``cases``, one benchmark is registered per case instead, as
    ``suite.name[case]``: the setup function is called with the case's
    keyword arguments, and the description is formatted with them.

    :param description: What the benchmark measures, as one sentence.
    :type description: str
    :param cases: Case names, each mapped to the keyword arguments its setup
        is called with.
    :type cases: dict[str, dict] | None
    :param slow: Whether a repetition takes several seconds, so that the test
        running every benchmark once marks it slow: for every case, or for
        the cases named.
    :type slow: bool | Collection[str]
    :param limit: Seconds one call may take: a call that takes longer is
        stopped and counted at the limit, as `measure` describes.
    :type limit: float | None
    """
    def register(setup: Callable[..., Callable[[], None]]):
        group = setup.__module__.rsplit(".", 1)[-1]
        variants = {None: {}} if cases is None else cases

        for case, kwargs in variants.items():
            name = f"{group}.{setup.__name__}" + ("" if case is None else f"[{case}]")
            if name in REGISTRY:
                raise ValueError(f"benchmark {name} is defined twice")

            is_slow = slow if isinstance(slow, bool) else case in slow
            REGISTRY[name] = Benchmark(
                name, group, description.format(**kwargs),
                functools.partial(setup, **kwargs), is_slow, limit
            )

        return setup
    return register


def same_every_time(compute: Callable[[], object]) -> Callable[[], None]:
    """A timed function that checks ``compute`` returns, every time, what it
    returned the first time.

    For results with no closed form to check against: the first call, which
    the run times separately, records the answer, and every repetition after
    it must reproduce it.
    """
    first = []

    def run():
        result = compute()
        if first:
            assert result == first[0], "a repetition gave a different result from the first call"
        else:
            first.append(result)
    return run


def load(suite: str | None = None) -> dict[str, Benchmark]:
    """Every benchmark, suite by suite in the order the run measures them; or,
    given a suite's name, at least that suite's benchmarks.

    Importing a suite registers its benchmarks. A worker imports only the
    suite it measures, which spares it the imports of all the others.
    """
    from benchmarks.suites import SUITES
    for name in SUITES if suite is None else (suite,):
        importlib.import_module(f"benchmarks.suites.{name}")
    return REGISTRY


# ── measuring one benchmark, in its own process ─────────────────────────────

class _InProcess:
    """Calls a benchmark in this process: the usual way."""

    def __init__(self, bench: Benchmark):
        start = time.perf_counter()
        self.run = bench.setup()
        self.setup_s = time.perf_counter() - start

    def call(self) -> tuple[float, bool]:
        # collect first, untimed, so one call's garbage is not charged to the next
        gc.collect()
        start = time.perf_counter()
        self.run()
        return time.perf_counter() - start, False

    def close(self) -> None:
        pass


def _limited_child(
    module: str,
    function: str,
    args: tuple,
    kwargs: dict,
    conn
) -> None:
    """The process a limited benchmark's calls run in (`_Limited`): set up,
    then time one call for each request, until told to stop.

    The setup function is found by its module and name, which a fresh process
    can import, and called with the arguments its partial holds.
    """
    try:
        import logging

        import FRLab
        FRLab.logging.level = logging.WARNING

        start = time.perf_counter()
        run = getattr(importlib.import_module(module), function)(*args, **kwargs)
        conn.send(("ready", time.perf_counter() - start))

        # one timed call per request, until told to stop
        while conn.recv() == "call":
            gc.collect()
            start = time.perf_counter()
            run()
            conn.send(("done", time.perf_counter() - start))
    except Exception:  # noqa: BLE001  (reported to the parent, which raises it)
        conn.send(("error", traceback.format_exc()))


class _Limited:
    """Calls a benchmark in a child process, so that a call past the
    benchmark's limit can be stopped: a thread cannot be, and a call into a
    SAT solver holds the interpreter until it returns.

    A call that reaches the limit is stopped, counted at the limit, and the
    child replaced by a fresh one, set up again, for the calls after it.
    """

    def __init__(self, bench: Benchmark):
        self.bench = bench
        self.context = multiprocessing.get_context("spawn")
        self.setup_s = self._start()

    def _start(self) -> float:
        self.conn, child = self.context.Pipe()
        setup = self.bench.setup
        args = (setup.func.__module__, setup.func.__qualname__, setup.args, dict(setup.keywords), child)

        self.process = self.context.Process(target=_limited_child, args=args, daemon=True)
        self.process.start()
        return self._answer(None)

    def _answer(self, timeout: float | None) -> float | None:
        """The time the child sends, or None if it sends nothing within `timeout` seconds.

        The child's exit is waited for as well as its answer: one that dies
        without an answer (a crash in compiled code) leaves the pipe open
        while this process still holds the child's end of it, and waiting on
        the pipe alone would then never return.

        :raises RuntimeError: If the child reports an error, or exits without an answer.
        """
        if not connection.wait([self.conn, self.process.sentinel], timeout):
            return None

        # a child that has answered and then exited is read first; one that
        # has not leaves the pipe empty, or broken once its end is closed
        try:
            kind, value = self.conn.recv() if self.conn.poll() else ("exited", None)
        except (EOFError, OSError):
            kind, value = "exited", None

        if kind == "exited":
            self.process.join()
            raise RuntimeError(
                f"the process of benchmark {self.bench.name} exited with code "
                f"{self.process.exitcode} before it answered")
        if kind == "error":
            raise RuntimeError(value)
        return value

    def call(self) -> tuple[float, bool]:
        self.conn.send("call")
        elapsed = self._answer(self.bench.limit)
        if elapsed is not None:
            return elapsed, False

        # past the limit: stop the child and set up a fresh one for the next call
        self.process.kill()
        self.process.join()
        self._start()
        return self.bench.limit, True

    def close(self) -> None:
        if self.process.is_alive():
            self.conn.send("stop")
            self.process.join(5)
            if self.process.is_alive():
                self.process.kill()


def measure(
    bench: Benchmark,
    budget: float,
    min_reps: int = MIN_REPS
) -> dict:
    """Set up ``bench``, call it once, then repeat it for ``budget`` seconds.

    A benchmark with a ``limit`` runs its calls in a child process, and a call
    that takes longer than the limit is stopped and counted at the limit:
    ``limited`` says how many were. The median counts those calls at the
    limit, so it stays meaningful unless half of them reach it. Setting up a
    replacement child after a stopped call is not timed.

    :param bench: The benchmark.
    :type bench: Benchmark
    :param budget: Seconds of repetitions after the first call.
    :type budget: float
    :param min_reps: Repetitions to run, if they fit under the ceiling.
    :type min_reps: int
    :return: The times, in seconds, and summary statistics of the repetitions.
    :rtype: dict
    """
    runner = _Limited(bench) if bench.limit is not None else _InProcess(bench)
    try:
        first_s, first_limited = runner.call()

        times: list[float] = []
        limited = 0
        ceiling = max(OVERRUN * budget, MIN_CEILING)
        began = time.perf_counter()
        while len(times) < MAX_REPS:
            elapsed_call, was_limited = runner.call()
            times.append(elapsed_call)
            limited += was_limited

            # stop once the budget and the minimum are both met, or at the ceiling
            elapsed = time.perf_counter() - began
            if len(times) >= min_reps and elapsed >= budget:
                break
            if elapsed >= ceiling:
                break
    finally:
        runner.close()

    if len(times) >= 2:
        q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
    else:
        q1 = q3 = times[0]

    result = {
        "status": "ok",
        "setup_s": runner.setup_s,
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

    if bench.limit is not None:
        result.update(limit_s=bench.limit, limited=limited, first_limited=first_limited)
    return result


def worker(
    name: str,
    budget: float,
    min_reps: int
) -> None:
    """Measure one benchmark and print its result as one line of JSON.

    This runs in the fresh process `run` starts for each benchmark, so the
    import it times is cold.
    """
    start = time.perf_counter()
    import FRLab
    import_s = time.perf_counter() - start

    import logging
    FRLab.logging.level = logging.WARNING

    benchmarks = load(name.split(".", 1)[0])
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

    # the commit from CI if it says, otherwise from git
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


def run(
    names: list[str],
    budget: float,
    min_reps: int,
    deadline: float
) -> dict:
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

        # skip what the deadline leaves no time for
        remaining = deadline - (time.perf_counter() - started)
        if remaining <= 0:
            entry.update(status="skipped", detail="the run's deadline passed before it started")
            results[name] = entry
            print(f"[{i}/{len(names)}] {name}: skipped (deadline)", file=sys.stderr, flush=True)
            continue

        # measure it in a fresh process, stopped at its limit or the deadline
        command = [
            sys.executable, "-m", "benchmarks", "_worker", name,
            "--budget", str(budget), "--min-reps", str(min_reps)
        ]
        try:
            process = subprocess.run(
                command, check=False, cwd=ROOT, capture_output=True, text=True,
                timeout=min(remaining, limit(budget))
            )
        except subprocess.TimeoutExpired:
            if remaining <= limit(budget):
                entry.update(status="error", detail="stopped at the run's deadline")
            else:
                entry.update(
                    status="error",
                    detail=f"stopped after {limit(budget):g} s, its limit: it hung, or has grown far slower"
                )
        else:
            lines = [line for line in process.stdout.splitlines() if line.strip()]
            if process.returncode == 0 and lines:
                entry.update(json.loads(lines[-1]))
            else:
                tail = "\n".join((process.stderr or process.stdout).splitlines()[-15:])
                entry.update(status="error", detail=tail)

        results[name] = entry
        if entry["status"] == "ok":
            print(
                f"[{i}/{len(names)}] {name}: {_duration(entry['median_s'])} median of "
                f"{entry['reps']} (first call {_duration(entry['first_s'])})", file=sys.stderr, flush=True
            )
        else:
            print(
                f"[{i}/{len(names)}] {name}: {entry['status']}\n{entry['detail']}",
                file=sys.stderr, flush=True
            )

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


# a change smaller than this is never reported as one: shared CI runners vary
# by a few percent from run to run however stable a benchmark is
NOISE_FLOOR = 0.05


def change(
    old: dict,
    new: dict
) -> str:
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
    return (
        f"Python {env['python']} on {env['platform']}, {env['cpu']} ({env['cpu_count']} CPUs); "
        f"numba {packages.get('numba')}, numpy {packages.get('numpy')}"
    )


def _version(report: dict) -> str:
    return report["environment"]["packages"].get("FRLab") or "unknown"


def render(
    report: dict,
    baseline: dict | None = None
) -> str:
    """The report as Markdown: one row per benchmark, against ``baseline`` if given."""
    # heading, environment and method:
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
            lines.append(
                "> The baseline ran on a different CPU, so part of every change "
                "below may be the hardware's."
            )
        lines.append("")

    # the table, one row per benchmark:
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

        # a dagger marks a median that counts calls stopped at their limit
        mark = " †" if result.get("limited") or result.get("first_limited") else ""
        row = (
            f"| `{name}` | {_duration(result['median_s'])}{mark} | ±{_spread(result) * 50:.1f}% "
            f"| {result['reps']} | {_duration(result['first_s'])} |"
        )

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

    # notes under the table: import time, stopped calls, failures
    imports = [result["import_s"] for result in report["benchmarks"].values() if result["status"] == "ok"]
    if imports:
        lines += ["", (
            f"`import FRLab`, cold: {_duration(statistics.median(imports))} "
            f"(median of the {len(imports)} benchmark processes)."
        )]

    stopped = {
        name: result for name, result in report["benchmarks"].items()
        if result["status"] == "ok" and (result.get("limited") or result.get("first_limited"))
    }
    if stopped:
        lines += ["", "† Calls stopped at their limit, and counted at it in the median:", ""]
        for name, result in stopped.items():
            first = ", and the first call" if result.get("first_limited") else ""
            lines.append(
                f"- `{name}`: {result['limited']} of {result['reps']} repetitions{first}, "
                f"at {_duration(result['limit_s'])}"
            )

    failed = {name: result for name, result in report["benchmarks"].items() if result["status"] != "ok"}
    for name, result in failed.items():
        lines += ["", f"**`{name}`: {result['status']}**", "", "```", result.get("detail", ""), "```"]

    lines += ["", "<details><summary>What each benchmark measures</summary>", ""]
    for name, result in report["benchmarks"].items():
        lines.append(f"- `{name}`: {result['description']}")
    lines += ["", "</details>", ""]

    return "\n".join(lines)


def annotations(report: dict) -> list[str]:
    """GitHub Actions workflow commands that flag the run's problems on its
    page: an error for each benchmark that failed, a warning for each whose
    calls were stopped at their limit.

    An annotation is one line, so a failure's detail is cut to its last line,
    which for a traceback is the exception.
    """
    lines = []
    for name, result in report["benchmarks"].items():
        if result["status"] == "error":
            detail = (result.get("detail") or "").strip().splitlines()
            lines.append(f"::error title=Benchmark {name} failed::{detail[-1] if detail else 'no detail'}")
        elif result["status"] == "skipped":
            lines.append(f"::warning title=Benchmark {name} skipped::{result.get('detail', '')}")
        elif result.get("limited") or result.get("first_limited"):
            lines.append(
                f"::warning title=Benchmark {name} hit its limit::"
                f"{result['limited']} of {result['reps']} repetitions "
                f"stopped at {_duration(result['limit_s'])}"
            )

    return lines


def read(path: Path) -> dict:
    """A results file, refused if it was written in another format."""
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != SCHEMA:
        raise ValueError(
            f"{path} has results format {report.get('schema')!r}; this harness reads {SCHEMA}"
        )
    return report
