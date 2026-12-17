"""The benchmark harness (benchmarks/harness.py): it measures, limits, reports
and compares as docs/contributing/Benchmarks.md says.

The benchmarks themselves are not run here. Each is built from the library's
own operations, which the rest of the suite tests, and the Benchmark workflow
runs them all for every release and candidate tag: a benchmark that breaks
fails that run, which says which, and is fixed in a hotfix.
"""
import functools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from benchmarks import harness

ROOT = Path(__file__).resolve().parents[2]


def _sleeping(seconds: float):
    """A benchmark setup whose calls each sleep: for the limit test, whose
    calls run in a child process that imports this module to find it."""
    def run():
        time.sleep(seconds)
    return run


def _exiting(when: str):
    """A benchmark setup whose process exits with code 3, in the setup or in a call."""
    def run():
        os._exit(3)

    if when == "setup":
        run()
    return run


def test_every_benchmark_is_named_for_its_suite_and_says_what_it_measures():
    benchmarks = harness.load()
    assert len(benchmarks) >= 100
    for name, bench in benchmarks.items():
        assert name == bench.name
        # suite.function, or suite.function[case] for one case of several.
        assert re.fullmatch(r"\w+\.\w+(\[\w+\])?", name), name
        assert name.startswith(bench.group + "."), name
        # The group is the suite: the file in benchmarks/suites/ it is defined in.
        assert bench.setup.func.__module__ == f"benchmarks.suites.{bench.group}", name
        assert bench.description.endswith("."), name


def test_cases_register_one_benchmark_each_with_its_arguments():
    calls = []
    before = dict(harness.REGISTRY)
    try:
        @harness.benchmark("Counts {what}.", cases={"a": {"what": "apples"}, "b": {"what": "bees"}}, slow=("b",))
        def counting(what):
            calls.append(what)
            return lambda: None

        added = {name: bench for name, bench in harness.REGISTRY.items() if name not in before}
        assert sorted(added) == ["test_benchmarks.counting[a]", "test_benchmarks.counting[b]"]
        assert added["test_benchmarks.counting[b]"].description == "Counts bees."
        assert [bench.slow for _, bench in sorted(added.items())] == [False, True]
        added["test_benchmarks.counting[a]"].setup()
        assert calls == ["apples"]
    finally:
        harness.REGISTRY.clear()
        harness.REGISTRY.update(before)


def test_same_every_time_accepts_the_first_answer_and_refuses_a_different_one():
    answers = iter([1, 1, 2])
    run = harness.same_every_time(lambda: next(answers))
    run()
    run()
    with pytest.raises(AssertionError, match="different result"):
        run()


def test_a_benchmark_repeats_until_its_budget_is_spent_and_at_least_min_reps_times():
    calls = []
    bench = harness.Benchmark("test.count", "test", "Counts its calls.", lambda: lambda: calls.append(1))

    result = harness.measure(bench, budget=0.0, min_reps=7)

    # One untimed-in-the-statistics first call, then the repetitions.
    assert result["reps"] == 7
    assert len(calls) == 8
    assert result["min_s"] <= result["q1_s"] <= result["median_s"] <= result["q3_s"] <= result["max_s"]


@pytest.mark.slow
def test_a_call_past_its_benchmark_s_limit_is_stopped_and_counted_at_the_limit():
    # Every call sleeps 30 s against a 0.5 s limit: each is stopped, the child
    # process replaced, and the call counted at 0.5 s.
    slow = harness.Benchmark("test.slow", "test", "Sleeps.", functools.partial(_sleeping, 30.0), limit=0.5)
    result = harness.measure(slow, budget=0.0, min_reps=2)
    assert result["first_limited"] is True
    assert result["reps"] == 2
    assert result["limited"] == 2
    assert result["median_s"] == 0.5
    # Calls inside the limit are timed as they are, and none is counted as stopped.
    quick = harness.Benchmark("test.quick", "test", "Sleeps.", functools.partial(_sleeping, 0.01), limit=5.0)
    result = harness.measure(quick, budget=0.0, min_reps=2)
    assert result["first_limited"] is False
    assert result["limited"] == 0
    assert 0.01 <= result["median_s"] < 5.0


@pytest.mark.parametrize("when", ["setup", "call"])
def test_a_limited_benchmark_whose_process_dies_fails_and_is_not_waited_for(when):
    # The process ends without a word, as a crash in compiled code ends one. It
    # is an error at once: not a wait without end, and not a call counted at
    # the limit, which is far longer than this test may take.
    bench = harness.Benchmark("test.dies", "test", "Exits.", functools.partial(_exiting, when), limit=600.0)
    with pytest.raises(RuntimeError, match="test.dies exited with code 3"):
        harness.measure(bench, budget=0.0, min_reps=1)


def test_a_benchmark_s_process_limit_leaves_room_for_its_repetitions():
    # The process limit stops a setup or first call that hangs. It must not
    # stop a benchmark that is only slow: the repetitions stop themselves at
    # their ceiling, max(OVERRUN * budget, MIN_CEILING), and the limit leaves
    # two minutes beyond that for the import, setup and first call.
    for budget in (0.0, 5.0, 20.0, 45.0, 120.0):
        assert harness.limit(budget) >= max(harness.OVERRUN * budget, harness.MIN_CEILING) + 120


def _report(version, cpu, medians, spread=0.01):
    """A results file with the given medians, each with the given relative IQR."""
    return {
        "schema": harness.SCHEMA,
        "created": "2026-12-10T00:00:00+00:00",
        "budget_s": 45.0,
        "min_reps": 5,
        "total_s": 100.0,
        "environment": {
            "python": "3.15.2", "implementation": "CPython", "platform": "Linux x86_64",
            "cpu": cpu, "cpu_count": 4, "commit": None,
            "packages": {"FRLab": version, "numba": "0.68.1", "numpy": "2.5.5"},
        },
        "benchmarks": {
            name: {
                "group": name.split(".")[0], "description": "A workload.", "status": "ok",
                "import_s": 2.0, "setup_s": 0.1, "first_s": 2 * median, "reps": 50,
                "median_s": median, "mean_s": median, "min_s": median * 0.99, "max_s": median * 1.01,
                "stdev_s": 0.0, "q1_s": median * (1 - spread / 2), "q3_s": median * (1 + spread / 2),
            }
            for name, median in medians.items()
        },
    }


def test_a_change_counts_only_beyond_the_noise_floor_and_both_spreads():
    old = _report("0.1.5", "cpu", {"a.x": 1.0})["benchmarks"]["a.x"]
    for median, words in ((1.03, "≈"), (0.97, "≈"), (1.20, "slower"), (0.80, "faster")):
        new = _report("0.1.6", "cpu", {"a.x": median})["benchmarks"]["a.x"]
        assert words in harness.change(old, new), median
    # A spread of 20% in each run makes even a 30% change indistinguishable.
    noisy_old = _report("0.1.5", "cpu", {"a.x": 1.0}, spread=0.2)["benchmarks"]["a.x"]
    noisy_new = _report("0.1.6", "cpu", {"a.x": 1.3}, spread=0.2)["benchmarks"]["a.x"]
    assert "≈" in harness.change(noisy_old, noisy_new)


def test_a_comparison_names_new_and_dropped_benchmarks_and_warns_of_other_hardware():
    old = _report("0.1.5", "EPYC 7763", {"a.kept": 1.0, "a.dropped": 1.0})
    new = _report("0.1.6", "EPYC 9V74", {"a.kept": 2.0, "a.added": 1.0})

    markdown = harness.render(new, old)

    assert "Compared with FRLab 0.1.5" in markdown
    assert "different CPU" in markdown
    added = next(line for line in markdown.splitlines() if line.startswith("| `a.added` |"))
    assert added.endswith(" — | new |")
    assert "Only in the baseline: `a.dropped`." in markdown
    kept = next(line for line in markdown.splitlines() if line.startswith("| `a.kept` |"))
    assert "+100% slower" in kept
    assert "different CPU" not in harness.render(new, _report("0.1.5", "EPYC 9V74", {"a.kept": 1.0}))


def test_failures_skips_and_limits_are_flagged_on_the_workflow_run():
    report = _report("0.1.6", "cpu", {"a.fine": 1.0, "a.limited": 1.0, "a.broken": 1.0, "a.late": 1.0})
    report["benchmarks"]["a.limited"].update(limit_s=10.0, limited=2, first_limited=False)
    report["benchmarks"]["a.broken"].update(status="error", detail="Traceback ...\nValueError: Inconsistent!")
    report["benchmarks"]["a.late"].update(status="skipped", detail="the run's deadline passed before it started")

    lines = harness.annotations(report)

    assert lines == [
        "::warning title=Benchmark a.limited hit its limit::2 of 50 repetitions stopped at 10.00 s",
        "::error title=Benchmark a.broken failed::ValueError: Inconsistent!",
        "::warning title=Benchmark a.late skipped::the run's deadline passed before it started",
    ]


def test_a_results_file_in_another_format_is_refused(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({**_report("0.1.5", "cpu", {}), "schema": harness.SCHEMA + 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="results format"):
        harness.read(path)


def test_the_command_line_runs_a_benchmark_in_its_own_process_and_writes_both_reports(tmp_path):
    out, markdown = tmp_path / "results.json", tmp_path / "results.md"
    process = subprocess.run(
        [sys.executable, "-m", "benchmarks", "run", "serialization.anf_round_trip", "--budget", "0", "--min-reps", "2",
         "--out", str(out), "--markdown", str(markdown)],
        check=False, cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert process.returncode == 0, process.stderr

    report = harness.read(out)
    assert list(report["benchmarks"]) == ["serialization.anf_round_trip"]
    result = report["benchmarks"]["serialization.anf_round_trip"]
    assert result["status"] == "ok"
    assert result["reps"] == 2
    # Measured in the worker, cold, which is what makes it comparable.
    assert result["import_s"] > 0
    assert "`serialization.anf_round_trip`" in markdown.read_text(encoding="utf-8")
