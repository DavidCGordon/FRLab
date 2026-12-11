"""The benchmarks (benchmarks/): each one runs and checks its own result, and the
harness measures, reports and compares as docs/contributing/Benchmarks.md says.

The benchmarks run only when Publish runs them, for a release, so without this
file a benchmark broken by a change to the library would be found only after
that release shipped. Each benchmark's timed function asserts its result (a
recovered state, a known period), so running it once here is a real check.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks import harness

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = harness.load()


@pytest.mark.parametrize("name", [
    pytest.param(name, marks=pytest.mark.slow) if bench.slow else name
    for name, bench in BENCHMARKS.items()
])
def test_every_benchmark_runs_and_checks_its_result(name):
    # Each setup seeds random and np.random itself before building anything
    # random, so this is reproducible on its own.
    run = BENCHMARKS[name].setup()
    run()


def test_every_benchmark_is_named_for_its_suite_and_says_what_it_measures():
    assert len(BENCHMARKS) >= 10
    for name, bench in BENCHMARKS.items():
        assert name == bench.name
        assert name.startswith(bench.group + "."), name
        # The group is the suite: the file in benchmarks/suites/ it is defined in.
        assert bench.setup.__module__ == f"benchmarks.suites.{bench.group}", name
        assert bench.description.endswith("."), name


def test_a_benchmark_repeats_until_its_budget_is_spent_and_at_least_min_reps_times():
    calls = []
    bench = harness.Benchmark("test.count", "test", "Counts its calls.", lambda: lambda: calls.append(1))

    result = harness.measure(bench, budget=0.0, min_reps=7)

    # One untimed-in-the-statistics first call, then the repetitions.
    assert result["reps"] == 7
    assert len(calls) == 8
    assert result["min_s"] <= result["q1_s"] <= result["median_s"] <= result["q3_s"] <= result["max_s"]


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


def test_a_results_file_in_another_format_is_refused(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({**_report("0.1.5", "cpu", {}), "schema": harness.SCHEMA + 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="results format"):
        harness.read(path)


def test_the_command_line_runs_a_benchmark_in_its_own_process_and_writes_both_reports(tmp_path):
    out, markdown = tmp_path / "results.json", tmp_path / "results.md"
    process = subprocess.run(
        [sys.executable, "-m", "benchmarks", "run", "serialization.*", "--budget", "0", "--min-reps", "2",
         "--out", str(out), "--markdown", str(markdown)],
        check=False, cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert process.returncode == 0, process.stderr

    report = harness.read(out)
    assert list(report["benchmarks"]) == ["serialization.json_round_trip"]
    result = report["benchmarks"]["serialization.json_round_trip"]
    assert result["status"] == "ok"
    assert result["reps"] == 2
    # Measured in the worker, cold, which is what makes it comparable.
    assert result["import_s"] > 0
    assert "`serialization.json_round_trip`" in markdown.read_text(encoding="utf-8")
