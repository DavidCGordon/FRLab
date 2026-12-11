"""FRLab's benchmarks: wall-clock timings of the library's main workloads.

Run from the repository root, with FRLab installed::

    python -m benchmarks list                       # what there is
    python -m benchmarks run 'attacks.*' --budget 5 # one suite, quickly
    python -m benchmarks run --out results.json --markdown results.md
    python -m benchmarks compare old.json new.json  # one run against another

The workflow Benchmark (.github/workflows/benchmark.yml) runs them for every
release and candidate tag, compared with the release before; the report is the
run's summary, and ``benchmarks.json`` and ``benchmarks.md`` are its
``benchmarks`` artifact. See docs/contributing/Benchmarks.md. The benchmarks themselves are in suites/, one
file per group; the registers they share are in targets.py. None of this is
part of the package.
"""
