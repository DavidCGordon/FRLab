"""FRLab's benchmarks: wall-clock timings of the library's main workloads.

Run from the repository root, with FRLab installed::

    python -m benchmarks list                       # what there is
    python -m benchmarks run --budget 5             # a quick local pass
    python -m benchmarks run --out results.json --markdown results.md
    python -m benchmarks compare old.json new.json  # one run against another

Publish runs them for every release and attaches ``benchmarks.json`` and
``benchmarks.md`` to its GitHub Release, compared with the release before; see
docs/contributing/Benchmarks.md. They are not part of the package.
"""
