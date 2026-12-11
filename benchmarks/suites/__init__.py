"""The benchmark suites: one module per group of the library's workloads.

Each module's name is its benchmarks' group, and the first part of their
names: ``registers.lfsr_period_compiled`` is in ``registers.py``. In a module,
each benchmark is a function decorated with `benchmarks.harness.benchmark`: it
builds its inputs and returns the function that is timed, which checks its own
result, so a benchmark cannot get faster by getting wrong.

The sizes are chosen so that one repetition takes between about 20 ms and a
few seconds on a CI runner: long enough that timer resolution and per-call
overhead do not matter, short enough that the budget holds many repetitions.

A benchmark's name, and what its timed function does, are what make its
numbers comparable from one release to the next. Change one only on purpose,
and then rename it, so that a comparison never sets two different workloads
side by side. Moving a benchmark to another suite renames it too.

Importing this package registers every suite. The order below is the order a
run measures them in.
"""
from benchmarks.suites import registers
from benchmarks.suites import compilation
from benchmarks.suites import boolean
from benchmarks.suites import synthesis
from benchmarks.suites import root_counting
from benchmarks.suites import serialization
from benchmarks.suites import attacks
