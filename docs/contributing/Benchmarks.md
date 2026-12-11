# Benchmarks

The benchmarks time the library's main workloads, so that one release's speed
can be compared with another's. They live in `benchmarks/` at the repository
root, outside the package, and Publish runs them for every release.

## What is measured

Each benchmark is one workload a user of the library runs, sized so that one
repetition takes between about 10 ms and a few seconds:

| Group | Workloads |
|---|---|
| `registers` | the period of an LFSR, compiled and uncompiled, and of a chained CMPR; clocking a CMPR from a Python loop, and uncompiled |
| `compilation` | building a CMPR and compiling its update with numba |
| `boolean` | generating optimized update code; deriving equations by composition and ANF translation; annihilators |
| `synthesis` | Berlekamp–Massey on 200,000 bits |
| `root_counting` | monomial profiles and linear-complexity bounds |
| `serialization` | a JSON round trip |
| `attacks` | NAA, RAA and FAA, each on both offline paths; cube attacks with linear and nonlinear superpolys |

`python -m benchmarks list` prints each one's name and what it does. Each
benchmark checks its own result, such as a recovered secret state or a
register's known period, so a change cannot make a benchmark faster by making
it wrong. `test/spec_tests/test_benchmarks.py` runs every benchmark once on
every PR, so a change that breaks one fails CI rather than the next release.

## How a run works

Each benchmark runs in a fresh Python process, so nothing that one benchmark
compiled or cached affects another. The process times four things separately:

1. `import FRLab`, cold;
2. building the inputs (not reported in the table);
3. the **first call**, which includes numba compiling what it touches first;
4. the **repetitions** after it, until the budget (45 s in Publish) is spent
   and at least 5 have run.

The headline number is the **median** of the repetitions, so start-up costs do
not dominate it. They are still reported, because a user pays them too. A
benchmark whose repetitions take so long that 5 would pass twice its budget, or
a minute if that is more, stops after the repetition that crosses that
ceiling, so a regression in one benchmark cannot take the time of the
benchmarks after it.

The 17 benchmarks take about 16 minutes. The run stops itself at 24 minutes,
reports anything it did not reach as skipped, and still writes what it
measured; the job's limit is 30 minutes.

## Where the results go

In the Publish run for a release `vM.m.p`:

1. **benchmark** installs the wheel that the run's build job made, which is
   the file the release ships, and runs the benchmarks of the tagged commit
   against it. It downloads `benchmarks.json` from the GitHub Release of the
   release before, the highest `vM.m.p` tag below this one, and compares with
   it. The comparison is the run's summary, under **Benchmark**.
2. **record-benchmarks** attaches `benchmarks.json` and `benchmarks.md` to the
   release's GitHub Release, where the next release's run finds them.

Release assets do not expire, so every release's results stay available for
later comparison. Nothing waits for the benchmarks: the release and the PyPI
upload finish first, and a failed benchmark fails only these two jobs. A
failed run leaves no `benchmarks.json` on its release, and the next release is
then compared with nothing.

## Reading a comparison

The **spread** is half the interquartile range of the repetitions, relative to
the median. A change counts only when it is larger than both runs' relative
interquartile ranges added together, and larger than 5%. Anything smaller is
shown as `≈`, because shared CI runners vary by a few percent from run to run.

GitHub's runners are not all the same machine. Each results file records the
CPU it ran on, and a comparison between different CPUs carries a warning:
part of every change may then be the hardware's. A change that matters should
be checked by running both versions on one machine.

## Running them yourself

From the repository root, with FRLab installed (`pip install -e .`):

```bash
python -m benchmarks list
python -m benchmarks run --budget 5                  # a quick pass, about 3 minutes
python -m benchmarks run 'attacks.*' --budget 20      # one group
python -m benchmarks run --out new.json --markdown new.md --baseline old.json
python -m benchmarks compare old.json new.json        # Markdown, to stdout
```

To compare two versions on your own machine, run the benchmarks with each
version installed, then `compare` the two files. A release's own results are
on its GitHub Release, under Assets.

## Adding or changing a benchmark

A benchmark is a function in `benchmarks/workloads.py`, decorated with
`@benchmark(group, description)`: it builds its inputs and returns the
function that is timed, which asserts its result. Seed `random` and
`np.random` before building anything random.

A benchmark's name is what a comparison matches. If you change what a
benchmark does, rename it, so that a comparison never sets two different
workloads side by side; the report lists the old name as only in the baseline
and the new one as new.
