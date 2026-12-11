# Benchmarks

The benchmarks time the library's main workloads, so that one release's speed
can be compared with another's, and a candidate's with the release before it
while there is still time to act on it. They live in `benchmarks/` at the
repository root, outside the package, and run for every release and every
candidate.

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
4. the **repetitions** after it, for as long as the budget allows (below).

The headline number is the **median** of the repetitions, so start-up costs do
not dominate it. They are still reported, because a user pays them too.

### The budget

The **budget** is how many seconds each benchmark spends on its repetitions:
the fourth part above, and only that part. It is 45 s in Publish, and
`--budget` sets it for a local run. It is the same for every benchmark,
however long one repetition of it takes, so it sets how many repetitions each
gets:

| Benchmark | One repetition | Repetitions in 45 s | in 5 s |
|---|---:|---:|---:|
| `serialization.json_round_trip` | 19 ms | 1,339 | about 150 |
| `registers.lfsr_period_compiled` | 307 ms | 137 | about 15 |
| `attacks.cube_nonlinear` | 5.73 s | 8 | 5 |

The 45 s column is from a full run on a desktop; the 5 s column is what the
same rules give.

The rules, exactly:

- The budget's clock starts after the first call. Everything after that
  counts against it: the repetitions, and the garbage collection run between
  them (untimed in the results, so that one repetition's garbage is not
  charged to the next). That is why a 19 ms benchmark gets 1,339 repetitions
  in 45 s rather than about 2,400.
- A benchmark starts another repetition as long as the budget has not run
  out, so its last repetition can end up to one repetition past it.
- It always runs at least 5 repetitions, even past the budget, so that its
  median and spread mean something; that is why the slowest benchmark above
  gets 5 in a 5 s budget.
- That minimum gives way to a ceiling of twice the budget, or one minute if
  that is more: a benchmark stops after the repetition that crosses it, so a
  regression that makes one benchmark very slow cannot take the time of the
  benchmarks after it.

The budget is not a limit on one repetition, nor on the whole run. A larger
budget buys more repetitions, which steadies the median; it does not change
what one repetition measures, so results with different budgets can still be
compared.

Each benchmark's time is its budget plus about 5 s for its process start, the
import, the setup and the first call. The 17 benchmarks therefore take about
17 × (budget + 5 s): about 16 minutes at 45 s, and about 3 minutes at 5 s.

What limits the whole run is the **deadline**, 24 minutes (`--deadline`). A
benchmark not started by then is reported as skipped, one still running is
stopped and reported as an error, and the results measured so far are still
written. The Publish job's own limit is 30 minutes.

## Where the results go

Every candidate tag, `vM.m.p-rcN`, and every release tag, `vM.m.p`, starts the
workflow Publish. CD pushes those tags: a candidate each time a PR merges into
the test branch, and the release when it reaches `main` (see
[CD and publishing](CD%20and%20Publishing.md)). For a candidate the run is
named **Benchmark: vM.m.p-rcN**, and only builds and benchmarks; nothing is
published.

The run's **benchmark** job installs the wheel that the run's build job made,
which for a release is the file it ships, and runs the benchmarks of the
tagged commit against it. It compares the results with the **release before**:
the highest `vM.m.p` tag below the tag's version, so both `v0.4.1-rc2` and
`v0.4.1` are compared with `v0.4.0`. Each candidate of a release is therefore
compared with the same baseline, the release its users have now.

The results are in two places on the run's page in the Actions tab:

- the **summary**, under **Benchmark**: the report, as a table, with the
  comparison;
- the **artifact** `benchmarks`: `benchmarks.json`, the data, and
  `benchmarks.md`, the report.

GitHub keeps an artifact for 90 days, its maximum, so results are not kept
for good. The release before's results are its own Publish run's artifact, so
a release more than 90 days after the one before it is compared with nothing,
and its report says so; so is one whose release before predates the
benchmarks, or whose benchmarks failed. To keep a release's results longer,
download its artifact.

Nothing waits for the benchmarks: the release and the PyPI upload finish
first, and a failed benchmark fails only its own job.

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
version installed, then `compare` the two files. A release's or candidate's
own results are its Publish run's `benchmarks` artifact, for 90 days.

## Adding or changing a benchmark

The benchmarks are grouped into suites, one file each in `benchmarks/suites/`:
`registers.py`, `compilation.py`, `boolean.py`, `synthesis.py`,
`root_counting.py`, `serialization.py` and `attacks.py`. The file's name is
the group, and the first part of each benchmark's name, so
`registers.lfsr_period_compiled` is the function `lfsr_period_compiled` in
`registers.py`. The registers that several suites use, such as the 23-bit
CMPR, are built in `benchmarks/targets.py`.

A benchmark is a function in a suite, decorated with
`@benchmark(description)`: it builds its inputs and returns the function that
is timed, which asserts its result. Seed `random` and `np.random` before
building anything random (the builders in `targets.py` do). Pass
`slow=True` if one repetition takes several seconds, so the test that runs
every benchmark once marks it slow. A new suite is a new file, imported in
`benchmarks/suites/__init__.py`, whose import order is the order a run
measures them in.

A benchmark's name is what a comparison matches. If you change what a
benchmark does, rename it, so that a comparison never sets two different
workloads side by side; the report lists the old name as only in the baseline
and the new one as new. Moving a benchmark to another suite renames it too.
