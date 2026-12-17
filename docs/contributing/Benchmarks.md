# Benchmarks

The benchmarks time the library's main workloads, so that one release's speed
can be compared with another's, and a candidate's with the release before it
while there is still time to act on it. They live in `benchmarks/` at the
repository root, outside the package, and run for every release and every
candidate of one.

## What is measured

The aim is coverage: to see how a change affects every part of the library,
on examples that differ in kind, not only in size. There are about 270
benchmarks, counting each case, in nine suites, one file each in `benchmarks/suites/`. Most
functions are measured on several targets, each a case of one benchmark:

- **Registers of every kind**: Fibonacci and Galois LFSRs, MPRs, chained
  CMPRs of two to four blocks (8 to 61 bits), a T-function (a binary
  counter, whose bits depend triangularly on the bits below), a CrossJoin
  (an LFSR with nonlinear terms joined in), and an FCSR (carries instead of
  XORs).
- **Boolean functions of different shapes**: random circuits that share
  nodes, a deep chain, a wide sum of products, the majority function, and
  random ANFs.

| Suite | Workloads |
|---|---|
| `registers` | periods, compiled (with and without Brent's cycle check) and uncompiled, of every kind of register; a cycle structure; clocking from Python loops, by single calls and uncompiled; stepping backwards; registers and batch registers clocked, run and summed over in a user's `numba.njit` and `FRLab.njit` functions, against the same loops in Python; cube sums and keystreams over batches of states |
| `compilation` | building each kind of register and compiling its update, with and without logic optimization; an unrolled update |
| `boolean` | Python code generation, plain and optimized; logic optimization; LaTeX, VHDL and C output; ANF translation of each shape of circuit; equations by composition and ANF; ANF arithmetic, on `BooleanANF` and `GradedANF`, and a product on one and on four threads; evaluation; SAT (satisfying, counting models, equivalence); Tseytin encoding; annihilators by both algorithms; DAG operations; chaining generation |
| `synthesis` | Berlekamp–Massey on linear, chained, counter and random sequences, restricted to bijective registers, and streaming; the joint relation of 512 sequences fitted together, against fitting them one at a time; nonlinear and 2-adic synthesis; `from_seq` for Fibonacci, Galois and FCSR registers; inverting a nonlinear register |
| `root_counting` | monomial profiles, root expressions and linear-complexity bounds of every kind of register that has them; root expressions of output functions; arithmetic on monomial profiles, from Python and inside `numba.njit`; Jordan partitions; attack-cost estimates |
| `algebra` | decimating primitive polynomials; multiplicative orders and totients; discrete logarithms, by brute force and by `discrete_logarithm`; rational functions over GF(2) and the inverse of a matrix of them; Mersenne-period combinatorics |
| `serialization` | JSON round trips of each kind of register, a large circuit, a large ANF and a register's state; shared structure across several objects; files |
| `equations` | the symbolic, substitution and cube equation generators; inserting into each kind of equation store; solving a linear system with each solver, and reducing a nonlinear one |
| `attacks` | NAA, RAA and FAA with every documented store and solver, on both offline paths, on 8- and 10-bit targets; FAA with a true annihilator; cube attacks with each solver, with linear and nonlinear superpolys |

`python -m benchmarks list` prints each one's name and what it does. Each
benchmark checks its own result, so a change cannot make one faster by making
it wrong. Where the answer is known, it is checked: a recovered secret state,
a period known in closed form, the linear complexity of an m-sequence, a
regenerated sequence, a circuit's value on sample states, an equivalence
proved by SAT. Where it is not, every repetition must give the answer the
first call gave.

CI does not run the benchmarks. Each is built from the library's own
operations, which the test suite already covers, so a change that breaks a
benchmark should break a test first. If one breaks anyway, the Benchmark run
for the next candidate or release fails, flags the benchmark by name on the
run's page, and reports what it raised; the fix goes out in a hotfix.
`test/spec_tests/test_benchmarks.py` tests the harness that runs them.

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
the fourth part above, and only that part. It is 20 s in the Benchmark
workflow, and `--budget` sets it for a local run. It is the same for every
benchmark, however long one repetition of it takes, so it sets how many
repetitions each gets:

| One repetition | Repetitions in 20 s | in 5 s |
|---|---:|---:|
| 19 ms (a JSON round trip of a 28-bit CMPR, 100 times) | about 600 | about 150 |
| 307 ms (the period of a 23-bit LFSR, compiled) | about 60 | about 15 |
| 5.7 s (the cube attack with nonlinear superpolys) | 5 | 5 |

These follow from a run with a 45 s budget, which gave 1,339, 137 and 8
repetitions.

The rules, exactly:

- The budget's clock starts after the first call. Everything after that
  counts against it: the repetitions, and the garbage collection run between
  them (untimed in the results, so that one repetition's garbage is not
  charged to the next). That is why a 19 ms benchmark got 1,339 repetitions
  in 45 s rather than about 2,400.
- A benchmark starts another repetition as long as the budget has not run
  out, so its last repetition can end up to one repetition past it.
- It always runs at least 5 repetitions, even past the budget, so that its
  median and spread mean something; that is why the slowest benchmark above
  gets 5 whatever the budget.
- That minimum gives way to a ceiling of twice the budget, or one minute if
  that is more: a benchmark stops after the repetition that crosses it.
- A benchmark may also set a **limit** on each call, for workloads whose time
  varies by orders of magnitude from one call to the next. The SAT
  benchmarks do, at 10 s: one equivalence check took 3 s once and 48 minutes
  the next time. A call that reaches the limit is stopped and counted at the
  limit, so the median stays meaningful unless half the calls reach it. Its
  calls run in a child process, since a call into the SAT solver cannot be
  interrupted from the same process. The report marks such a median with †
  and says how many calls were stopped, and the run's page shows a warning.
- A benchmark's whole process, import and setup and first call included, is
  stopped after max(3 × budget, budget + 180 s), 200 s at the default. It is
  reported as an error, saying it hung or has grown far slower, and the run
  goes on to the next. Without this, a setup or first call that hung would
  spend the rest of the run.

The budget is not a limit on one repetition, nor on the whole run. A larger
budget buys more repetitions, which steadies the median; it does not change
what one repetition measures, so results with different budgets can still be
compared. The budget is kept short on purpose: the run's time goes on
covering more of the library, not on longer runs of the same benchmarks.

Each benchmark's time is its budget plus about 5 s for its process start, the
import, the setup and the first call, so a run takes about
(number of benchmarks) × (budget + 5 s): for about 270 benchmarks, about
110 minutes at 20 s, which is the deadline below, and about 45 minutes at 5 s.

What limits the whole run is the **deadline**, 110 minutes (`--deadline`). A
benchmark not started by then is reported as skipped, one still running is
stopped and reported as an error, and the results measured so far are still
written. The workflow's own limit is 120 minutes. GitHub's runners cost
nothing for a public repository, and allow a job six hours.

## Where they run

The workflow **Benchmark** (`benchmark.yml`) runs them for every release tag,
`vM.m.p`, and every candidate tag, `vM.m.p-rcN`: one run per tag, named
**Benchmark: <tag>** in the Actions tab. It builds a wheel from the tagged
commit, installs it, and runs the tagged commit's benchmarks against it.

CD pushes those tags: a candidate each time a PR merges into the test branch,
and the release when it reaches `main` (see
[CD and publishing](CD%20and%20Publishing.md)). The benchmark run starts from
the tag, after CD's run has finished, and beside Publish's for a release, so
nothing waits for it: a slow, failed or stuck benchmark holds up no tag, PR or
release, and leaves only its own tag without results. Each tag gets a run of
its own, so none waits for or cancels another.

A hotfix's candidates, which an admin tags by hand, are benchmarked too, so
tagging one is how to benchmark a hotfix before it ships (see
[Ship a hotfix](Hotfixes.md)). Without a candidate, the hotfix is benchmarked
once it is released.

## Where the results go

Every run compares its results with the **release before**: the highest
`vM.m.p` tag below the version of the tag on the benchmarked commit, so both
`v0.4.1-rc2` and `v0.4.1` are compared with `v0.4.0`. Each candidate of a
release is therefore compared with the same baseline, the release its users
have now.

The results are in two places on the run's page in the Actions tab:

- the **summary**, under **Benchmark**: the report, as a table, with the
  comparison;
- the **artifact** `benchmarks`: `benchmarks.json`, the data, and
  `benchmarks.md`, the report.

GitHub keeps an artifact for 90 days, its maximum, so results are not kept
for good. The release before's results are its own Benchmark run's artifact, so
a run more than 90 days after that release is compared with nothing, and its
report says so; so is one whose release before predates the benchmarks, or
whose benchmarks failed. To keep a release's results longer, download its
artifact.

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
python -m benchmarks run --budget 5                  # a quick pass, about 45 minutes
python -m benchmarks run 'attacks.*' --budget 20      # one group
python -m benchmarks run --out new.json --markdown new.md --baseline old.json
python -m benchmarks compare old.json new.json        # Markdown, to stdout
```

To compare two versions on your own machine, run the benchmarks with each
version installed, then `compare` the two files. A release's or candidate's
own results are its Benchmark run's `benchmarks` artifact, for 90 days.

## Adding or changing a benchmark

The benchmarks are grouped into suites, one file each in `benchmarks/suites/`:
`registers.py`, `compilation.py`, `boolean.py`, `synthesis.py`,
`root_counting.py`, `algebra.py`, `serialization.py`, `equations.py` and
`attacks.py`. The file's name is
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
