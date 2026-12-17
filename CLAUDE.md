# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Important: Approach to Editing This Codebase

Much of this code is highly theoretical and implements non-trivial mathematics from academic papers — finite field arithmetic, sequence theory, Boolean function algebra, annihilator theory, resolvent polynomials, root counting via Jordan partitions, etc. The correctness of many algorithms depends on subtle invariants that are not obvious from reading the code alone.

**Before editing a file, consult `docs/contributing/Theory_Map.md` for required reading.** Load and read those theory docs before making changes. Use the `/theory-context` skill to automate this lookup.

### Safe Edits (no domain expertise required)

These changes are mechanical and can be made confidently:
- Docstring formatting (converting to split Sphinx style)
- Import reordering and cleanup
- Type annotations on function signatures
- Renaming local variables for clarity
- `__init__.py` re-exports
- Serialization boilerplate (`to_JSON` / `from_JSON` / `generate_ids`)
- Test infrastructure (fixtures, parametrization, file I/O scaffolding)
- Adding progress reporting (`log.stage` / `log.step` / `log.progress` / log lines from `FRLab.Reporting`) to existing code

### Domain-Sensitive Edits (ask first or use the code-theory-guard)

These changes require understanding the underlying mathematics. If uncertain, spawn the `code-theory-guard` agent for an independent assessment, or ask the user:
- Algorithm logic in any module under `Cryptanalysis/`, `Tools/`, or `FeedbackFunctions/`
- Equation generation strategy or monomial indexing
- Polynomial arithmetic (GF(2) operations, coefficient ordering, primal/dual conventions)
- Annihilator computation or low-degree pair selection
- Period calculation or root-counting logic
- Store/solver compatibility wiring (see `docs/architecture/cryptanalysis/Components_Architecture.md`)
- Any change that alters what a function computes, not just how it's structured

The user is the domain expert — lean on them for mathematical questions.

## Overview

FRLab is a Python research library for simulating and analyzing feedback registers (LFSRs, NFSRs, CMPRs, FCSRs, MPRs) and the sequences they generate. It provides register simulation, boolean function algebra, period and linear-complexity analysis, register synthesis, and solvers for the algebraic equation systems a register's output defines, with compiled (numba/LLVM) fast paths throughout.

## Setup & Development

```bash
pip install -e .          # editable install from project root
```

Requires Python 3.12+; CI tests 3.12 through 3.15, and 3.15 is the default (the version every non-matrix job runs). Key dependencies: `numba` (JIT), `llvmlite` (the compiler of register updates), `numpy`, `galois` (finite fields), `python-sat` (SAT solving), `sympy` (symbolic arithmetic helpers).

## Branches and Releases

The mainlines are `dev`, the staged release `test/M.m.0`, and `main`. **Squash into a mainline; merge commit between mainlines.** Either way the commit is only the PR's title and number, `Title (#N)`: PR titles are imperative, say what changes for a user (`feature/`, `bugfix/`, `testfix/`) or a contributor (`chore/`), and become the history; descriptions start from the templates in `.github/` and never reach git. A test branch is created at `dev`'s tip; later `dev` work joins it by a `Bring <what> into M.m.0` PR. Side branches start from the mainline they merge into and are squashed back: `feature/`, `bugfix/`, `chore/` into `dev`; `testfix/`, `chore/` into the staged test branch; `hotfix/M.m.p` into `main`. A PR from one mainline into another (`dev` into a test branch, a test branch into `main`, `main` back into `dev` or a test branch), and every `sync/` and `repair/` branch, takes a merge commit; the `merge-policy` check names the button. Never commit to a mainline directly. A conflict between mainlines is resolved on `sync/<source>-to-<destination>` (such as `sync/main-to-dev` or `sync/dev-to-0.4.0`), made from the destination with the source merged in. The only workflows are CI (`branch-policy` judges every PR), CD (reacts to pushes to the mainlines, never hotfix branches or deleted branches; on the push that creates a test branch it only brings in, by a PR from `main`, a release `dev` lacked; otherwise a `prepare` job works out which of its jobs the push needs and the rest show as skipped; it repairs a mistaken squash, tags test-branch candidates and releases, opens the PR from `main` (`Sync release M.m.p -> <branch>`) after a release or hotfix, deletes merged side branches) and Publish (`publish.yml`, on a release tag only: builds it, publishes the GitHub Release and uploads to PyPI, and benchmarks the built wheel; candidates are never published) and Benchmark (`benchmark.yml`, on every release and candidate tag: benchmarks the tagged commit against the release before, after CD's run and beside Publish's, so nothing waits for it; it holds no secret, only reads, and publishes nothing). CD never pushes to, creates or deletes a mainline, and test branches are created and deleted by people; abandoning a release is only deleting its test branch. **The version comes from the git tags** (setuptools-scm): no file holds it, the branch name (`test/M.m.0`, `hotfix/M.m.p`) chooses it, and only CD makes `v*` tags. Release notes live in `docs/changelog/M.m.p.md`, one file per version, written on the test or hotfix branch, never on `dev`. **Before committing on a side branch or opening a PR, run the `change-notes` skill**: it writes the change's notes where the policy puts them (notes are batched: they are written only on a test or hotfix branch, and work bound for `dev` gets none, only a PR title, label and `Fixes #N` for the notes to be written from later) and ends your message with a **Change notes** line telling the user what was written. Full rules, rationale, and edge cases: `docs/contributing/`, one page per task, starting from `index.md`.

## Running Tests

The suite is **pytest**-based — about 1,500 tests in `test/`, plus the release tooling's tests in `.github/scripts/tests/` (they build throwaway git repositories, and play the policy end to end against a mock of GitHub, `github_mock.py`; see `docs/contributing/`). Each tree is split into `spec_tests/` and `delta_tests/` (see below); `test/spec_tests/` mirrors the `src/` structure. Plain `pytest` runs everything.

```bash
pip install -e ".[dev]"                   # installs pytest and pytest-xdist
pytest -n auto                            # whole suite, in parallel (as CI runs it)
pytest                                    # whole suite, serially (~3 min on Linux, longer on Windows)
pytest test/spec_tests/Cryptanalysis      # one subtree
pytest -k monomial_profile                # by name
pytest -m "not slow"                      # skip tests marked @pytest.mark.slow
pytest test/delta_tests .github/scripts/tests/delta_tests   # only the delta tests
```

### Spec tests and delta tests

- **Spec tests** (`test/spec_tests/`, `.github/scripts/tests/spec_tests/`) state what the code is meant to do, for as long as that is the design. Nearly every test is one. A spec test would still be right, and still worth reading, if nobody remembered what the code used to do.
- **Delta tests** (`test/delta_tests/`, `.github/scripts/tests/delta_tests/`) exist only to see one change through: they check that something the change removed or replaced is really gone (a function, command, trigger, attribute, module-level name, file), or that something written before the change still works across it. They say nothing about the design that the spec tests do not. Once the change is on `main`, they have done their job.

**Which to write.** Ask whether the assertion is about the design or about the old code. "NAA rejects `GrobnerSolver`", "a PR into `dev` may not edit an unreleased version's notes", "stores that do not filter have no `num_determined`", and a regression test for a fixed bug all state the design: they are **spec tests, even though they are negative**, and even when a change prompted them. "CD has no `delete` trigger any more" or "the `test-deleted` command is gone" only make sense to someone who knew the old code: those are delta tests. When a change removes or replaces behavior, restate the new design positively in the spec tests (the exact set of triggers, not "no `delete` trigger"), and put each "the old thing is gone" check in `delta_tests/`. Never fold a removal check into a spec test, and never move a spec test to `delta_tests/` to get rid of it.

**Writing one.** One file per change, named for it (`test_<what>_migration.py`, `test_<what>_no_longer_<…>.py`), with a basename unique across its tree (`test/` has no `__init__.py`, so pytest needs unique basenames). Its module docstring starts `Delta:`, says what used to happen and what happens now, names the spec tests that specify the new behavior, and ends `Delete this file once the change is on main.` A fixture only a delta test reads lives beside it, is found relative to `__file__`, and is deleted with it. Keep delta tests narrow and cheap.

**Deleting one.** A delta test may be deleted, with no further review, once the change it guards is on `main`, that is, once it has been released. The commit that added the file is then an ancestor of `main` (commits from `dev` reach `main` through merge commits, so the check holds):

```bash
git fetch origin
git merge-base --is-ancestor "$(git log --diff-filter=A --format=%H -1 -- <file>)" origin/main && echo "on main: delete it"
```

Prune them in a `chore/` PR into `dev`, for example after a release, together with any fixture they alone read. A delta test whose change is not on `main` yet stays.

Both `test_*.py` and `*_test.py` are collected; see `[tool.pytest.ini_options]` in
`pyproject.toml` for the collection rules and the registered markers.

Tests are plain `def test_*()` functions using bare `assert`. They carry no
`__main__` block and are not runnable as standalone scripts — do not add one.
Tests that need randomness seed it explicitly (`random.seed(42)`) inside the test
body, so every test is reproducible on its own. Seed every generator the code
draws from: CMPR chaining templates use both `random` and `np.random`, so a test
that calls `generate_chaining` seeds both (`random.seed(n); np.random.seed(n)`).

Mark anything long-running with `@pytest.mark.slow` so it can be deselected with
`-m "not slow"`. CI runs the full suite; the marker exists to keep local
iteration fast.

CI runs this same suite on every PR, delta tests included: it calls `pytest` with no paths or selection, in parallel (`--numprocesses=auto`), so the `testpaths` in `pyproject.toml` decide what runs. Do not narrow that invocation or exclude a folder; `test_ci_workflow.py` fails if either happens. See `.github/workflows/ci.yml`.

## Benchmarks

`benchmarks/` (repository root, not part of the package) times about 270 workloads across the library, in nine suites: registers, compilation, Boolean functions, synthesis, root counting, algebra, serialization, equation components and equation solving (the `attacks` suite), each on qualitatively different targets (every kind of register; circuits of different shapes). The workflow Benchmark (`benchmark.yml`) runs them for every release and candidate tag (about 110 minutes by the estimate in `docs/contributing/Benchmarks.md`, which is the run's deadline; the job's limit is 120), so tagging a hotfix candidate by hand is how to benchmark a hotfix before it ships. Each run compares with the release before (from that release's own Benchmark run) and keeps `benchmarks.json` and `benchmarks.md` as the run's `benchmarks` artifact, for 90 days. It is a workflow of its own, started by tags, so that nothing waits for it: inside CD, which runs one push per branch at a time, a long job would hold up the next merge's tagging and cleanup, and a third merge would cancel the waiting run. The benchmarks are in `benchmarks/suites/`, one file per group (the file name is the group and the first part of each benchmark's name); shared registers are in `benchmarks/targets.py`. Each benchmark runs in a fresh process, with the import and the first call (numba compilation) reported apart from the median of its repetitions. The *budget* (`--budget`, 20 s in the Benchmark workflow) is the seconds each benchmark spends on repetitions after its first call; it sets how many repetitions each gets, not a limit on one repetition or on the run (that is `--deadline`). A benchmark's whole process is stopped after max(3 × budget, budget + 180 s), so a hang costs one benchmark, not the run. Spend run time on more benchmarks, not a longer budget.

```bash
python -m benchmarks list
python -m benchmarks run 'attacks.*' --budget 5      # one suite, quickly
python -m benchmarks compare old.json new.json
```

Each benchmark asserts its own result. CI does not run them (they are built from operations the test suite covers); a broken one fails the Benchmark run, which flags it by name, and is fixed in a hotfix. `test/spec_tests/test_benchmarks.py` tests the harness. SAT benchmarks stop each call at a 10 s limit and count it there, since SAT times vary wildly between calls. Changing what a benchmark does means renaming it, so a comparison never pairs two different workloads. Details: `docs/contributing/Benchmarks.md`.

## Linting

```bash
pip install -e ".[lint]"       # pinned ruff + pyright
ruff check src test            # the findings
ruff check src test --statistics   # the same thing counted by rule
ruff rule N999                 # what a rule means and why it exists
```

Lint is **advisory** — the `quality` CI job is `continue-on-error` and the
`tests-passed` gate does not depend on it, so a finding can never block a merge.
The count is the signal: it is meant to move only when someone changes the
source, which is why both tools are pinned exactly in the `lint` extra.

Rule selection is ruff's default set for the pinned version. `[tool.ruff.lint]`
in `pyproject.toml` carries only the subtractions, and each one is a decision
with a reason attached rather than a deferral — `N999` because module names are
CapitalCase by design, `SIM401` and `SIM114` because the Code Style section
below already chose explicit control flow over dictionary idioms and merged
branches, `W291`/`W293` in the files whose docstrings and templates hold
whitespace we chose not to change (fixing it changes the strings' values), `F401` in `__init__.py`
because re-exports are the mechanism, `I001` in `__init__.py` because an
`__init__`'s import order is its load order and some of them depend on it,
`S102` in the numba backend because it execs source this library just
emitted. Everything else is a live finding.

Imports are grouped by layer, not lumped together as first-party: standard
library, third-party, then the package root, `BooleanLogic`, `Compilation`,
registers (`FeedbackFunctions`, `FeedbackRegister`), `Tools`, etc. each
group sorted and separated by a blank line. The groups are declared in
`[tool.ruff.lint.isort]`, so `ruff check --select I --fix` produces them; a
new internal subpackage needs a section there or it falls into the catch-all
first-party group at the end.

Before silencing a rule, read `ruff rule <CODE>`. Rules fall into three groups:
ones describing a way code is silently wrong (`B006`, `E722`), ones that are
idiom with no correctness stake, and ones carrying assumptions about a codebase
this is not. Only the third group belongs in the ignore list, and it belongs
there with a comment saying which assumption fails here.

## Architecture

### Core Classes

**`FeedbackRegister`** (`src/FRLab/FeedbackRegister.py`) — the main simulation class. Takes a register width and a `FeedbackFunction`, then provides:
- `.seed(state)` — set initial state
- `.clock()` / `.run(limit)` — advance one or many cycles
- `.period()` — detect period (four variants: compiled/uncompiled × safe/unsafe, using Brent's algorithm)
- `.to_JSON()` / `.from_JSON()` / `.to_file()` / `.from_file()` — serialization

**`FeedbackFunction`** (`src/FRLab/FeedbackFunctions/FeedbackFunction.py`) — abstract base class for state update logic. Concrete types:
- `MPR` / `CMPR` — Mersenne Product Register and Composite variant (GF(2^n) operations)
- `Fibonacci` / `Galois` — LFSR variants
- `FCSR` — Feedback Carry Shift Register
- `CrossJoin` / `TFunction` — custom compositions

All feedback functions hold a `fn_list: list[BooleanFunction]` and support `.compile()` for numba JIT optimization.

**`BooleanFunction`** (`src/FRLab/BooleanLogic/BooleanFunction.py`) — DAG-based boolean function representation. Supports:
- `.eval(state)` — evaluate on a bit-state
- `.translate_ANF()` — convert to Algebraic Normal Form (`BooleanANF`)
- Code generation: C, VHDL, Python, LaTeX
- Composition via gate nodes (`XOR`, `AND`, `OR`, `NOT` in `Gates.py`)
- SAT solving integration (`SAT.py`)

**`BooleanANF`** (`src/FRLab/BooleanLogic/BooleanANF.py`) — a polynomial in ANF over any hashable variables. It reads as `monomials()` (also `terms`, and what a loop over it yields): the monomials as tuples of variables in graded order, decoded at each read, with nothing kept; `frozensets()` gives them as a frozenset of frozensets, and `term in p` searches the bitsets. `materialize()` is the one call that keeps something on a polynomial, and returns nothing: a table of bitsets that makes `in` a hash lookup, or with `"frozensets"` the frozenset of frozensets that `frozensets()` then returns. It holds each monomial as a bitset: up to 32 monomials a frozenset of Python ints (of frozensets, over variables that are not small ints), above that the arrays of a **`GradedANF`** (`GradedANF.py`), numpy arrays sorted by degree and value over the variables that polynomial uses, whose arithmetic runs in numba kernels. A `BooleanANF` passes into a user's `numba.njit` function and computes there (`NumbaANF.py`). The kernels release the GIL, so operations on different polynomials run at once on a caller's threads; one operation uses one thread unless `FRLab.set_num_threads(n)` allows more (`Threads.py`), and then a product of many pairs of monomials is cut by distributivity into sub-products that run on `n` threads. `GroebnerEqStore` holds its basis as `GradedANF`s and reduces against it in one compiled call (`docs/architecture/boolean-logic/Graded ANF.md`).

### Module Map

```
src/FRLab/
├── FeedbackRegister.py          # main simulation class
├── FeedbackFunctions/           # register update logic (MPR, CMPR, FCSR, etc.)
├── BooleanLogic/                # boolean function DAG, ANF (BooleanANF; GradedANF, its bitset form), gates, SAT, properties (Walsh spectrum, nonlinearity, resiliency, algebraic immunity)
│   └── ChainingGeneration/      # chaining templates: the template nodes (TemplateBuilding.py) and the CMPR templates built from them (Templates/)
├── Compilation/                 # updates and Boolean functions to machine code (LLVM; numba as fallback), batch registers (Sliced.py), registers and FRLab.njit inside numba.njit
├── Cryptanalysis/
│   ├── Attacks/                 # state-recovery methods: cube, algebraic (fast/naive/reduced)
│   └── Components/
│       ├── Annihilators/        # annihilator computation
│       ├── EquationGenerators/  # generate boolean equation systems
│       ├── EquationSolving/     # Gauss elimination, LU, Groebner solvers, guess-and-prune
│       └── EquationStores/      # manage equation systems (LU, Symbolic)
├── Tools/
│   ├── MersenneTools.py         # period analysis utilities
│   ├── ResolventSolving.py      # resolvent polynomial computations
│   ├── RegisterSynthesis/       # Berlekamp-Massey, LFSR/NLFSR/FCSR synthesis
│   ├── AlgClosure/              # orders of field elements, for period computation
│   └── RootCounting/            # root expressions and monomial profiles (tables of weights in numba kernels), Jordan partitions
├── JSON_Serialization.py        # custom serialization framework
├── Reporting.py                 # progress reporting (log.stage / log.step / log.progress)
└── Threads.py                   # the threads one operation may use (set_num_threads)
```

Documentation lives in `docs/` at the project root:
- **`docs/theory/`** — mathematical foundations (polynomial duality, root expressions, monomial profiles, algebraic equation systems, etc.), grouped by topic into `boolean-functions/`, `foundations/`, `sequence-operations/`, `linear-complexity/`, `2-adic-sequences/` and `attacks/`, in reading order, followed by `conventions/` (notation, polynomial and matrix conventions; an appendix the other pages link into) and `Bibliography.md`, which `make_bibliography.py` writes from `bibliography.bib`. Cite a paper by linking its heading there.
- **`docs/architecture/`** — implementation details and component interactions, grouped into `registers/`, `root-counting/`, `boolean-logic/`, `compilation/` and `cryptanalysis/`
- **`docs/getting-started/`** — the tutorial series (`basics/`, then `cryptanalysis/`). Each page builds a piece by hand, then shows FRLab's version, and reuses what earlier pages built: a "by hand" version is written with the library pieces the earlier pages introduced, so it is a simplified implementation of the next one. `test/spec_tests/test_getting_started.py` runs every block in order and compares what it prints with the `#` lines under it, so a page that falls behind the API fails the suite.
- **`docs/contributing/`** — the branch and release policy, one page per task, the writing standards, and the Theory Map

See `docs/contributing/Theory_Map.md` for the full index mapping source modules to required reading.

A group folder has an `index.md` that lists its pages. A document too long for one page is an overview followed by a list of its parts, which live in a folder beside it named after it in kebab case (`Mesh Optimization.md` and `mesh-optimization/`); reading such a doc means reading every part. A list that should become the site's navigation follows a line `<!-- toctree -->`, and `conf.py` turns it into a hidden toctree.

`docs/` is also a Sphinx site (`docs/conf.py`, `docs/index.md`): `pip install -e ".[docs]"`, then `sphinx-build -b html docs docs/_build/html`. The Markdown is read as it stands through MyST, and the API reference under `docs/api/` is generated from the docstrings on each build and is not checked in. Keep doc links working on GitHub and in the site: relative paths, and no spaces in image folder names (the site cannot resolve `%20` in an image path). Link to the API from a doc by linking the source file (`../../src/FRLab/FeedbackRegister.py`): on GitHub that opens the source, and the site rewrites it to the module's API page.

Write math so GitHub renders it too: inline math as $`...`$, display math as a fenced block with the language `math`, never `$...$` or `$$...$$`. GitHub applies Markdown inside `$...$` before rendering the math, so a `_` in one formula and a `_` in the next become italics and `\,` or `\{` lose their backslash; `conf.py` converts both forms for the site. Give every fenced code block a language (`python`, `bash`, `text`, `math`, ...): the site highlights an unlabelled block as Python.

### Performance Pattern

Critical paths use numba `@njit`. All feedback functions and register clocking have both compiled and uncompiled modes. Call `.compile()` on a `FeedbackFunction` before creating a `FeedbackRegister` to enable the compiled path. `compile()` (`Compilation/`, built on `compile_update`) lowers the update gate by gate to LLVM IR and compiles it with `llvmlite` for this processor (`backend="llvm"`, the default); `backend="numba"`, or an update holding a node class other than the built-in gates, `VAR` and a 0/1 `CONST`, compiles `generate_python(optimize=...)` with numba instead. With `optimize=True`, the default of `compile()`, the update's logic is optimized first where that saves operations (`docs/architecture/boolean-logic/Logic Optimization.md`). The `optimize` flag of `generate_python` is off by default there; it changes generated code only, never `fn_list`. Changing `fn_list` or one of its nodes through its methods discards the compiled update. `clock()` writes the successor into the register's spare array and swaps the two, so no state is copied there. `run(n, buffer=K)` computes `K` states per call into compiled code and points `_state` at each in turn; everything that writes the state through the register takes it out of the buffer first (`_leave_buffer`), so a new method that writes `_state` must do the same. A `FeedbackRegister` with a compiled update can also be passed into a user's own `numba.njit` function and clocked, run and read there at the cost of a hand-written loop (`Compilation/NumbaRegister.py`). `FRLab.njit` is `numba.njit` with one compiler pass added through numba's `pipeline_class` (`FRLab.NumbaPipeline`, in `Compilation/NumbaComprehensions.py`), which compiles a generator expression as the loop that consumes it (`sum(f.eval(r) for r in reg.run(n))`); it sets no option and returns numba's dispatcher, nothing inside numba is replaced, and examples write it qualified, `@FRLab.njit`. A `FeedbackRegister` seeded with a two-dimensional array, one state per row, holds a batch: its `_state` is a `SlicedStates` (`Compilation/Sliced.py`), read as the matrix but kept bit-sliced between clocks, so clocking many states costs a fraction of a nanosecond each, and `f(reg._state)` evaluates on the blocks. Its `period()` is the batch's: the lcm of the periods, the largest preperiod. A batch passes into a user's `numba.njit` function too, and is clocked there bit-sliced. A family reports facts about its update (`compilation_facts`, built from `Compilation/Facts.py`): a shift, a product modulo a polynomial, a counter. `Compilation/Packed.py` compiles them on the packed layout, one word per state, beside a residue of gates for whatever they leave out, so a fact can cost speed but never correctness; `period()` runs on that form. The compiled loops (`Compilation/Drivers.py`, which `FeedbackRegister.py` calls with the kernel's address) keep their declared numba signatures on purpose: inlining the update by dropping them was measured and rejected (`docs/architecture/registers/Compiled Evaluation.md` §3).

### Serialization Pattern

Custom JSON framework throughout: classes inherit `Serializable` (in `JSON_Serialization.py`) and implement `_generate_JSON_entry()` and `_parse_JSON_entry()`, overriding `generate_ids()` when they refer to other serializable objects. The mixin supplies the top-level API — `to_JSON()` / `from_JSON()`, `to_file()` / `from_file()` — and registers each subclass so `parse_JSON` can find it. `generate_JSON(*objs)` stores several objects in one file with shared structure kept shared; a `generate_ids` must never renumber an object that already has an id.

### EquationSolving Pattern

Solvers in `Cryptanalysis/Components/EquationSolving/` follow a function + thin-wrapper-class convention (module-level `solve()` does the work, a class stores config and forwards to it) so the solving pipelines can swap solvers polymorphically. See the package docstring in `Cryptanalysis/Components/EquationSolving/__init__.py` for the full rationale before adding a new solver.

### Components Architecture (Stores / Adapters / Annihilators / Generators / Solvers)

`Cryptanalysis/Components/` has five subdirectories that interoperate in specific, non-obvious ways — which store types each solver natively accepts vs. only reaches via conversion, what an annihilator is and how it's (manually) wired into RAA/FAA, and the one hard incompatibility (NAA rejects `GrobnerSolver`). See `docs/architecture/cryptanalysis/Components_Architecture.md` before making changes that cross these subdirectories, and `docs/architecture/cryptanalysis/Attack_Compatibilities.md` for the method-by-method (NAA/RAA/FAA) store+solver compatibility reference.

### Writing Style for Mathematical Prose

`docs/contributing/Writing Standards.md` and its three parts in `docs/contributing/writing-standards/` are the specification for theory docs, architecture docs, and the theory paragraphs of docstrings. The governing rule: **every sentence asserting a mathematical relationship incurs a debt**, discharged by stating the relationship precisely enough that the reader could verify or reconstruct it without an outside source.

The test to apply to any framing sentence: *if I deleted this, would the reader lose information, or only lose the impression that something was explained?*

This is not a vocabulary restriction. Words like *natural*, *canonical*, and *analogous* are correct in many places — the requirement is that the construction, correspondence, or map they refer to is written down nearby. Read the standards, all three parts, before writing theory content; the `docs-theory-guard` agent enforces it, and `technical-writer` writes to it.

### Code Style

Prefer explicit control flow over clever dictionary idioms. In particular, do not
use `dict.setdefault` to combine a lookup and an insert — write the membership
test and the assignment separately, so the two things it does are both visible:

```python
if window in table and table[window] != d:
    ...          # the conflict case
table[window] = d
```

### Docstring Style

Sphinx format (per `.vscode/settings.json`, which is local-only and not checked in — the convention below is the authoritative statement of it). Always use the **split style**:

```
:param param_name: description
:type param_name: TypeAnnotation
:return: description
:rtype: TypeAnnotation
:raises ExceptionType: condition
```

NOT the inline style (`:param Type name: description`). Structure: short summary line, blank line, optional theory paragraph(s), blank line, then `:param`/`:type`/`:return`/`:rtype`/`:raises` blocks. Type annotations belong on the function signature itself, not only in the docstring.

Frame docstrings in mathematical/theoretical language — refer to the underlying algebra, finite fields, or register theory rather than describing implementation steps. For `RootExpression` and `MonomialProfile`, lead with the linear-complexity / Binet-analogy framing (what users care about), not the Jordan-block implementation (how it's computed).

### Test Style

No single-use helpers. Inline helper functions rather than extracting them unless they are used in 5+ places. Tests should be readable without scrolling to a helper definition. Code that depends on non-obvious theory (polynomial conventions, field arithmetic, Jordan partitions) must carry inline comments explaining the invariant being tested. This applies to pytest fixtures too: prefer explicit setup in the test body over a `conftest.py` fixture. There is deliberately no `conftest.py` — `pyproject.toml` carries the collection rules and markers, and tests seed their own randomness, so nothing needs to live out of sight of the test that depends on it.

## Agents and Skills

### Scope: CLAUDE.md vs. Agent Files

`CLAUDE.md` holds global workflow patterns, project-wide conventions, and the module map — things every session needs regardless of which agent is running. Agent-specific behavior (writing standards, output formats, what an agent does and doesn't do) belongs in the agent's own file under `.claude/agents/`. If a guideline applies only when a specific agent is active, put it there, not here.

### Custom Agents (`.claude/agents/`)

Two **guards** review and never write. One **writer** writes and never signs off on itself. Two support agents handle structure and experiments.

- **`code-theory-guard`** — Read-only. Validates that a change to mathematical code preserves correctness and stays aligned with the theory docs. Reports SAFE / CONCERN / INCORRECT with the invariant named and the failure case described. Reports code/doc divergence but does not adjudicate it — that goes to `docs-steward`.
- **`docs-theory-guard`** — Read-only. Validates mathematical prose. Flags passages that assert a relationship without establishing it, **adjudicates whether the claim is actually true**, searches for where the missing content already exists, and prescribes the fix. Every flag carries a failure mode, a verdict (TRUE / FALSE / OVERSTATED / UNDETERMINED), a sourcing label (SOURCED / DERIVED / STANDARD / UNSOURCED), and a prescription (EXPAND / WEAKEN / CUT / CORRECT / ASK AUTHOR). Enforces `docs/contributing/Writing Standards.md`. Never rewrites.
- **`technical-writer`** — The only generative agent. Authors theory docs, architecture docs, and docstring theory paragraphs; applies guard reports; and self-reviews its own drafts against the standards before handing them back. Never signs off on its own work — always returns to `docs-theory-guard`.
- **`docs-steward`** — Documentation structure **and drift arbiter**. Links resolve, documented signatures match the code, `contributing/Theory_Map.md` is current, cross-references hold. Tracks coverage and liveness: orphaned docs, uncovered modules, dangling references. When code and docs contradict each other, it detects the contradiction, gathers historical evidence (`git log`/`blame`, tests, commit intent), and dispatches **both guards independently on a neutrally framed question** to determine which side is wrong. Fixes mechanical drift directly. Does **not** judge writing quality or mathematics — including never breaking a tie between the guards.
- **`experimenter`** — Designs and runs probe scripts when a claim needs empirical verification. The guards do not run code; they name this agent instead.

### Recommended Workflow for Domain-Sensitive Changes

1. Use `/theory-context` to load the relevant theory docs before editing.
2. Make the change.
3. If uncertain about correctness, spawn `code-theory-guard` for an independent assessment.
4. If it reports that the code and a theory doc contradict each other, hand that to `docs-steward` to arbitrate — not to `technical-writer` to "fix the doc." Which side is wrong is not yet known.
5. After the change is finalized, spawn `docs-steward` to verify documentation structure stays in sync.

### Recommended Workflow for Syncing Docs to Manual Code Changes

Use the `docs-sync` skill. It is scoped to one diff and treats the user's changes as deliberate, so the code is authoritative *within the diff* and no arbitration is opened for mismatches the diff explains.

The distinction that matters: a sweep turns up three kinds of mismatch, and they get different treatment. Ones **explained by the diff** are ordinary doc updates. Ones **not explained by the diff** are pre-existing drift in code the user did not touch — report or arbitrate, never rewrite silently. Ones **inside the diff that break an invariant documented elsewhere** get surfaced to the user before anything is written, because a deliberate change can have consequences its author did not intend, and the docs are often where those consequences were recorded.

### Recommended Workflow for Writing Documentation

1. Read `docs/contributing/Writing Standards.md` and its three parts in `docs/contributing/writing-standards/`.
2. Spawn `technical-writer` to author or revise the document. It self-reviews before returning.
3. Spawn `docs-theory-guard` to review the result.
4. Loop 2–3 until no HIGH flags remain. The writer applies EXPAND / WEAKEN / CUT / CORRECT itself; only `ASK AUTHOR` flags need you.
5. Answer the open questions. They are marked `**OPEN:**` in the text where they occur, and every one is answered, or its claim cut, before the doc is merged: the published pages carry no open questions, and `test/spec_tests/test_docs.py` checks it.
6. Spawn `docs-steward` to wire the doc into `contributing/Theory_Map.md` and verify links resolve.

### Why the Roles Are Split This Way

Each agent answers exactly one question:

- `docs-steward` — *is this connected and current, and where artifacts disagree, what process settles it?* Mechanical, verifiable.
- `docs-theory-guard` — *is this claim stated precisely enough to be checked, and is it true?*
- `code-theory-guard` — *does this code implement what the theory docs claim?*
- `technical-writer` — *how should this be said?*

**The agent that writes is never the agent that judges.** A single agent doing both will rationalize its own gaps — that is the origin of the failure mode the writing standards exist to prevent. Bundling structure with writing quality had the same effect earlier: the standards got treated as a checklist item rather than the core task.

**Neither guard adjudicates a code/doc contradiction.** Each has a systematic pull toward its own artifact — the code guard toward "the doc is stale," the docs guard toward "the code has a bug" — and neither can see its own bias. `docs-steward` arbitrates precisely *because* it does not reason about the mathematics: it has no position to defend. It dispatches both guards independently, on a question framed neutrally and without showing either the other's answer, then classifies the result as a documentation defect, an implementation bug, a genuine disagreement, or an intent question. It never breaks a tie itself.

**Which side is wrong is often undecidable from the artifacts.** Code and docs can each be internally coherent while describing different intentions. That is an intent question, and it always goes to the user — no agent guesses what was meant.

**No agent may invent mathematics to close a gap.** The guard resolves only by citation or by derivation with every step exhibited; an unexhibited derivation is an assertion, and being the theory agent does not license assertion. The writer composes only from what the guard sourced, and may not fill in an `ASK AUTHOR` because a plausible completion occurred to it. When nothing establishes a claim, the honest output is an open question — and a report weighted toward open questions is a good report if that is the true distribution.

**Agents hand off rather than stretch.** Each agent file names the specialist for work outside its scope, and reports that handoff instead of attempting the work. Agents cannot spawn each other; the main session reads the recommendation and dispatches.

### Skills (`.claude/commands/`)

- **`/frlab-api`** — Comprehensive API reference for all FRLab classes and functions.
- **`/frlab-probe`** — Guide for writing and running quick experiment scripts.
- **`/theory-context`** — Load relevant theory docs before editing a module.
- **`/attack-setup`** — Guided workflow for wiring an equation-solving experiment (generator, store, solver) correctly.
- **`docs-audit`** (`.claude/skills/docs-audit/SKILL.md`) — Scan code, docs, docstrings, tests, and Git history for drift or corrected mathematical assumptions, then synchronize the relevant documentation and pointers.
- **`change-notes`** (`.claude/skills/change-notes/SKILL.md`) — Write a change's release notes at the step of the release cycle where the policy puts them (PR title for `dev`, `docs/changelog/M.m.p.md` on a test or hotfix branch), and report them to the user. Run it before committing on a side branch or opening a PR.

## Knowledge Base

Project knowledge lives in `docs/` — not in memory files. When you discover a convention gotcha, a non-obvious invariant, or a mathematical subtlety while working on this codebase:

1. **Add it to the appropriate doc** in `docs/theory/`, `docs/architecture/`, or `docs/theory/conventions/`.
2. **Add inline cross-links** (wiki-style) to related docs where the new content is referenced.
3. **Update `docs/contributing/Theory_Map.md`** if the new content adds a required-reading entry for a source module.

Do not create memory files. All persistent project knowledge belongs in the versioned docs.

### Documentation Parity and Organization

- Update the appropriate versioned documentation in the same change whenever an experiment, code inspection, test, or review reveals new information. This is especially important for corrections to mathematical assumptions, polynomial conventions, coefficient ordering, shift direction, field representations, recurrence identities, or algorithmic invariants.
- Keep implementation, docstrings, theory docs, architecture docs, examples, and tests in parity. When a public signature, behavior, convention, or invariant changes, inspect and update every affected surface.
- Do not preserve a documented claim after evidence shows it is false or incomplete. Replace it with the verified relationship and record important limitations or counterexamples.
- Keep mathematical foundations in `docs/theory/`, implementation and component relationships in `docs/architecture/`, and terminology or representation conventions in `docs/theory/conventions/`. Split documents when they become catch-alls or mix independent topics; avoid oversized files.
- Keep `docs/contributing/Theory_Map.md` current when source modules gain prerequisites, topics move, or new required-reading documents are added. Add pointers from relevant module and class docstrings to the documents they require.
- Use focused probes or tests to establish mathematical claims, and distinguish verified behavior from intended behavior or untested conjecture.
