# Theory Prerequisites Map

Maps each source module to the docs an agent should read before editing.
Skills like `/theory-context` parse this file. Agents can also consult it directly.

Paths are relative to `docs/`.

## Documentation Categories

- **`theory/`** — Pure mathematical foundations, in six groups read in this order: `boolean-functions/` (ANF, Möbius inversion, division property, cryptographic properties), `foundations/` (roots and the algebraic closure, polynomial types), `sequence-operations/` (decimation and expansion, interleaving), `linear-complexity/` (registers as linear systems, root expressions, root multiplicities and Jordan decomposition, monomial profiles, resolvents), `2-adic-sequences/` (2-adic integers, rational sequences, FCSRs and algebraic feedback shift registers) and `attacks/` (algebraic attacks, cube equation generation). After them come `theory/conventions/` and the bibliography.
- **`theory/conventions/`** — The appendix of conventions the other pages rely on: notation, matrix indexing, bit ordering, coefficient representation, vocabulary, polynomial conventions, coset region diagrams.
- **`theory/Bibliography.md`** — Every paper and book the docs and code cite, written by `theory/make_bibliography.py` from `theory/bibliography.bib`.
- **`architecture/`** — Library structure and implementation details, in five groups: `registers/` (compiled evaluation, FCSR implementation, T-functions, bijective register synthesis), `root-counting/` (mesh optimization, weight tables), `boolean-logic/` (traversal and code generation, logic optimization, SAT encoding, graded ANFs), `compilation/` (the design of the compiler in `src/FRLab/Compilation/`, which `FeedbackFunction.compile` and `BooleanFunction.compile` use, and the work still to come) and `cryptanalysis/` (component interactions, store/solver/generator compatibility)
- **`getting-started/`** — The tutorial series: `basics/` rebuilds the library's core by hand, one level of abstraction at a time, each version built from the pieces earlier pages introduced, and `cryptanalysis/` builds on it. Every code block is run in order by the series' test, so rerun it when the API the pages use changes.
- **`contributing/`** — The branch and release policy, one page per task, the writing standards, and this map.

A doc that is too long for one page is an overview followed by a list of its parts, and the parts are pages in a folder beside it named after it (`Mesh Optimization.md` and `mesh-optimization/`). Where this map lists such a doc, the required reading is the overview **and every part**.

## Writing Documentation

```text
Any theory/ or architecture/ doc     → contributing/Writing Standards.md
Docstring theory paragraphs          → contributing/Writing Standards.md
```

Required reading before writing or substantially revising mathematical prose. Written to by the `technical-writer` agent; enforced by `docs-theory-guard`.

## Cryptanalysis

```text
Cryptanalysis/Attacks/*                → theory/attacks/Algebraic Attacks.md, architecture/cryptanalysis/Attack_Compatibilities.md
Cryptanalysis/Components/*             → architecture/cryptanalysis/Components_Architecture.md
Cryptanalysis/Components/Annihilators/*        → architecture/cryptanalysis/Components_Architecture.md §3
Cryptanalysis/Components/Adapters/*            → architecture/cryptanalysis/Components_Architecture.md §2
Cryptanalysis/Components/EquationGenerators/*  → architecture/cryptanalysis/Components_Architecture.md §4, theory/attacks/Cube Equation Generation.md
Cryptanalysis/Components/EquationSolving/*     → architecture/cryptanalysis/Components_Architecture.md §5
Cryptanalysis/Components/EquationStores/*      → architecture/cryptanalysis/Components_Architecture.md §1
Cryptanalysis/Components/EquationStores/GrobnerEqStore.py → architecture/boolean-logic/Graded ANF.md §4 (the basis order it must keep, the mirror, unit propagation)
```

## Tools

```text
Tools/RootCounting/*            → theory/foundations/Roots and the Algebraic Closure.md, theory/linear-complexity/Root Expressions and LC Estimation.md, theory/linear-complexity/Root Multiplicities and Jordan Decomposition.md, theory/linear-complexity/Monomial Profile Theory.md
Tools/RootCounting/MeshOptimization.py → architecture/root-counting/Mesh Optimization.md
Tools/RootCounting/WeightTables.py → architecture/root-counting/Weight Tables.md
Tools/RootCounting/NumbaProfiles.py → architecture/root-counting/Weight Tables.md
Tools/RootCounting/RootExpression.py → architecture/root-counting/Weight Tables.md
Tools/RootCounting/MonomialProfile.py → theory/linear-complexity/Monomial Profile Theory.md, theory/attacks/Algebraic Attacks.md (Cube Attack section, for get_cube_candidates), architecture/root-counting/Weight Tables.md
Tools/ResolventSolving.py       → theory/linear-complexity/Resolvent Analysis.md
Tools/RegisterSynthesis/*       → theory/conventions/Polynomial Conventions.md (Berlekamp-Massey section)
Tools/RegisterSynthesis/lfsrSynthesis.py  → architecture/registers/Bijective Register Synthesis.md (and its "Several sequences at once": the bit-sliced fit and the joint relation)
Tools/RegisterSynthesis/nlfsrSynthesis.py → architecture/registers/Bijective Register Synthesis.md
Tools/RegisterSynthesis/fcsrSynthesis.py  → theory/2-adic-sequences/, architecture/registers/FCSR Implementation.md
Tools/AlgClosure/*              → theory/foundations/Roots and the Algebraic Closure.md, theory/2-adic-sequences/, theory/sequence-operations/Decimation Expansion and Linear Complexity.md
Tools/AlgClosure/NumberTheory.py, DLP.py → theory/foundations/roots-and-the-algebraic-closure/Orders and Discrete Logarithms.md (for order, get_field, carmichael_lambda and discrete_logarithm)
Tools/CostEstimation.py         → theory/attacks/Cube Equation Generation.md
Tools/MersenneTools.py          → (no theory doc yet — the CMPR period formulas are stated and argued in the docstrings of max_period and expected_period here and of CMPR.expected_period)
```

## FeedbackFunctions

```text
FeedbackFunctions/Fibonacci.py  → theory/conventions/Polynomial Conventions.md, architecture/registers/Bijective Register Synthesis.md (for from_seq / invert / _inverse_feedback)
FeedbackFunctions/Galois.py     → theory/conventions/Polynomial Conventions.md, architecture/registers/Bijective Register Synthesis.md (for from_seq / invert)
FeedbackFunctions/FCSR.py       → architecture/registers/FCSR Implementation.md, theory/2-adic-sequences/
FeedbackFunctions/MPR.py        → theory/conventions/Polynomial Conventions.md (MPR section)
FeedbackFunctions/CMPR.py       → theory/conventions/Notation and Terminology.md, theory/linear-complexity/Root Expressions and LC Estimation.md, theory/linear-complexity/Root Multiplicities and Jordan Decomposition.md, architecture/root-counting/Mesh Optimization.md
FeedbackFunctions/TFunction.py  → architecture/registers/TFunctions.md, theory/conventions/Notation and Terminology.md (CMPR Block Ordering and T-Functions section), theory/linear-complexity/Root Multiplicities and Jordan Decomposition.md
FeedbackFunctions/CrossJoin.py  → theory/conventions/Notation and Terminology.md, theory/linear-complexity/Root Multiplicities and Jordan Decomposition.md
FeedbackFunctions/FeedbackFunction.py (generate_python, compile) → architecture/registers/Compiled Evaluation.md, architecture/boolean-logic/Logic Optimization.md §6, architecture/compilation/Compilation Design.md (what compile builds, and the work still to come)
```

## Compilation

```text
Compilation/*                   → architecture/compilation/Compilation Design.md and its parts (layouts, the observation rule, handles and their calls by array shape), architecture/registers/Compiled Evaluation.md
Compilation/Lowering.py         → architecture/boolean-logic/Logic Optimization.md §1 and §6 (which node classes have a known meaning on bits; when the optimized form is used)
Compilation/Backends/LLVM.py    → architecture/compilation/compilation-design/Layouts and Observation.md (byte and bit-sliced layouts; NOT as XOR with all ones)
Compilation/Drivers.py          → architecture/registers/Compiled Evaluation.md §2–3 (the length checks before a kernel runs, the compiled loops and why the update is not inlined into them); architecture/compilation/compilation-design/Layouts and Observation.md "A run-into-buffer driver" (`run_into`)
Compilation/NumbaTypes.py       → architecture/compilation/compilation-design/User Code in Numba.md (the handles inside numba, what a call costs, and why the call on one state is emitted into the caller)
Compilation/NumbaRegister.py    → architecture/compilation/compilation-design/User Code in Numba.md "Registers inside numba" (the flag, the swap on return, why run yields a view, why a bit is an int64)
Compilation/NumbaComprehensions.py → architecture/compilation/compilation-design/User Code in Numba.md "Comprehensions and generator expressions" (FRLab.njit and NumbaPipeline, the fusion, and what compiles under numba.njit without them)
Compilation/Facts.py            → architecture/compilation/compilation-design/Strategies for Linear Registers.md (each fact's identity, bit order and ANF; "Facts, and the residue"), Strategies for Arithmetic Registers.md "TFunction" (the counter by its highest zero)
Compilation/Packed.py           → architecture/compilation/compilation-design/Strategies for Linear Registers.md "Facts, and the residue" (why fact plus residue is exact whatever the fact claims), Layouts and Observation.md (the packed layout is cell-exact)
Compilation/Sliced.py           → architecture/compilation/compilation-design/Layouts and Observation.md "Conversions" (the bit-sliced layout's groups and padding, what conversion costs); Interface Changes.md "A register holding a batch" (what SlicedStates reads as)
```

## BooleanLogic

```text
BooleanLogic/*                  → (no required theory docs — self-contained)
BooleanLogic/SAT.py             → architecture/boolean-logic/SAT Encoding.md (per-node encoding invariant, threading, fusion nodes)
BooleanLogic/BooleanFunction.py → architecture/boolean-logic/BooleanFunction Traversal and Code Generation.md (postorder contract, per-node hooks, code generation driver, copying)
BooleanLogic/Latex.py           → architecture/boolean-logic/BooleanFunction Traversal and Code Generation.md §4
BooleanLogic/Dependents.py      → architecture/registers/Compiled Evaluation.md §1 "Changing a compiled update discards it" (what is recorded, which changes are seen)
BooleanLogic/Optimization.py    → architecture/boolean-logic/Logic Optimization.md (network, passes and their sources, guarantees)
BooleanLogic/GradedANF.py       → architecture/boolean-logic/Graded ANF.md (layout, order and invariants every kernel relies on, top reduction, how products are chosen, how a product is cut into sub-products for threads); theory/boolean-functions/Algebraic Normal Form.md (the Möbius transform between coefficients and truth table, behind the dense product)
BooleanLogic/BooleanANF.py      → architecture/boolean-logic/Graded ANF.md §3 (the two tiers, the two forms of variable, why each polynomial has one form)
BooleanLogic/NumbaANF.py        → architecture/boolean-logic/Graded ANF.md §3 "Inside numba.njit" (what crosses the boundary, reference ownership)
BooleanLogic/Gates.py, BooleanLogic/FunctionInputs.py → architecture/boolean-logic/BooleanFunction Traversal and Code Generation.md §2 (hooks a node class provides)
BooleanLogic/Properties.py      → theory/boolean-functions/Cryptographic Properties.md (the Walsh transform; balance, nonlinearity, correlation immunity, resiliency and algebraic immunity, and how each is computed)
```

## Division Property

```text
Division-property analysis       → theory/boolean-functions/Division Property.md, theory/boolean-functions/Algebraic Normal Form.md, theory/boolean-functions/Moebius Inversion on the Bit-Subset Lattice.md
```

## Other

```text
Interleaved and clock-controlled constructions → theory/sequence-operations/Interleaving and Clock-Controlled Registers.md, theory/sequence-operations/Decimation Expansion and Linear Complexity.md, theory/linear-complexity/Root Multiplicities and Jordan Decomposition.md
```

```text
FeedbackRegister.py             → architecture/registers/Compiled Evaluation.md (the compiled loops, what each path costs, and why the update is not inlined into them); architecture/compilation/compilation-design/Interface Changes.md "A register holding a batch" (why a batch stays sliced between clocks, what each method and period() mean for a batch) and "Buffered `run()`" (what a buffered run changes about `_state`, and why every method that writes the state leaves the buffer first)
JSON_Serialization.py           → (no required theory docs — mechanical serialization code)
Threads.py                      → architecture/boolean-logic/Graded ANF.md §2 "Products on threads" (what runs on the pool, and what the kernels must not share for it to be safe)
```
