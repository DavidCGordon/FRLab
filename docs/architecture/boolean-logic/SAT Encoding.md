# SAT Encoding

`FRLab.BooleanLogic.SAT` turns a `BooleanFunction` DAG into CNF with the Tseytin
transform, and every SAT-based method (`sat`, `enum_models`,
`functionally_equivalent`) goes through that encoding. This document states the
invariant the encoder is built on, derives why it makes the whole CNF correct,
and describes what it allows — fusion nodes in particular.

## The invariant: every node owns its labels and the clauses implementing it

For every node $`N`$ the encoder reaches:

1. **Labels.** `node_labels[N]` is a non-empty list of solver variables, and its
   last entry is $`N`$'s **result wire**. Any earlier entries are $`N`$'s interior;
   their layout is $`N`$'s own business.
2. **Clauses.** $`N`$ contributes exactly the clauses returned by
   `N._tseytin_clauses(label_map)`. They mention only $`N`$'s own labels, the
   result wires of its arguments (`label_map[arg][-1]`), and the constant
   literal $`\pm 1`$.
3. **Correctness, per class.** For every assignment of the arguments' result
   wires, $`N`$'s clauses are satisfiable, and every assignment satisfying them
   puts on $`N`$'s result wire the value `N.eval` gives on those arguments. The
   interior wires are whatever the clauses allow.

The CNF of a function is the union of its nodes' clauses together with the unit
clause $`(1)`$, which fixes variable 1 to true. Nothing else emits clauses.

**Why this makes the whole CNF correct.** Fix an assignment of the input
variables. The walks visit nodes in post-order, so a node is reached only after
its arguments. Suppose every argument's result wire already carries its
subfunction's value in every model. By requirement 3, $`N`$'s clauses can be
satisfied whatever values the arguments' result wires carry, and only with
$`N`$'s result wire carrying $`N`$'s value. Satisfying them cannot disturb what was
established beneath: by requirement 2 the only wires they mention besides the
arguments' result wires are $`N`$'s own, and the own wires of a non-leaf node are
fresh, claimed from the next free wire when the node is labelled (see "The two walks" below), so they are not among any other node's own wires; requirement 2, applied to
the other nodes, then says their clauses do not mention $`N`$'s wires except its
result wire. By induction from the leaves, every
assignment of the inputs extends to a model, and in every model every node's
result wire carries that node's value. `sat` and `enum_models` add the root's
result wire as a unit clause, so their models, restricted to the input
variables, are exactly the assignments on which the function is true. A model
also assigns the interior wires, which are whatever the clauses allow
(requirement 3), so this does not say that models and input assignments
correspond one to one.

### Leaves

- `VAR(i)` is labelled `[variable_labels[i]]`. Every `VAR` node with the same
  index shares that one wire, because they denote the same input. It emits no
  clauses.
- `CONST(1)` is labelled `[1]` and `CONST(0)` `[-1]`: the reserved variable, or
  its negation, which the unit clause $`(1)`$ pins. They emit no clauses.
- New wires start at 2. Wire 0 is never used: 0 ends a clause in DIMACS.

### Gates

The default `_tseytin_labels` claims $`\max(1, k-1)`$ wires for a node with $`k`$
arguments: the intermediates of a chain of two-input gates, the result last.
Each gate's `_tseytin_clauses` relates consecutive links of that chain.
`test/spec_tests/BooleanLogic/test_gate_encodings.py` checks requirement 3 directly for
every gate and arity from 1 to 5: the models of a gate's clauses, and of its
negation's, must be exactly the inputs `eval` accepts and rejects.

## The two walks

Both walks traverse `args` only, in post-order, and call only the two hooks.
Neither knows how any class encodes itself.

- `tseytin_labels` labels a node once all of its arguments are labelled. A node
  already in `node_labels` is skipped along with everything beneath it. This is
  what *threading* rests on: passing a previous `(clauses, node_labels,
  variable_labels)` back into `tseytin` encodes a second circuit on the same
  wires wherever it shares nodes with the first. The next free wire is one past
  the highest label so far, and never below 2.
- `tseytin_clauses` visits each node once and collects its clauses, keeping one
  copy of each clause in the order first emitted. The clauses are collected
  into one list and the repeats removed in a single pass at the end; `tseytin`
  does the same over the previous clauses followed by the new ones. A clause
  repeats inside one node (`AND(x, x)` emits `(x, -out)` once per argument)
  and across threaded calls, which emit a shared node's clauses again.

## Cost, and handing the clauses to a solver

The clauses are Python tuples and the labels a dict keyed by node, so the cost
of the encoding is building those objects: about 2 µs per gate, 0.4 µs per
clause, on a 20,000-gate random circuit (`boolean.tseytin_encoding` in the
benchmarks). A compiled kernel was measured and rejected. Flattening the DAG
into arrays, emitting the literals in `numba` and rebuilding the tuples took
56 ms on that circuit against 46 ms for the walk above; the kernel itself took
2 ms, and the rest went to the two conversions, which a list of tuples as the
result requires.

`sat` and `enum_models` pass the clause list to the pysat solver as it is, and
do not wrap it in a pysat `CNF`. A `CNF` copies the clauses and records its
variables as an interval in `Formula._vpool`, a list pysat keeps for the whole
process and sorts again on every addition. The list shrinks only when a new
interval covers the one before it, so with formulas of varying size it grows
with every `CNF` made, and each solver call costs more than the last
(measured: 288 µs per `functionally_equivalent` call at first, 417 µs after
16,000 calls). `test_sat_calls_leave_nothing_in_pysat_variable_pool` in
`test/spec_tests/BooleanLogic/test_sat.py` checks that the pool is left alone.

On a function of a few gates the solver dominates (measured on one machine:
creating and deleting a `cadical195` instance took about 200 µs, against about
7 µs for the encoding and about 15 µs for a `minisat22` instance). So the solver is a setting of the
process, not an argument of each call, and a call that names none reads it
with `get_sat_solver()`, which returns the first of these that is set:

1. the solver of the innermost enclosing `with FRLab.using_sat_solver(name):`
   block (a `ContextVar`, so it belongs to the thread or task that entered
   the block);
2. the solver given to `FRLab.set_sat_solver(name)`, which holds for the
   process until `set_sat_solver(None)`;
3. the solver the calling part of the library prefers for its own instances
   (`_preferring_sat_solver`, a second `ContextVar`);
4. `DEFAULT_SAT_SOLVER`, `cadical195`, which was chosen by experiment on large
   instances.

`sat` and `enum_models` also take a `solver_name` for one call, which wins
over all four. `functionally_equivalent` takes none: its answer does not
depend on the solver, so the solver is not part of the question it asks.

Level 3 exists for the filters of the chaining templates (`NONCONSTANT`,
`DISTINCT` and `UNIQUE` in `ChainingGeneration/TemplateBuilding.py`), which
compare many functions of a few gates and prefer `minisat22`. A solver the
user chose still decides, because levels 1 and 2 come first. An equivalence
check's answer is the same with every solver, and the filters read only that
answer, so the choice changes no sampled chaining. Measured on one machine:
`CMPR([MPR(7, "65"), MPR(5, "12"), MPR(3, "5")])` chained with 20 seeds each
of `arman_template()`, `old_ANF_template()`, `prob_ANF_template(p=0.5)` and
`three_majority_template(correlation_immunity=0, algebraic_degree=2)` (both
`random` and `numpy.random` seeded) gave the same 80 chainings, compared by
`to_JSON()`, under both solvers, generated in 0.33 s with `minisat22` against
1.44 s with `cadical195`.

## What the invariant allows

- **Reading and constraining any wire.** A node's value in a model is at
  `node_labels[N][-1]`. A caller can add clauses on any node's wires, for
  example to pin a subexpression, and pass the result to a solver directly.
- **Sharing.** A node used in several places, or in several threaded circuits,
  is labelled and encoded once.
- **Local change.** A class can change its encoding without touching any other
  class, and its correctness is checked in isolation.
- **Fusion**, below: a node that encodes a whole subtree its own way.

## Fusion nodes

`TseytinFuse(template)(*args)` builds a `_TseytinFuse`, a node denoting
`template.compose({i: args[i]})` for a template over `VAR(0) .. VAR(n-1)`. It
changes the encoding of that subtree, never the function it computes, and it is
never introduced automatically.

It meets the invariant like any other node:

- **Labels.** Its list holds every wire its encoding needs, with the result
  last. The wires interior to the fused domain have no node of their own, so
  they are published only here. A caller can still read or constrain them, but
  cannot key them by node.
- **Clauses.** Its clauses are computed once, at construction, over placeholder
  wires (the *skeleton*). At emission they are renumbered onto its own labels
  and its arguments' result wires. Constant literals pass through unchanged.

For a template that is a single $`n`$-input AND or OR over `VAR(0) .. VAR(n-1)`
in order, the skeleton is the direct encoding: one wire and $`n + 1`$ clauses,
where a chain of two-input gates spends $`n - 1`$ wires and $`3(n-1)`$ clauses.
Any other template uses its own ordinary encoding, which is always correct.

Requirement 3 is not automatic for a hand-written encoding.
`node.verify()` checks it by a SAT equivalence call between the node and its
expansion (`node.expand()`). It is kept out of emission, since its cost is
exponential in the worst case and it would encode the node it is checking.

The template is copied when the node is constructed and again when the node is
copied, and the walks never enter it. A fusion node therefore shares no objects
with the surrounding DAG. Like any other node it is built from arguments that
already exist, so it adds no way for a DAG to become cyclic short of deliberate
mutation.
