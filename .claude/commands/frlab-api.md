---
description: Comprehensive API reference for all FRLab classes and functions — method signatures, return types, what generators yield.
---

# FRLab API Reference

Quick lookup for method signatures, constructor arguments, and generator behavior across all major FRLab modules.

---

## FeedbackRegister

```python
from FRLab.FeedbackRegister import FeedbackRegister

FeedbackRegister(
    seed: int | list[int] | list[list[int]] | np.ndarray,  # int: binary, LSB=index 0; 2-D: a batch, one state per row
    fn: FeedbackFunction,
    compile: bool = False   # if True, calls fn.compile() eagerly
)
```

**Key attributes:** `size: int`, `fn: FeedbackFunction`, `_state: np.ndarray[uint8]`, `_seed: np.ndarray[uint8]`

| Method | Signature | Notes |
|--------|-----------|-------|
| `seed(s)` | `int\|list\|ndarray → None` | Resets the stored seed; does not change current state |
| `reset()` | `→ None` | Copies `_seed` back into `_state` |
| `set_state(s)` | `int\|list\|ndarray → None` | Overwrites current state (copies ndarray in) |
| `clock(compiled=True)` | `→ None` | One cycle. Raises if compiled and fn not compiled |
| `run(limit=None, compiled=True, buffer=None)` | `→ Iterator[self]` | Yields self n times (t=0..n-1); register lands at t=n after. `buffer=K`: the same states, computed K at a time |
| `period(compiled=True, safe=True, limit=None)` | `→ tuple[int,int]\|None` | `(period, preperiod)`. Does not modify state. Brent (safe) or naive. `safe=False` runs one clock per state where Brent runs three to four; it measured 2.2–2.8× faster, and is only correct when the update is a bijection |
| `copy()` | `→ FeedbackRegister` | Deep copy |
| `to_JSON()` / `from_JSON(d)` | | Round-trip through dict |
| `to_file(path)` / `from_file(path)` | | JSON file I/O (`.json` extension required) |

**`run()` semantics:**
- Yields `self` — the register object, not a copy. `_state` changes every cycle.
- `run(n)` yields states t=0 through t=n-1. After the loop, register is at t=n.
- Two sequential `run(a)` / `run(b)` cover t=0..a+b-1 with no gaps or repeats.
- `run()` with no limit is infinite — break manually.
- Writes in the loop body through the register (`reg[i] = v`, `set_state`, `reset`, `clock`) are followed by every kind of run: the states after one are computed from the state it leaves.
- `run(n, buffer=K)` (compiled, one state) yields the same states at less cost per state for K of 64 or more: K states are computed per call into compiled code. During it `_state` is a different array at every iteration (keep `reg._state.copy()`), and `_prev_state` is not the previous state. A write into `reg._state[...]` itself is not seen by a buffered run. A batch and `compiled=False` ignore `buffer`; inside `numba.njit`, `run` takes no `buffer`.

**In a `numba.njit` function** (fn compiled): `reg.clock()`, `for r in reg.run(n)` (also `enumerate(reg.run(n))`, `zip`), `for bit in reg` (a batch: its states), `reg[i]` (an int, as in Python), `reg[i] = v`, `len(reg)`, `reg.size`, `reg.reset()`, `reg.set_state(int | bits)` (a batch: a 2-D array of the same number of states), `reg.period(compiled=True, safe=True, limit=None)` (Python's defaults; `None` or a tuple, `p[0]` once not None), `int(reg)` (int64; OverflowError above 63 bits). Not `reg.copy()`, `str(reg)`. A `BooleanFunction` `g` passed in is read with `g.eval(r)` (one state: a register, a yielded `r`, or a 1-D array/list of bits); its compiled form `f = g.compile()` takes the register or the yielded `r` too: `f(r)` is an int on one state; on a batch register, a `uint8` array of one value per state, or `f(r, out=values)`. There is no keystream method — write the loop, or the comprehension, which compiles to the same loop:

```python
@FRLab.njit
def keystream(reg, g, n):
    return np.array([g.eval(r) for r in reg.run(n)], dtype=np.uint8)

@FRLab.njit          # a generator expression needs FRLab.njit; numba.njit rejects it
def weight(reg, g, n):
    return sum(g.eval(r) for r in reg.run(n))
# cube sum over a batch register: [f(r, out=values).sum() & 1 for r in reg.run(n)]
```

**`FRLab.njit`** is `numba.njit(pipeline_class=FRLab.NumbaPipeline)`: numba's decorator with one compiler pass added, which compiles generator expressions as loops. Same arguments (bare, options such as `cache=True`/`parallel=True`, signatures), sets no option, returns numba's dispatcher; its functions call and are called by `numba.njit` functions. Write it qualified, `@FRLab.njit`. Everything in the paragraph above also works under plain `numba.njit`; only generator expressions need `FRLab.njit`. **Compiles under `FRLab.njit`** (over any iterable, not only registers): a generator expression handed to `sum`, `any`, `all`, `min`, `max` (with `default=`/`key=`), `list`, `set`, `dict`, `sorted` (with `reverse=`), `next`, `math.prod`, or looped over with `for`; nested in another or inside a nested `def`. Lazy as in Python (`any` stops early; `next(... for r in reg.run())` reads an endless run). **Compiles under either:** list and dict comprehensions; `np.array([...])` over `reg.run(n)`, a register, `enumerate`, `zip`; `any(xs)`/`all(xs)`; `sum(reg)`. **Not:** `tuple(genexpr)`, `sorted(genexpr, key=...)`, a generator expression used twice or passed to another function (`enumerate(genexpr)`), one inside an `inline="always"` function, `{x for ...}` (a numba bug; use `set(x for ...)`), `np.array([...])` over `reg.run()` with no count.

**Period defaults (limit):** compiled+safe=2²⁵, compiled+unsafe=2²⁶, uncompiled+safe=2¹⁴, uncompiled+unsafe=2¹⁶

---

## FeedbackFunction (base + subclasses)

All subclasses share the base interface.

```python
from FRLab.FeedbackFunctions import MPR, CMPR, Fibonacci, Galois, CrossJoin, TFunction, FCSR
```

**Base attributes:** `fn_list: list[BooleanFunction]`, `size: int`

| Method | Notes |
|--------|-------|
| `compile(optimize=True, backend="llvm", opt_level=None)` | `→ CompiledUpdate` (also stored as `_compiled`). Must call before `compiled=True` in register. Lowers the update gate by gate to LLVM IR and compiles it for this processor; `backend="numba"`, or a node class other than the built-in gates, `VAR` and a 0/1 `CONST`, compiles `generate_python(optimize=optimize)` with numba instead. `optimize=True` uses the optimized update when that saves operations, else each bit as written. `opt_level`: LLVM's 0–3, `None` chooses 3, or 0 for a very large update. The handle takes one state (`uint8` array) or a batch (one state per row), `out=` to write in place. Changing `fn_list` or a node of it through its methods discards the compiled update |
| `generate_python(output_name="next_state", array_name="curr_state", optimize=False)` | `→ list[str]` — statements computing the whole update, highest bit first. `optimize=True` rewrites the bits together to share logic and use fewer operations (`fn_list` is not changed) |
| `optimize()` | `→ FeedbackFunction` (plain base class) — the same update with the bits rewritten together to use fewer operations. For inspecting or exporting what `generate_python(optimize=True)` and `compile` use |
| `copy()` | Deep copy; `copy.copy` and `copy.deepcopy` are identical. Keeps node sharing and the compiled functions |
| `iterator(n)` | Yields `list[BooleanFunction]` — one per bit, symbolically unrolled for n steps |
| `gate_summary()` | `→ dict[str,int]` — counts of AND/XOR/NOT/VAR/CONST nodes. Linear registers still contain AND (one per ANF monomial) |
| `is_linear(allow_affine=False)` | `→ bool` — every bit's ANF has degree ≤ 1 and, unless `allow_affine`, no constant term. |
| `dense_str()` / `pretty_str()` / `anf_str()` | String representations |
| `generate_latex(output_name="x_{$bit}[t+1]", subfunction_name="g_{$bit,$index}", style=None, environment="align*", inline_subfunctions=False)` | `→ str` — the update as LaTeX, one equation per bit from the highest down; a subfunction shared between bits is defined once. `environment=None` returns the bare lines joined by `\\` (a LaTeX line break). See "LaTeX" under BooleanFunction |
| `write_VHDL(filename)` | Writes a VHDL entity for the update; each split-out subfunction becomes a declared signal |
| `to_JSON()` / `from_JSON(d)` / `to_file(p)` / `from_file(p)` | Serialization |

### MPR

```python
MPR(
    size: int,
    primitive_poly: str | list[int],  # list: [c0,c1,...,cn], coeff of x^i at index i
    update_poly: list[int] | str | int | None = None   # list of length n, or a hex string / int read as primitive_poly's string is; default multiplies by x
)
```

`primitive_poly` as a hex string from Koopman's tables is also accepted: its binary digits, MSB first, are the coefficients of x^0..x^(n-1), and x^n is appended. That is the reciprocal of Koopman's own reading ("12" is 1 + x^3 + x^5 here, x^5 + x^2 + 1 in his notation), and still primitive.

**Attributes:** `primitive_polynomial: list[int]`, `update_polynomial: list[int]`  
**Cached:** `minimal_polynomial: list[int]`

### CMPR

```python
CMPR(components: list[MPR | CMPR | FeedbackFunction])
# components ordered high-to-low block; nested CMPRs are flattened
```

**Key attributes:** `num_components`, `blocks`, `divisions`, `primitive_polynomials`, `update_polynomials`

| Method / Property | Notes |
|-------------------|-------|
| `generate_chaining(template)` | Apply chaining template (arman_template, fast_template, etc.) |
| `update_MPR(mpr_index, new_update_poly)` | Replace one block's update poly (invalidates cached props) |
| `blocks` | `@cached_property → list[list[int]]` — bit indices per block, high-to-low |
| `divisions` | Bit-index boundaries between blocks |
| `max_period` | `@cached_property → int` — LCM of all block periods |
| `expected_period` | `@cached_property → float` |
| `cycle_lengths` | `@cached_property → list[tuple[int,int]]` — (period, multiplicity) |
| `monomial_profiles(force_default=False)` | `→ list[MonomialProfile]` — one per bit |
| `root_expressions(locked_list=None, force_default=False)` | `→ list[RootExpression]` — one per bit |
| `estimate_LC(output_bit, locked_list=None)` | `→ tuple[int,int]` — (lower, upper) bounds |
| `fixpoint` | `@property → list[int]` — state where F(s)=s |
| `reverse_clock(state)` | `→ list[int]` — predecessor state |
| `update_matrices` | `@cached_property → list[ndarray]` — GF(2) matrix per block |
| `resolvent_matrices` | `@cached_property → list[ndarray]` — (I+UD)^{-1} per block |
| `has_chaining` | `@property → list[int]` — number of chaining terms per bit |
| `component_feedback` | `@property → list[BooleanFunction]` — linear (MPR) part per bit |
| `chaining_feedback` | `@property → list[BooleanFunction]` — nonlinear part per bit |

### Fibonacci / Galois

```python
Fibonacci(size: int, primitive_polynomial: str | list[int])
Galois(size: int, primitive_polynomial: str | list[int])
```

| Class method | Class | Notes |
|-------------|-------|-------|
| `from_seq(seq, nonlinear=False, bijective=False)` | Fibonacci | `→ (seed, register)` from output sequence (BM internally) |
| `from_seq(seq, bijective=False)` | Galois | `→ (seed, register)` from output sequence |
| `from_reg(F, bit=0, num_iters=None, nonlinear=False)` | Fibonacci | `→ (seed, register)` from running register |
| `from_reg(F, bit=0, num_iters=None)` | Galois | `→ (seed, register)` from running register |
| `invert()` | both | Toggle time-reversed mode |

`bijective=True` restricts the search to registers whose update map is a
bijection, on both the linear and nonlinear paths. It raises `ValueError` when
no such register shorter than `len(seq)` exists, and degenerates (returning a
length that grows with `len(seq)`) on sequences that are not purely periodic.
See `docs/architecture/registers/Bijective Register Synthesis.md`.

`Fibonacci.invert()` raises `ValueError` when the register is not a bijection
— the discarded bit must enter the feedback as a lone linear term. Registers
from `from_seq(..., nonlinear=True)` generally fail this unless `bijective=True`
was also passed. The inverse is built on the feedback's own gates, so it is
as large as the forward register and inverting is linear in its size.

**Attribute:** `update_matrix: @cached_property ndarray` (on both `Fibonacci`
and `Galois`; discarded by `invert()`, which rebuilds `fn_list`)

### CrossJoin

```python
CrossJoin(size: int, primitive_poly: str | list[int])
```

| Method | Notes |
|--------|-------|
| `generate_nonlinearity(max_ands=4, tap_density=0.75)` | Add random AND terms |
| `add_nonlinear_term(max_ands)` | Add one random AND term |
| `blocks` | `@property → list[list[int]]` — single block |
| `monomial_profiles()` | `→ list[MonomialProfile]` |
| `root_expressions()` | `→ list[RootExpression]` |
| `filter_generator()` | `→ (Fibonacci, tuple[BooleanFunction,...])` — base LFSR + filters |
| `convert_state(state)` | Convert CrossJoin state to base LFSR state |
| `compensation_list()` | Filter functions for base LFSR |

### TFunction

```python
TFunction(size: int)   # n-bit binary counter (triangular dependencies)
```

Inherits CMPR. Extra attribute: `induction_order: list[int]`

### FCSR

```python
FCSR(diadic_complexity: int, q: int)   # q must be odd positive
# size = 2*diadic_complexity - 1 (interleaved values + carries)
```

| Class method | Notes |
|-------------|-------|
| `from_seq(seq)` | `→ (seed, register)` from sequence (2-adic BM) |
| `from_reg(F, bit=0, num_iters=None)` | `→ (seed, register)` from running register |
| `state_from_frac(num, den)` | `→ (size, state)` from 2-adic fraction |

**Properties:** `carries → list[BooleanFunction]`, `values → list[BooleanFunction]`

---

## BooleanFunction and Gates

```python
from FRLab.BooleanLogic import AND, XOR, OR, NOT, VAR, CONST
from FRLab.BooleanLogic.BooleanFunction import BooleanFunction
```

**Constructors:**
```python
VAR(index: int)          # leaf: reads state[index]
CONST(value: Any)        # leaf: returns value (typically 0 or 1)
AND(*args)               # n-ary AND
XOR(*args)               # n-ary XOR
OR(*args)                # n-ary OR
NOT(arg)                 # unary NOT (arg_limit=1)
NAND(*args)
NOR(*args)
XNOR(*args)
```

**Core evaluation:**

| Method | Notes |
|--------|-------|
| `eval(state)` | `→ int` (a Python scalar, also on numpy bits). state is any indexable container |
| `eval_ANF(array)` | `→ BooleanANF`. array is list of BooleanANF; evaluates symbolically |
| `compile(optimize=True, backend="llvm", opt_level=None)` | `→ CompiledFunction` (also stored as `_compiled`): on one state (`uint8` array) an int, on a batch (one state per row) a `uint8` array of one value per row. Bits only. Lowered to LLVM IR, or compiled with numba as `FeedbackFunction.compile` is |
| `translate_ANF()` | `→ BooleanANF`. Convert to Algebraic Normal Form |

**Composition:**

| Method | Notes |
|--------|-------|
| `compose(input_map, in_place=False)` | Replace VAR(i) with input_map[i] (any indexable container of BooleanFunction) |
| `remap_indices(index_map, in_place=False)` | Remap VAR indices |
| `shift_indices(shift_amount, in_place=False)` | Add shift to all VAR indices |
| `remap_constants(const_map, in_place=False)` | Replace constant values; const_map is `list[tuple[old_val, new_val]]` |

**Structural:**

| Method | Notes |
|--------|-------|
| `copy()` | Deep copy of the DAG; a node shared in the original is shared in the copy. `copy.copy` and `copy.deepcopy` do the same |
| `postorder(stop=None)` | `→ Iterator[BooleanFunction]` — each node once, after all its arguments (iterative, so deep DAGs are fine). `stop(node) → True` skips a node and everything below it. Nodes are identified by object identity |
| `subfunctions()` | `→ list[BooleanFunction]` — reused subexpressions, topologically sorted |
| `inputs()` | `→ list[BooleanFunction]` — all VAR/CONST leaves |
| `idxs_used()` | `→ set[int]` — VAR indices that appear |
| `max_idx()` | `→ int` — highest VAR index |
| `is_leaf()` | `→ bool` |
| `gate_summary()` | `→ dict[str,int]` — node counts by type |
| `num_nodes()` | `→ int` |
| `merge_redundant(in_place=False)` | Flatten nested XOR/AND/OR into one gate (repeats cancel in XOR, collapse in AND/OR), drop one-argument gates. Subfunctions are kept whole. Linear in the DAG size; the order of a merged gate's arguments is unspecified |
| `binarize(in_place=False)` | Convert to binary (2-arg) gates |

**Logic optimization** (`from FRLab.BooleanLogic.Optimization import optimize, operation_count`):

| Function | Notes |
|----------|-------|
| `optimize(functions)` | `→ list[BooleanFunction]` — several functions rewritten as one DAG computing the same outputs in fewer two-input operations: equal logic built once across outputs, constants and cancelling terms simplified, shared pairs of terms extracted, common literals factored. Assumes bit values (0/1); other node classes and non-bit constants are kept as they are. Never more operations than the input; not guaranteed minimal. Inputs unchanged |
| `operation_count(functions)` | `→ int` — two-input operations to evaluate the functions together, each node object counted once |

See `docs/architecture/boolean-logic/Logic Optimization.md` for the passes, their sources and measurements.

**String / code generation:**

| Method | Notes |
|--------|-------|
| `dense_str()` | Single-line nested form |
| `pretty_str()` | Multiline with subfunctions listed |
| `generate_python(output_name="output", subfunction_prefix="fn", array_name="array", overrides=None, optimize=False)` | `→ list[str]` — one assignment per subfunction, then the output. `optimize=True` writes an optimized form (fewer operations, bits only) when there is one; it cannot be combined with `overrides`. `compile()` uses `optimize=True` |
| `generate_c(...)` | Same arguments and shape, C syntax |
| `generate_VHDL(...)` | Same arguments and shape, VHDL syntax |
| `generate_latex(output_name="f", subfunction_name="g_{$index}", style=None, overrides=None, inline_subfunctions=False)` | `→ list[str]` — LaTeX equations, subfunctions first. See below |

`overrides` maps a node to text written in its place (it is not expanded and gets no line of its own).

**LaTeX.** `generate_latex` places parentheses by precedence, not around every gate, and takes all of
its notation from a `LatexStyle` (`from FRLab.BooleanLogic import LatexStyle, LatexOperator`):

```python
g = AND(VAR(0), VAR(1))
f = XOR(g, VAR(2), NOT(AND(g, VAR(3))))

f.generate_latex()
# ['g_{1} &= x_{0} x_{1}', 'f &= g_{1} \oplus x_{2} \oplus \overline{g_{1} x_{3}}']
f.generate_latex(inline_subfunctions=True)
# ['f &= x_{0} x_{1} \oplus x_{2} \oplus \overline{x_{0} x_{1} x_{3}}']
f.generate_latex(style=LatexStyle.logical())    # \wedge, \vee, prefix \neg
# ['g_{1} &= x_{0} \wedge x_{1}', 'f &= g_{1} \oplus x_{2} \oplus \neg \left(g_{1} \wedge x_{3}\right)']

style = LatexStyle(variable="s_{$index}")              # any field, independently
style.operators["XOR"] = LatexOperator(" + ", precedence=1)
f.generate_latex(style=style, output_name="z_t")
# ['g_{1} &= s_{0} s_{1}', 'z_t &= g_{1} + s_{2} + \overline{g_{1} s_{3}}']
f.generate_latex(overrides={g: r"\gamma"})
# ['f &= \gamma \oplus x_{2} \oplus \overline{\gamma x_{3}}']
```

`LatexStyle` fields: `operators` (gate class name → `LatexOperator(join, precedence, negated=False,
associative=True)`), `variable` (`$index`), `constant` (`$value`), `negation` (`$expr`) with
`negation_delimits`, `parentheses`, and `line` (`$name`, `$expr`; default `"$name &= $expr"` for
`align`). Templates are `string.Template` strings (`$$` is a literal dollar); a callable taking the
same fields as keywords works anywhere a template does. Precedence constants `SUM`, `PRODUCT`,
`UNARY`, `ATOM` live in `FRLab.BooleanLogic.Latex`. XOR and OR share a precedence, so where they
meet the argument is always parenthesized.

**SAT:**

| Method | Notes |
|--------|-------|
| `sat(solver_name=None)` | `→ dict[int,bool] \| None` — a satisfying assignment (variables absent from the dict are don't-care), or `None` if unsatisfiable. `solver_name=None` means the solver setting (below) |
| `enum_models(solver_name=None)` | `→ Iterator[dict[int,bool]]` — every satisfying assignment, in the same partial form |
| `functionally_equivalent(other)` | `→ bool` — same truth table, decided as unsatisfiability of `XOR(self, other)`. No solver argument: the solver changes the time, not the answer, and comes from the setting |
| `tseytin(prev_clauses=None, prev_node_labels=None, prev_variable_labels=None)` | `→ (clauses, node_labels, variable_labels)` — CNF encoding; pass a previous result back in to encode several circuits on shared wires |
| `tseytin_labels(node_labels=None, variable_labels=None)` / `tseytin_clauses(label_map)` | The two passes `tseytin` runs, exposed separately. A node's last label is its result wire; labels ±1 are reserved for the constants, with the unit clause `(1,)` fixing them |

**The solver setting.** `FRLab.set_sat_solver(name)` chooses the PySAT solver of every SAT call that names none, for the process (`None` returns to the default, `"cadical195"`); `with FRLab.using_sat_solver(name):` chooses it for the calls made inside the block and wins over `set_sat_solver`; `FRLab.get_sat_solver()` reads it. An unknown name raises `ValueError` where it is set. The filters of the chaining templates (`NONCONSTANT`, `DISTINCT`, `UNIQUE`) prefer `"minisat22"` (much quicker to create, which is most of the cost on small functions) unless one of the two was used.

`TseytinFuse(template)(*args)` (from `FRLab.BooleanLogic.SAT`, also re-exported by `FRLab.BooleanLogic`) builds a node that evaluates `template` on `args` but is encoded as one unit: its interior wires are private to the node, and a template that is a single n-input AND or OR is encoded directly on one wire in n+1 clauses instead of a chain of two-input gates. `node.verify()` checks the fused encoding against the expanded subtree (`node.expand()`) with a SAT equivalence call; it is not run during encoding. See `docs/architecture/boolean-logic/SAT Encoding.md` for the per-node invariant every encoding, fused or not, satisfies.

**Measuring a function** (`FRLab.BooleanLogic.Properties`, from the truth table, ≲ 20 variables; `variables=None` means the indices the function reads, sorted, variable j = bit j of the input index): `truth_table(f)` → uint8 array of 2^n values; `walsh_spectrum(f)` → int64 array; `is_balanced(f)`; `nonlinearity(f)`; `correlation_immunity(f)`; `resiliency(f)` (−1 if unbalanced); `algebraic_immunity(f)` (≲ 12 variables). `f.degree()` is the algebraic degree.

---

## BooleanANF

```python
from FRLab.BooleanLogic.BooleanANF import BooleanANF

BooleanANF(nested_iterable=None, fast_init=False)
# BooleanANF()          → zero function
# BooleanANF([True])    → constant 1
# BooleanANF([[0,1]])   → x_0 * x_1
# BooleanANF([[0],[1]]) → x_0 XOR x_1
```

A monomial reads as the tuple of its variables in increasing order; `()` is the constant 1. `terms`, `monomials()` and iteration all give the same list, decoded from the bitsets at each read (keep it in a variable to read it twice). `term in p` searches the bitsets (about a microsecond on a large polynomial). Nothing is kept on a polynomial unless `materialize` is called.

| Operator / Method | Notes |
|-------------------|-------|
| `__xor__(other)` / `__add__(other)` | XOR: symmetric difference of term sets |
| `__and__(other)` / `__mul__(other)` | AND: Cartesian product of terms |
| `__invert__()` | NOT: XOR with constant 1 |
| `degree()` | `→ int` — max term length |
| `__len__()` | Number of terms |
| `__iter__()` | Iterate over the monomials `monomials()` lists (each a tuple of variables) |
| `terms` | `@property → list[tuple]` — the same list as `monomials()` |
| `__contains__(term)` | `term in p` — a list, tuple or set of variables (`()` is the constant; `True`/`1` also mean the constant, and `False`/`0` are in every polynomial) |
| `frozensets()` | `→ frozenset[frozenset]` — the monomials as a set of sets (empty frozenset = constant 1), for set algebra on them. Decoded at each call and not kept, unless `materialize("frozensets")` was called |
| `materialize(form="bitsets")` | `→ None` — keep a form of the monomials on the polynomial, built once. `"bitsets"` (default): a table that makes `term in p` a hash lookup, about five times faster than the search. `"frozensets"`: the set `frozensets()` returns, kept so that `frozensets()` no longer decodes and `in` looks up in it; about three times the table's memory. `ValueError` for any other form |
| `__eq__(other)` | Term-set equality |
| `compose(inputs)` | `→ BooleanANF` — each variable `v` replaced by the `BooleanANF` `inputs[v]` (a list for int variables, or a dict); a variable `inputs` lacks stays. `p.compose(update)` clocks a register's equation symbolically |
| `monomials()` | `→ list[tuple]` — graded order: by degree, then by the highest variable in which two differ; each tuple's variables increasing |
| `from_BooleanFunction(bf)` | `@classmethod → BooleanANF` |
| `to_BooleanFunction()` | `→ BooleanFunction` — a sum of products, monomials in the order `monomials()` lists them |
| `dense_str()` | String representation |

**Class methods:**
```python
BooleanANF.from_BooleanFunction(bf)   # convert BooleanFunction → BooleanANF
```

**Threads:**
```python
import FRLab

FRLab.set_num_threads(8)   # one operation may use 8 threads (default 1); raises ValueError unless an int >= 1
FRLab.get_num_threads()    # → int
```
With more than one thread allowed, a product of two large `BooleanANF`s (65,536 pairs of monomials or more) is cut into sub-products that run on that many threads; the result is the same. The compiled ANF kernels release the GIL, so operations on different polynomials also run in parallel on a caller's own threads (`ThreadPoolExecutor`) whatever the setting.

---

## Chaining Templates

```python
from FRLab.BooleanLogic.ChainingGeneration.Templates import arman_template, fast_template

# arman_template: structured random AND terms between blocks
template_fn = arman_template(max_and: int = 4)
C.generate_chaining(template=template_fn)

# fast_template: simpler random AND terms
template_fn = fast_template(max_and: int = 4)
```

Templates are callables: `template(cmpr: CMPR) → dict[int, BooleanFunction]`

The other templates in `Templates/`: `three_majority_template(correlation_immunity=3, algebraic_degree=4, require_unique=False)`, `old_ANF_template(max_and=4, max_xor=4)`, `prob_ANF_template(max_and=4, max_xor=4, p=1.00)`. They are built from the template nodes of `ChainingGeneration/TemplateBuilding.py` (`VALUE`, `GATE`, `FUNCTION`, `SAMPLE`, `FIXED`, `REPEAT`, `OPTIONAL`, and the SAT filters `NONCONSTANT`, `DISTINCT`, `UNIQUE`), each with `.sample()`. Sampling draws from both `random` and `np.random`: seed both to repeat a result.

---

## Annihilators

```python
from FRLab.Cryptanalysis.Components.Annihilators.SparseAnnihilator import annihilators
from FRLab.Cryptanalysis.Components.Annihilators.GaussianAnnihilator import annihilators as annihilators_gaussian

(d_ann, d_mult), basis = annihilators(output_fn)
# d_ann: optimal annihilator degree
# d_mult: optimal (f * annihilator) degree
# basis: list[BooleanFunction] — basis for the annihilator space

(d_ann, d_mult), basis = annihilators_gaussian(output_fn)
# Same return format; uses Gaussian elimination instead of sparse algorithm
```

Both algorithms find the minimum-degree annihilator. Sparse is generally faster for low-degree functions; Gaussian is more straightforward.

---

## Equation Generators

All generators are **functions** (not classes) returning iterators.

### SymbolicEqGenerator

```python
from FRLab.Cryptanalysis.Components.EquationGenerators.SymbolicEqGenerator import SymbolicEqGenerator

SymbolicEqGenerator(
    feedback_fn: FeedbackFunction,
    output_fn: BooleanFunction | list[BooleanFunction],
    limit: int,
    initialization=None,  # list[BooleanFunction] for partial state knowledge; None = fresh symbolics
    anf=False,            # True: yield BooleanANFs instead of BooleanFunctions
) → Iterator[BooleanFunction | list[BooleanFunction]]
```

- Yields `limit+1` equations: t=0 through t=limit (inclusive).
- With single `output_fn`: yields `BooleanFunction` each step.
- With `list[BooleanFunction]`: yields `list[BooleanFunction]` each step.
- `anf=True` yields the `BooleanANF`s instead, skipping a conversion that is a large share of the time; every store takes them.
- `initialization`: substitute known variables (e.g. replace VAR(i) with a constant).
- Slowest generator but most flexible; supports partial initialization.

### CubeEqGenerator

```python
from FRLab.Cryptanalysis.Components.EquationGenerators.CubeEqGenerator import CubeEqGenerator

CubeEqGenerator(
    feedback_fn: FeedbackFunction,
    output_fn: BooleanFunction | list[BooleanFunction],
    limit: int,
    var_map: dict[tuple[int,...], int],   # monomial -> index; from get_var_map(...)
) → Iterator[np.ndarray | list[np.ndarray]]
```

- Fastest generator (~1000x faster than Symbolic).
- Build `var_map` with `get_var_map(feedback_fn, monomial_profile, variable_blocks, ...)`
  (same module), from `cmpr.monomial_profiles()` and `cmpr.blocks`.

### SubstitutionEqGenerator

```python
from FRLab.Cryptanalysis.Components.EquationGenerators.SubstitutionEqGenerator import SubstitutionEqGenerator

SubstitutionEqGenerator(
    feedback_fn: FeedbackFunction,
    output_fn: BooleanFunction | list[BooleanFunction],
    limit: int,
    anf=False,            # True: yield BooleanANFs instead of BooleanFunctions
) → Iterator[BooleanFunction | list[BooleanFunction]]
```

- Similar to Symbolic but composes in opposite direction (faster when few bits feed the output); each step is one `BooleanANF.compose` per bit the output reads.
- Cannot accept partial initialization.
- NAA, RAA and FAA use `anf=True`.

---

## Equation Stores

### LUEqStore (most common)

```python
from FRLab.Cryptanalysis.Components.EquationStores.LUEqStore import LUEqStore

LUEqStore(
    comb_to_idx: dict[tuple[int,...], int] | None = None,  # None → dynamic (grows)
    consistent: bool = False   # True → check for contradictions (needs CONST column)
)
```

**Key attributes:** `rank` (= `num_eqs`), `num_vars`, `comb_to_idx`, `idx_to_comb`, `upper_matrix`, `lower_matrix`, `solved_for`

| Method | Notes |
|--------|-------|
| `insert_equation(eq, identifier=None, translate_ANF=True)` | `→ bool` (True if linearly independent / new info) |

- Dynamic store: grows `comb_to_idx` as new monomials appear. Accepts `BooleanFunction` or `BooleanANF`.
- Static store: fixed index map. Can also accept `np.ndarray` coefficient vectors.
- `identifier`: metadata (clock time, cube) stored for debugging; does not affect solving.

### Other Stores

```python
from FRLab.Cryptanalysis.Components.EquationStores.EqStore import EqStore         # dense matrix, no reduction
from FRLab.Cryptanalysis.Components.EquationStores.SymbolicEqStore import SymbolicEqStore  # list[BooleanANF], no reduction
from FRLab.Cryptanalysis.Components.EquationStores.GrobnerEqStore import GroebnerEqStore      # live Groebner basis, reducing
from FRLab.Cryptanalysis.Components.EquationStores.IndexedEqStore import IndexedEqStore    # base class (monomial indexing)
from FRLab.Cryptanalysis.Components.EquationStores.FilteringEqStore import FilteringEqStore  # base class (reducing stores; adds num_determined)
```

All share `insert_equation(eq, identifier=None, translate_ANF=True)` interface, and all take `eq` as a `BooleanFunction` or a `BooleanANF` (`EqStore`, `LUEqStore` and `SymbolicEqStore` also an `np.ndarray` row, in static mode).

---

## Equation Solving

```python
from FRLab.Cryptanalysis.Components.EquationSolving.LU_Solver import LUSolver
from FRLab.Cryptanalysis.Components.EquationSolving.GaussElim import GaussElimSolver
from FRLab.Cryptanalysis.Components.EquationSolving.Grob_Solver import GrobnerSolver
from FRLab.Cryptanalysis.Components.EquationSolving.GuessSolver import guess_and_solve
```

Each solver class has two methods:
- `reduce(equation_store, ...)` — applies the solver's reduction (LU back-substitution, RREF, or Gröbner basis) without guessing free variables.
- `solve(equation_store, feedback_fn, output_fn, keystream, *, ...)` — full pipeline: `reduce` + exhaustive guess-and-prune via `GuessSolver`. Derives `guess_bits` and `variable_indices` internally from the store. `LUSolver` is the most efficient (reuses cached decomposition); `GaussElimSolver` re-derives effect vectors from the RREF.
  Returns a `SolveResult` named tuple `(state, guesses, guess_bits)` (from `GuessSolver`), so `state, _, _ = solver.solve(...)` works.

Solver configuration is set at construction:
- `LUSolver(additional_constants=None)` / `GaussElimSolver(additional_constants=None)` — `additional_constants` is set by NAA internally
- `GrobnerSolver(simplify_mode=None)` — Gröbner simplification strategy

Module-level `reduce()` / `solve()` functions remain available alongside the classes.

---

## Attacks

### Naive Algebraic Attack (NAA)

```python
from FRLab.Cryptanalysis.Attacks.naive_algebraic_attack import NAA_offline, NAA_online

attack_data = NAA_offline(
    feedback_fn, output_fn, init_rounds,
    time_limit,             # seconds for offline phase
    monomial_profiles=None,  # from cmpr.monomial_profiles()
    variable_blocks=None     # from cmpr.blocks
)
# attack_data: NAAOfflineData with fields keystream_needed, guess_vars, upper_matrix,
#              lower_matrix, idx_to_comb, comb_to_idx, equation_times

result = NAA_online(
    feedback_fn, output_fn,
    keystream,      # np.ndarray of output bits
    attack_data,
    test_length=1000,
    solver=LUSolver(),         # or GaussElimSolver() (GrobnerSolver not supported for NAA)
)
# Solver classes: LUSolver, GaussElimSolver, GrobnerSolver
# from FRLab.Cryptanalysis.Components.EquationSolving.{LU_Solver,GaussElim,Grob_Solver}
```

### Fast Algebraic Attack (FAA)

```python
from FRLab.Cryptanalysis.Attacks.fast_algebraic_attack import FAA_offline, FAA_online

# First compute annihilators:
(d_ann, d_mult), basis = annihilators(output_fn)
annihilator = basis[0]
multiple = AND(output_fn, annihilator).translate_ANF()   # f * g → BooleanANF → back to BooleanFunction
multiple_fn = multiple.to_BooleanFunction()

attack_data = FAA_offline(
    feedback_fn, annihilator, multiple_fn,
    init_rounds, max_time,
    time_limit=120,
    monomial_profiles=None,
    variable_blocks=None
)
# attack_data: FAAOfflineData with fields annihilator_equations, linear_relation,
#              idx_to_comb, comb_to_idx, num_vars, keystream_needed, margin

comb_to_idx = attack_data.comb_to_idx
result = FAA_online(
    feedback_fn, output_fn,
    keystream, attack_data,
    solver=LUSolver(),                              # or GaussElimSolver(), GrobnerSolver()
    online_store=LUEqStore(comb_to_idx, consistent=True),  # or EqStore(comb_to_idx), GroebnerEqStore()
)
```

### Reduced Algebraic Attack (RAA)

```python
from FRLab.Cryptanalysis.Attacks.reduced_algebraic_attack import RAA_offline, RAA_online
# Same online interface as FAA (solver, online_store); offline returns RAAOfflineData
# (annihilator_equations, multiple_equations, idx_to_comb, comb_to_idx, num_vars,
#  keystream_needed, margin). Cube attacks return CubeAttackData (equations,
#  known_bits, comb_to_idx, idx_to_comb, num_vars).
```

### Output: logging and progress

Functions take no `verbose` / `print_depth` arguments; one setting controls how much prints.
Output goes to standard output; pipe it (`python run.py > run.txt`) to keep a record.

```python
import logging
import FRLab
FRLab.logging.level = logging.INFO     # nested phases, results, live progress bars (rich)
FRLab.logging.level = logging.DEBUG    # plus per-step solver/store detail
FRLab.logging.level = logging.WARNING  # the default: warnings and errors only
FRLab.logging.level = "OFF"            # nothing at all (level names as strings also work)
```

In a terminal or notebook, progress is drawn as live bars. Piped output gets no bars; an open
meter writes a plain progress line every ~10 s instead.

Library code reports through `FRLab.Reporting.get_logger(__name__)`: `@log.stage(title)` on a
function (one nesting level per call, closes with "title finished: T"), `log.step(title)` as a
statement (ends the previous step), `log.progress(desc, total=...)` for a meter
(`update` / `update_to` / `set_status` / `set_result` / `close`; `set_result` appends what
the loop found to the summary line, as in `Check 1: 544/544 in 0.00 s (2.4 Mb/s); satisfied`).
Close a meter before logging the loop's result, or the summary prints after it. Generator
functions cannot be stages; they log lines.

---

## Tools

### Orders and discrete logarithms (`FRLab.Tools.AlgClosure`)

```python
from FRLab.Tools.AlgClosure.NumberTheory import order, get_field, carmichael_lambda
order(num, mod, multiple=None)   # -> int: least k >= 1 with num^k = 1 mod `mod`
get_field(q)                     # -> int: degree n of the least GF(2^n) holding period q
carmichael_lambda(m)             # -> int: the lcm of the orders of the units mod m

from FRLab.Tools.AlgClosure.DLP import discrete_logarithm, DLP_brute_force
dlp = discrete_logarithm(polynomial, base)   # polynomial: n+1 coefficients, base: n
dlp(element)                     # -> int in [0, order of base), or None if not a power
```

`order` starts from Carmichael's lambda (or `multiple`, an exponent known
to give 1, when factoring the modulus is out of reach) and strips its primes
while the power stays 1; a number sharing a factor with the modulus raises
`ValueError`. `discrete_logarithm` reduces to the prime factors of the base's
order, searches each by baby steps and giant steps (primes up to about 2^44),
and by index calculus for a larger prime in a field of at most 63 bits
(GF(2^61) takes 0.75 s to prepare and 4 ms per logarithm). GF(2^89) and
GF(2^127) with the base x raise `ValueError`. `DLP_brute_force` clocks a
register and is the reference. Theory:
`docs/theory/foundations/roots-and-the-algebraic-closure/Orders and Discrete Logarithms.md`.

### Register Synthesis (Berlekamp-Massey and variants)

```python
from FRLab.Tools.RegisterSynthesis.lfsrSynthesis  import berlekamp_massey
from FRLab.Tools.RegisterSynthesis.nlfsrSynthesis import BM_NL, KMP_table
from FRLab.Tools.RegisterSynthesis.fcsrSynthesis  import BM_FCSR

lc, poly  = berlekamp_massey(seq, bijective=False)  # seq: list[int] or np.ndarray
# lc:   linear complexity (int)
# poly: coefficient array (ndarray) of the minimal polynomial, dual convention
lc, poly  = berlekamp_massey(sequences)  # 2-D array, one sequence per row: their joint
# relation, the shortest every row satisfies (rows fitted together, bit-sliced; not with bijective)

m, f      = BM_NL(seq, bijective=False)
# m: register length (int); f: BooleanFunction feedback on the top bit

size, p, q = BM_FCSR(seq)
# size: 2-adic complexity (int); p/q: the fraction matching the prefix
```

`bijective=True` restricts the linear and nonlinear searches to registers
whose update map is a bijection (`BM_FCSR` has no such option). It raises
`ValueError` when no such fit exists below `len(seq)`. Read the precondition before using it: on a sequence
with a genuine transient the search degenerates silently rather than failing.
See `docs/architecture/registers/Bijective Register Synthesis.md`.

Streaming variants: `berlekamp_massey_iterator(seq, yield_rate=1000, bijective=False)`,
`BM_NL_iterator(seq, yield_rate=1000, yield_corrected=True, bijective=False)`,
`BM_FCSR_iterator(seq, yield_rate)`. Each yield of `berlekamp_massey_iterator`
is the batch fit of the bits read so far; with `bijective=True` the iterators
do not stream, each yield being a batch fit of the prefix at the batch cost.

### RootExpression

```python
from FRLab.Tools.RootCounting.RootExpression import RootExpression

re = cmpr.root_expressions()[i]   # get for bit i
re.upper()   # → int: upper bound on linear complexity
re.lower()   # → float: statistical estimate (lower value)

# Arithmetic:
re1 + re2    # union (XOR of sequences)
re1 * re2    # product (AND/convolution of sequences)
re.extend(jordan_set)  # add roots with multiplicity
re1 == re2   # same terms (one form per expression); hashable
re.root_table  # {fields: {JordanSet, ...}}, a copy built on each read
```

`RootExpression` and `MonomialProfile` are immutable; every operation returns a
new object. Both work inside `numba.njit` (`+ ^ * & ~ == len`); count
(`upper()`, `lower()`) in Python, where the integers are exact.

### MonomialProfile

```python
from FRLab.Tools.RootCounting.MonomialProfile import MonomialProfile, TermSet

mp = cmpr.monomial_profiles()[i]            # for bit i
mp = MonomialProfile([TermSet({0: 7}, {0: 1})])   # {block: size}, {block: count}
mp = MonomialProfile.from_arrays([0, 2], [7, 3], [[1, 3], [2, -1]])  # blocks, sizes, one row per term (-1: block absent)
mp.upper()   # → int: number of monomials allowed (exact)
mp1 + mp2, mp1 * mp2, ~mp   # sum, product, sum with the constant
mp.terms     # frozenset of TermSet, a copy built on each read
mp.get_cube_candidates()    # cube profiles for a cube attack
```

See `docs/architecture/root-counting/Weight Tables.md`.

### Cost Estimation

```python
from FRLab.Tools.CostEstimation import estimate_cost_comp, estimate_cost_cube

profiles = cmpr.monomial_profiles()
comp_cost = estimate_cost_comp(feedback_fn, output_fn, profiles)
cube_cost = estimate_cost_cube(feedback_fn, output_fn, profiles)
# Both return int (coefficient flip count)
```

### BooleanGF

```python
from FRLab.BooleanLogic.BooleanGF import BooleanGF

D   = BooleanGF.delay()       # delay operator
one = BooleanGF.one()
zero = BooleanGF.zero()
x   = BooleanGF.from_int(3)   # integer value as polynomial

# Arithmetic: +, *, /, ** all work; returns BooleanGF
bg = D / (D + one)
bg.simplify()

# From sequence:
bg = BooleanGF.from_seq(seq)   # BM on integer sequence → rational poly
```

---

## Common Patterns

### Run + collect stream

```python
F = FeedbackRegister(1, M3)
output_fn = VAR(0)
stream = np.array([int(output_fn.eval(reg._state)) for reg in F.run(100, compiled=False)])
```

### Chained sequential runs

```python
F = FeedbackRegister(1, M3)
# Process first 50 states
for reg in F.run(50, compiled=False):
    process(reg._state.copy())
# Continue from state 50
for reg in F.run(50, compiled=False):
    process(reg._state.copy())
```

### Symbolic equation pipeline

```python
M3 = MPR(3, [1,1,0,1], [1,0,1])
output_fn = VAR(0)
store = LUEqStore()

for eq in SymbolicEqGenerator(M3, output_fn, limit=15):
    store.insert_equation(eq)

print(f"rank {store.rank} / {store.num_vars} monomials")
```

### Full FAA experiment (small scale)

```python
M5 = MPR(5, [1,0,1,0,0,1], [1,1,0,0,1])
M3 = MPR(3, [1,1,0,1], [1,0,1])
C = CMPR([M5, M3])
C.generate_chaining(template=arman_template(max_and=2))
output_fn = XOR(AND(VAR(0), VAR(1)), VAR(2))

(d_ann, d_mult), basis = annihilators(output_fn)
ann = basis[0]
mult_anf = AND(output_fn, ann).translate_ANF()
mult_fn = mult_anf.to_BooleanFunction()

attack_data = FAA_offline(C, ann, mult_fn, 0, 500,
    time_limit=30,
    monomial_profiles=C.monomial_profiles(), variable_blocks=C.blocks)

secret = 42
F = FeedbackRegister(secret, C)
ks = np.array([int(output_fn.eval(reg._state)) for reg in F.run(attack_data.keystream_needed, compiled=False)])

result = FAA_online(C, output_fn, ks, attack_data)
```

### Enumerate CMPR bit structure

```python
C = CMPR([M7, M5, M3])
for b_idx, block in enumerate(C.blocks):
    print(f"Block {b_idx} (n={len(block)}): bits {block}")
```

### CrossJoin with nonlinearity

```python
from FRLab.FeedbackFunctions import CrossJoin
cj = CrossJoin(7, [1,0,0,0,0,1,1,1])   # primitive degree-7 poly
cj.generate_nonlinearity(max_ands=3, tap_density=0.5)
F = FeedbackRegister(1, cj)
print(F.period(compiled=False))
```

### BooleanANF arithmetic

```python
from FRLab.BooleanLogic.BooleanANF import BooleanANF

x0 = BooleanANF([[0]])   # x_0
x1 = BooleanANF([[1]])   # x_1
one = BooleanANF([True]) # constant 1

f = x0 * x1 + x0 + one   # x_0*x_1 XOR x_0 XOR 1
print(f.degree(), len(f))
```

---

## Serialization

Every class inheriting `FRLab.JSON_Serialization.Serializable` — `BooleanFunction` (and every gate/leaf),
`BooleanANF`, `BooleanGF`, `FeedbackFunction` (and every register type), `FeedbackRegister` — supports:

```python
obj.to_JSON()            # → dict  
Class.from_JSON(d)       # → instance; ValueError if d encodes a class that is not Class or a subclass
obj.to_file("path.json") # writes JSON (must end .json)
Class.from_file("path.json")

# Several objects in one file, with shared structure kept shared:
from FRLab.JSON_Serialization import generate_JSON, parse_JSON
d = generate_JSON(fn_a, fn_b, register)       # a node used by both functions is stored once
fn_a2, fn_b2, register2 = parse_JSON(d)       # ...and comes back as ONE object referenced by both
```

- `parse_JSON` finds classes in a registry filled as subclasses are defined — import the defining
  module first, or it raises `TypeError` naming the class.
- `BooleanANF` variables must be ints, strings, floats, bools, `None`, or tuples of those.
- `BooleanGF` must be over GF(2).
- `BooleanANF` and `BooleanGF` compare and hash by value, so equal ones are stored once.
- A new serializable class inherits `Serializable` and implements `_generate_JSON_entry` /
  `_parse_JSON_entry`; it overrides `generate_ids` only if it refers to other serializable objects.
- A `BooleanFunction` node field that may hold another serializable object is listed in the class's
  `_JSON_references` (`CONST.value`, the fused SAT node's `template`). Such objects are stored by
  reference (under `__refs__` in the entry), so a `CONST(BooleanANF)` from `remap_constants`
  round-trips and one object used by several nodes comes back as one object. Plain values are
  stored as they are.
