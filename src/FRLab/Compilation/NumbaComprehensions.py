"""`FRLab.njit`: `numba.njit` with a compiler pass for generator expressions.

A loop over a register is most readable as a comprehension, and Python's
reductions take a generator expression:

.. code-block:: python

    @FRLab.njit
    def weight(reg, f, n):
        return sum(f.eval(r) for r in reg.run(n))


    @FRLab.njit
    def keystream(reg, f, n):
        return np.array([f.eval(r) for r in reg.run(n)], dtype=np.uint8)

numba compiles neither as it stands. It rejects every generator expression,
over a register or over `range`, because it inlines a closure where it is
called and a closure that yields cannot be inlined as a call. It turns
`np.array([... for x in xs])` into a loop filling an array only for the
iterables whose length it knows, and fails to type the rewritten loop for any
other. This module makes both compile, to the loop a user would write by
hand, and replaces nothing inside numba to do it:

**A generator expression becomes the loop that consumes it.** A generator
expression is used once, by what it is handed to. Handed to `sum`, `any`,
`all`, `min`, `max`, `list`, `set`, `dict`, `sorted`, `next` or `math.prod`,
the call is replaced by that function written as a Python `for` loop over its
argument (the templates below), inlined by numba's own inliner. (`sorted`
with a `key` is not among them: numba's sort is not stable, and the result
would order equal keys differently from Python.) A `for` loop
over a generator expression, the user's or a template's, is then fused with
it: the generator's body is placed where the loop asked for its iterator, its
`yield` hands the value to the loop's body, the body's jumps back to the
loop's head resume the generator after the `yield`, and the generator's
return leaves the loop. Nothing is left that yields, the generator's
variables and the loop's are in one function, and LLVM compiles the result as
it would the hand-written loop. Evaluation order is Python's: each value is
computed when the consumer asks for it, so `any` stops at the first true
value and `next` reads an endless `reg.run()`. A generator expression inside
another, or inside a nested function, is reached by reading the function
that holds it here (`_inlined`) and not with numba's inliner, which would
reject it.

**The pass, the pipeline and `njit`.** The fusion has to run before numba's
closure inliner, and what numba provides for a pass that early is a compiler
pipeline named in the call. `FuseGeneratorExpressions` is the pass,
`NumbaPipeline` numba's default pipeline with the pass added, and `njit`
numba's decorator called with that pipeline: the same arguments, no option
set, numba's dispatcher returned. It acts on the functions compiled with it
and on no others; under `numba.njit` a generator expression is rejected by
numba as it always was.

**`np.array([...])` over `reg.run(n)`, a register, `enumerate` and `zip`.**
numba's rewrite needs the iterator's length before the loop, from its
function `length_of_iterator`; `_length` below is added to that function for
these iterators through `numba.extending.overload`, numba's supported way to
teach a function a new type. `any` and `all` over an iterable, which numba
does not have at all, and `sum` over a register's bits, are added the same
way. These are registered when FRLab is imported and apply under
`numba.njit` too.

**Set comprehensions** are not compiled. `SET_ADD i` adds to the set `i`
entries down the stack; numba reads the top of the stack whatever `i` is,
which is the iterator inside a comprehension, and the function fails to
type. That is in numba's reading of the bytecode, before any pass.
`set(x for x in xs)` builds the same set.

Python 3.14 and later compile `any(<genexpr>)` (and `all`, `tuple`, `list`,
`set`) as a test, `any is <the builtin>`, with the loop inlined on one branch
and the call on the other. Both compute the same value; numba mistranslates
the inlined branch, so the fusion keeps the call.

Python before 3.15 makes the iterator a generator expression loops over
before it calls the generator, `genexpr(iter(xs))`, and the generator loops
over its parameter as it is; 3.15 calls `genexpr(xs)` and the generator
calls `iter` itself, at its loop; 3.13 does both. Where `xs` is itself a
generator expression, the `getiter` at the call stands apart from the loop
that the outer generator's body brings once it is inlined; the fusion moves
it to that loop, or drops it where the loop has its own
(`_moved_to_its_loop`), and then reads the three forms alike.

docs/architecture/compilation/compilation-design/User Code in Numba.md has
the measurements, and Alternatives and Deferred Work.md beside it the
designs that replaced functions inside numba, which were removed.
"""
import builtins
import inspect
import math
import operator
import types as pytypes
import warnings
from typing import Any

import numba
from numba import types
from numba.core import cgutils, compiler, cpu, errors, inline_closurecall, ir, ir_utils
from numba.core.compiler_machinery import FunctionPass, register_pass
from numba.core.ir_utils import build_definitions, get_definition, guard, next_label
from numba.core.typing.templates import signature
from numba.core.untyped_passes import WithLifting
from numba.extending import intrinsic, overload

from FRLab.Compilation.NumbaRegister import (
    BitsType,
    RegisterLikeType,
    RunType,
    StatesType,
)

# ── The consumers, as loops ─────────────────────────────────────────────────
#
# Each is the builtin of its name, written as a `for` loop over its argument.
# They are never called: numba's inliner places their bytecode at the call,
# and the fusion below joins the loop to the generator expression. `best` is
# assigned before it is read on every path that reads it; numba types it from
# its one assignment. A loop that only appends is written as that loop
# (PERF402 would have `list(iterable)`, the call these stand for).

def _sum(iterable, start=0):
    total = start
    for value in iterable:
        total = total + value
    return total


def _prod(iterable, start=1):
    total = start
    for value in iterable:
        total = total * value
    return total


def _any(iterable):
    for value in iterable:
        if value:
            return True
    return False


def _all(iterable):
    for value in iterable:
        if not value:
            return False
    return True


def _min(iterable):
    empty = True
    for value in iterable:
        if empty:
            best = value
            empty = False
        elif value < best:
            best = value

    if empty:
        raise ValueError("min() iterable argument is empty")
    return best


def _min_default(iterable, default):
    empty = True
    for value in iterable:
        if empty:
            best = value
            empty = False
        elif value < best:
            best = value

    if empty:
        return default
    return best


def _min_key(iterable, key):
    empty = True
    for value in iterable:
        rank = key(value)
        if empty:
            best = value
            least = rank
            empty = False
        elif rank < least:
            best = value
            least = rank

    if empty:
        raise ValueError("min() iterable argument is empty")
    return best


def _min_key_default(iterable, key, default):
    empty = True
    for value in iterable:
        rank = key(value)
        if empty:
            best = value
            least = rank
            empty = False
        elif rank < least:
            best = value
            least = rank

    if empty:
        return default
    return best


def _max(iterable):
    empty = True
    for value in iterable:
        if empty:
            best = value
            empty = False
        elif value > best:
            best = value

    if empty:
        raise ValueError("max() iterable argument is empty")
    return best


def _max_default(iterable, default):
    empty = True
    for value in iterable:
        if empty:
            best = value
            empty = False
        elif value > best:
            best = value

    if empty:
        return default
    return best


def _max_key(iterable, key):
    empty = True
    for value in iterable:
        rank = key(value)
        if empty:
            best = value
            most = rank
            empty = False
        elif rank > most:
            best = value
            most = rank

    if empty:
        raise ValueError("max() iterable argument is empty")
    return best


def _max_key_default(iterable, key, default):
    empty = True
    for value in iterable:
        rank = key(value)
        if empty:
            best = value
            most = rank
            empty = False
        elif rank > most:
            best = value
            most = rank

    if empty:
        return default
    return best


def _list(iterable):
    items = []
    for value in iterable:
        items.append(value)  # noqa: PERF402
    return items


def _set(iterable):
    items = set()
    for value in iterable:
        items.add(value)
    return items


def _dict(iterable):
    items = {}
    for key, value in iterable:
        items[key] = value
    return items


def _sorted(iterable):
    items = []
    for value in iterable:
        items.append(value)  # noqa: PERF402
    items.sort()
    return items


def _sorted_reverse(iterable, reverse):
    items = []
    for value in iterable:
        items.append(value)  # noqa: PERF402
    items.sort(reverse=reverse)
    return items


def _next(iterable):
    for value in iterable:
        return value
    raise StopIteration


def _next_default(iterable, default):
    for value in iterable:
        return value
    return default


# min and max, by which of `key` and `default` the call names
_EXTREMES = {
    builtins.min: {
        (False, False): _min, (False, True): _min_default,
        (True, False): _min_key, (True, True): _min_key_default
    },
    builtins.max: {
        (False, False): _max, (False, True): _max_default,
        (True, False): _max_key, (True, True): _max_key_default
    },
}

_UNSUPPORTED = (
    "FRLab.njit compiles a generator expression where a loop can take its place: handed straight to "
    "sum, any, all, min, max, list, set, dict, sorted, next or math.prod, or looped over by for. "
    "This one is used another way (kept in a variable and used twice, passed to another function, "
    "or to one of those with arguments it does not take here, such as sorted with a key, whose "
    "order numba does not keep stable). Write it as a list comprehension, or as the loop.")


def _template(
    function: Any,
    call: ir.Expr
) -> Any:
    """The loop that stands for `function(<generator expression>, ...)`, or None if there is none.

    :param function: The function called, as Python object.
    :type function: Any
    :param call: The call, whose first argument is the generator expression.
    :type call: ir.Expr
    :return: The template to inline in place of the call, or None.
    :rtype: Callable | None
    """
    positional = len(call.args)
    names = {name for name, _ in call.kws}
    if call.vararg is not None or call.varkwarg is not None:
        return None

    if function is builtins.sum or function is math.prod:
        if positional <= 2 and names <= {"start"} and positional + len(names) <= 2:
            return _sum if function is builtins.sum else _prod
        return None

    if function is builtins.min or function is builtins.max:
        # with a second positional argument, min compares its arguments
        if positional == 1 and names <= {"key", "default"}:
            return _EXTREMES[function]["key" in names, "default" in names]
        return None

    if function is builtins.sorted:
        # not with `key`: numba's sort is not stable, and values with equal
        # keys would come out in another order than Python's
        if positional != 1 or not names <= {"reverse"}:
            return None
        return _sorted_reverse if names else _sorted

    if function is builtins.next:
        if names or positional > 2:
            return None
        return _next if positional == 1 else _next_default

    # the rest take the iterable alone
    if positional != 1 or names:
        return None

    if function is builtins.any:
        return _any
    if function is builtins.all:
        return _all
    if function is builtins.list:
        return _list
    if function is builtins.set:
        return _set
    if function is builtins.dict:
        return _dict
    return None


# ── The fusion ───────────────────────────────────────────────────────────────

def _is_generator_expression(value: Any) -> bool:
    return (isinstance(value, ir.Expr) and value.op == "make_function"
            and value.code.co_name == "<genexpr>" and bool(value.code.co_flags & inspect.CO_GENERATOR))


def _first_generator_expression(func_ir: ir.FunctionIR) -> ir.Assign | None:
    """The first statement that makes a generator expression, or None."""
    for block in func_ir.blocks.values():
        for stmt in block.body:
            if isinstance(stmt, ir.Assign) and _is_generator_expression(stmt.value):
                return stmt
    return None


def _holds_a_generator_expression(code: pytypes.CodeType) -> bool:
    """Whether a function's code has a generator expression in it, at any depth."""
    for constant in code.co_consts:
        if isinstance(constant, pytypes.CodeType):
            if constant.co_name == "<genexpr>" and constant.co_flags & inspect.CO_GENERATOR:
                return True
            if _holds_a_generator_expression(constant):
                return True
    return False


def _is_function_holding_one(value: Any) -> bool:
    """Whether `value` makes a nested function, not a generator, with a generator expression in it."""
    return (_is_op(value, "make_function") and not value.code.co_flags & inspect.CO_GENERATOR
            and _holds_a_generator_expression(value.code))


def _has_one(func_ir: ir.FunctionIR) -> bool:
    """Whether the function makes a generator expression, or a nested function that does."""
    for block in func_ir.blocks.values():
        for stmt in block.body:
            if isinstance(stmt, ir.Assign) and (_is_generator_expression(stmt.value)
                                                or _is_function_holding_one(stmt.value)):
                return True
    return False


def _read_by(stmt: ir.Stmt) -> list[ir.Var]:
    """The variables a statement reads."""
    if isinstance(stmt, ir.Del):
        return []
    if not isinstance(stmt, ir.Assign):
        return stmt.list_vars()

    value = stmt.value
    if isinstance(value, ir.Var):
        return [value]

    # an expression or a yield; an argument, constant or global reads nothing
    if isinstance(value, (ir.Expr, ir.Yield)):
        return value.list_vars()
    return []


def _read_counts(func_ir: ir.FunctionIR) -> dict[str, int]:
    counts: dict[str, int] = {}
    for block in func_ir.blocks.values():
        for stmt in block.body:
            for var in _read_by(stmt):
                if var.name in counts:
                    counts[var.name] += 1
                else:
                    counts[var.name] = 1

    return counts


def _generator_in(
    func_ir: ir.FunctionIR,
    var: Any
) -> tuple[ir.Expr, ir.Expr, list[str]] | None:
    """The generator expression `var` holds, if it holds one that only `var` reads.

    A generator expression reaches its consumer through a chain of names, one
    assigned to the next: the temporary its call is assigned to, then a
    template's argument. Each must be assigned once and read once, so that
    the generator has one consumer and can be made where that consumer is.

    :param func_ir: The function.
    :type func_ir: ir.FunctionIR
    :param var: The variable the consumer reads.
    :type var: Any
    :return: The call making the generator, its `make_function`, and the
        names of the chain, or None.
    :rtype: tuple[ir.Expr, ir.Expr, list[str]] | None
    """
    if not isinstance(var, ir.Var):
        return None

    # back along the chain to the first value that is not a name
    chain = [var.name]
    while True:
        definitions = func_ir._definitions.get(chain[-1], [])
        if len(definitions) != 1:
            return None
        value = definitions[0]
        if not isinstance(value, ir.Var):
            break
        chain.append(value.name)

    if not (isinstance(value, ir.Expr) and value.op == "call"):
        return None
    maker = guard(get_definition, func_ir, value.func)
    if not _is_generator_expression(maker):
        return None

    counts = _read_counts(func_ir)
    for name in chain:
        if counts.get(name, 0) != 1:
            return None

    return value, maker, chain


def _called(
    func_ir: ir.FunctionIR,
    call: ir.Expr
) -> Any:
    """The Python object a call calls, where it is a global or an attribute of a global module."""
    callee = guard(get_definition, func_ir, call.func)
    if isinstance(callee, (ir.Global, ir.FreeVar)):
        return callee.value

    if isinstance(callee, ir.Expr) and callee.op == "getattr":
        module = guard(get_definition, func_ir, callee.value)
        if isinstance(module, (ir.Global, ir.FreeVar)) and inspect.ismodule(module.value):
            return getattr(module.value, callee.attr, None)
    return None


def _inline_consumer(func_ir: ir.FunctionIR) -> bool:
    """Replace one call of a consumer on a generator expression by the consumer's loop."""
    for block in list(func_ir.blocks.values()):
        for i, stmt in enumerate(block.body):
            if not (
                isinstance(stmt, ir.Assign) and isinstance(stmt.value, ir.Expr) and stmt.value.op == "call"
            ):
                continue

            call = stmt.value
            if not call.args or _generator_in(func_ir, call.args[0]) is None:
                continue
            template = _template(_called(func_ir, call), call)
            if template is None:
                continue

            inline_closurecall.inline_closure_call(
                func_ir, func_ir.func_id.func.__globals__, block, i, template
            )
            return True

    return False


def _is_op(
    value: Any,
    op: str
) -> bool:
    return isinstance(value, ir.Expr) and value.op == op


def _loop_started_at(
    func_ir: ir.FunctionIR,
    block: ir.Block,
    i: int
) -> tuple[int, ir.Var, list, int, int] | None:
    """The `for` loop the `getiter` at `block.body[i]` starts.

    numba translates `for x in it` as `getiter`, a jump to the loop's head,
    and in the head `iternext`, `pair_first` (the value), `pair_second`
    (whether there was one) and a branch on it, to the body or out of the
    loop. A loop whose body always leaves has no jump back, and its head
    merged into the block of the `getiter`; it is split off again here.

    :return: The head's label, the variable the value is assigned to, the
        head's other statements (run once a value is there), the label of the
        body and the label of the exit; or None if the statement does not
        start such a loop.
    :rtype: tuple[int, ir.Var, list, int, int] | None
    """
    iterators = {block.body[i].target.name}
    for k in range(i + 1, len(block.body)):
        later = block.body[k]
        # a copy of the iterator
        if isinstance(later, ir.Assign) and isinstance(later.value, ir.Var) and later.value.name in iterators:
            iterators.add(later.target.name)
            continue

        # a head merged into this block: split it off
        if (
            isinstance(later, ir.Assign) and _is_op(later.value, "iternext")
            and later.value.value.name in iterators
        ):
            head = next_label()
            func_ir.blocks[head] = ir.Block(block.scope, later.loc)
            func_ir.blocks[head].body = block.body[k:]
            block.body = block.body[:k] + [ir.Jump(head, later.loc)]
            break

        # anything else before the terminator: not the start of such a loop
        if k < len(block.body) - 1:
            return None

    if not isinstance(block.terminator, ir.Jump):
        return None

    head = block.terminator.target
    body = [stmt for stmt in func_ir.blocks[head].body if not isinstance(stmt, ir.Del)]
    if not (body and isinstance(body[0], ir.Assign) and _is_op(body[0].value, "iternext")
            and body[0].value.value.name in iterators and isinstance(body[-1], ir.Branch)):
        return None

    # the value, the test of whether there was one, and the head's other statements
    pair = body[0].target.name
    item = None
    kept = []
    for stmt in body[1:-1]:
        if (
            isinstance(stmt, ir.Assign) and _is_op(stmt.value, "pair_first")
            and stmt.value.value.name == pair
        ):
            if item is not None:
                return None
            item = stmt.target
        elif (
            isinstance(stmt, ir.Assign) and _is_op(stmt.value, "pair_second")
            and stmt.value.value.name == pair
        ):
            if stmt.target.name != body[-1].cond.name:
                return None
        else:
            kept.append(stmt)

    if item is None:
        return None
    return head, item, kept, body[-1].truebr, body[-1].falsebr


def _moved_to_its_loop(
    func_ir: ir.FunctionIR,
    start: ir.Assign
) -> bool:
    """Move the `getiter` `start` to where the loop over its iterator starts.

    Python before 3.15 makes the iterator of a generator expression's
    argument before it calls the generator, `genexpr(iter(xs))`, and the
    generator loops over the parameter it is given; 3.15 passes `xs`, and
    the generator calls `iter` at its loop. Where `xs` is a generator
    expression, the `getiter` of the earlier form stands at the call, and
    once the outer generator is inlined its parameter is a copy of the
    iterator, with whatever comes before the loop between the two. The
    `getiter` is put in place of the last copy, which is where the loop
    starts, as 3.15 writes it. `iter` of a generator is that generator, so
    where it is called changes nothing, and neither does calling it twice:
    3.13 calls it in both places, and there the `getiter` at the call is
    made a copy of the generator, which leaves the one at the loop.

    :param func_ir: The function, changed in place.
    :type func_ir: ir.FunctionIR
    :param start: The `getiter`, of a generator expression.
    :type start: ir.Assign
    :return: Whether it was moved or made a copy: it is when the iterator
        reaches an `iternext` or another `getiter` through copies alone,
        each assigned once and read once.
    :rtype: bool
    """
    counts = _read_counts(func_ir)
    copies: list[ir.Assign] = []
    name = start.target.name
    while True:
        if counts.get(name, 0) != 1 or len(func_ir._definitions.get(name, [])) != 1:
            return False
        reader = next(
            stmt for block in func_ir.blocks.values() for stmt in block.body
            if any(var.name == name for var in _read_by(stmt))
        )
        if not (isinstance(reader, ir.Assign) and isinstance(reader.value, ir.Var)):
            break
        copies.append(reader)
        name = reader.target.name

    # the loop has a `getiter` of its own (Python 3.13): this one is a copy
    if isinstance(reader, ir.Assign) and _is_op(reader.value, "getiter"):
        start.value = start.value.value
        func_ir._definitions = build_definitions(func_ir.blocks)
        return True

    if not copies or not (isinstance(reader, ir.Assign) and _is_op(reader.value, "iternext")):
        return False

    # the `getiter` in place of the last copy; it and the other copies removed
    last = copies[-1]
    removed = [start, *copies[:-1]]
    for block in func_ir.blocks.values():
        block.body = [
            ir.Assign(ir.Expr.getiter(start.value.value, last.loc), last.target, last.loc) if stmt is last
            else stmt
            for stmt in block.body
            if not any(stmt is gone for gone in removed)
        ]
    return True


def _fuse_loop(func_ir: ir.FunctionIR) -> bool:
    """Fuse one `for` loop over a generator expression with the generator."""
    for block in list(func_ir.blocks.values()):
        for i, stmt in enumerate(block.body):
            if not (isinstance(stmt, ir.Assign) and _is_op(stmt.value, "getiter")):
                continue

            found = _generator_in(func_ir, stmt.value.value)
            if found is None:
                continue
            loop = _loop_started_at(func_ir, block, i)
            if loop is None:
                # made apart from its loop (Python before 3.15): moved there,
                # or left to the loop's own, to be fused on the next round
                if _moved_to_its_loop(func_ir, stmt):
                    return True
                continue

            _fuse(func_ir, block, stmt, found, loop)
            return True

    return False


def _function_of(
    func_ir: ir.FunctionIR,
    maker: ir.Expr
) -> pytypes.FunctionType:
    """The function a `make_function` makes, as a Python function, to be read and inlined.

    Each cell of its closure holds the variable of the enclosing function it
    stands for, which `_inlined` puts in place of a read of the cell.
    """
    captured = []
    if maker.closure is not None:
        closure = get_definition(func_ir, maker.closure)
        if not _is_op(closure, "build_tuple"):
            raise AssertionError(f"a closure is a tuple of the variables captured, not {closure}")
        captured = closure.items

    cells = tuple(pytypes.CellType(variable) for variable in captured)
    return pytypes.FunctionType(maker.code, func_ir.func_id.func.__globals__, maker.code.co_name, None, cells)


def _inlined(
    func_ir: ir.FunctionIR,
    block: ir.Block,
    i: int,
    function: pytypes.FunctionType
) -> dict[int, ir.Block]:
    """Put the body of `function` in place of its call, the statement `block.body[i]`.

    numba's `inline_closure_call` reads the function it inlines with its
    closure pass, which rejects a generator expression inside it: one inside
    another, or inside a nested function. So the function is read here: by
    numba's frontend, then this module's fusion, then numba's closure pass,
    as the pipeline reads the user's function; and the result is placed by
    `InlineWorker.inline_ir`, which takes a function already read.

    :param func_ir: The function the call is in, changed in place.
    :type func_ir: ir.FunctionIR
    :param block: The block the call is in.
    :type block: ir.Block
    :param i: The index of the call in the block.
    :type i: int
    :param function: The function called, its cells holding the variables
        of `func_ir` it captures (`_function_of`).
    :type function: pytypes.FunctionType
    :return: The blocks added for the function's body, by label.
    :rtype: dict[int, ir.Block]
    """
    callee_ir = compiler.run_frontend(function)
    compile_generator_expressions(callee_ir)
    inline_closurecall.InlineClosureCallPass(callee_ir, cpu.ParallelOptions(False), {}, False).run()

    names = function.__code__.co_freevars
    # the generator's own `yield` is what `_fuse` is here for: no validator
    worker = inline_closurecall.InlineWorker(validator=None)
    _, blocks, _, _ = worker.inline_ir(func_ir, block, i, callee_ir, names)

    # a read of a cell becomes the variable it stands for
    captured = {}
    if function.__closure__ is not None:
        for name, cell in zip(names, function.__closure__, strict=True):
            captured[name] = cell.cell_contents
    for inlined in blocks.values():
        for stmt in inlined.body:
            if (
                isinstance(stmt, ir.Assign) and isinstance(stmt.value, ir.FreeVar)
                and stmt.value.name in captured
            ):
                stmt.value = captured[stmt.value.name]

    func_ir._definitions = build_definitions(func_ir.blocks)
    return blocks


def _remove_function(
    func_ir: ir.FunctionIR,
    maker: ir.Expr
) -> None:
    """Remove a `make_function` whose calls are all inlined, with its closure, its defaults and its code.

    numba would otherwise try to compile the function, or to type it.
    """
    for other in func_ir.blocks.values():
        other.body = [
            stmt for stmt in other.body if not (isinstance(stmt, ir.Assign) and stmt.value is maker)
        ]

    # then the closure and the defaults, where nothing else reads them, and the code
    counts = _read_counts(func_ir)
    unread = {
        operand.name for operand in (maker.closure, maker.defaults)
        if isinstance(operand, ir.Var) and operand.name not in counts
    }
    for other in func_ir.blocks.values():
        other.body = [
            stmt for stmt in other.body
            if not (
                isinstance(stmt, ir.Assign)
                and (
                    stmt.target.name in unread
                    or (isinstance(stmt.value, ir.Const) and stmt.value.value is maker.code)
                )
            )
        ]


def _call_in_full(
    func_ir: ir.FunctionIR,
    maker: ir.Expr,
    call: ir.Expr
) -> ir.Expr | None:
    """The call of a nested function with every parameter given by position.

    The function's default values are variables of the enclosing function,
    so a parameter the call leaves out is given the variable that holds its
    default. That is the default's value only if the variable is assigned
    once: Python reads a default when the function is defined, not when it
    is called.

    :return: The call, or None where it cannot be written this way (`*args`
        on either side, a parameter left without a value, a default held in
        a variable assigned more than once), which is left to numba.
    :rtype: ir.Expr | None
    """
    code = maker.code
    if (call.vararg is not None or call.varkwarg is not None or code.co_kwonlyargcount
            or code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)):
        return None

    defaults = []
    if maker.defaults is not None:
        made = guard(get_definition, func_ir, maker.defaults)
        if not _is_op(made, "build_tuple"):
            return None
        defaults = made.items

    names = code.co_varnames[:code.co_argcount]
    keywords = dict(call.kws)
    arguments = list(call.args)
    first_default = len(names) - len(defaults)

    # each parameter past those given by position: by keyword, else its default
    for index in range(len(arguments), len(names)):
        name = names[index]
        if name in keywords:
            arguments.append(keywords[name])
            del keywords[name]
        elif index >= first_default:
            default = defaults[index - first_default]
            if len(func_ir._definitions.get(default.name, [])) != 1:
                return None
            arguments.append(default)
        else:
            return None

    if keywords or len(arguments) != len(names):
        return None
    return ir.Expr.call(call.func, arguments, (), call.loc)


def _inline_function_holding_one(func_ir: ir.FunctionIR) -> bool:
    """Inline one call of a nested function that has a generator expression in it.

    numba inlines a nested function where it is called, and would reject this
    one for the generator expression.
    """
    for block in list(func_ir.blocks.values()):
        for i, stmt in enumerate(block.body):
            if not (isinstance(stmt, ir.Assign) and _is_op(stmt.value, "call")):
                continue

            maker = guard(get_definition, func_ir, stmt.value.func)
            if not _is_function_holding_one(maker):
                continue
            call = _call_in_full(func_ir, maker, stmt.value)
            if call is None:
                continue

            block.body[i] = ir.Assign(call, stmt.target, stmt.loc)
            _inlined(func_ir, block, i, _function_of(func_ir, maker))
            return True

    return False


def _remove_unread_functions(func_ir: ir.FunctionIR) -> None:
    """Remove the nested functions `_inline_function_holding_one` has left with no call."""
    counts = _read_counts(func_ir)
    makers = [
        stmt.value for block in func_ir.blocks.values() for stmt in block.body
        if isinstance(stmt, ir.Assign) and _is_function_holding_one(stmt.value)
        and stmt.target.name not in counts
    ]
    for maker in makers:
        _remove_function(func_ir, maker)


def _fuse(
    func_ir: ir.FunctionIR,
    block: ir.Block,
    start: ir.Assign,
    generator: tuple[ir.Expr, ir.Expr, list[str]],
    loop: tuple[int, ir.Var, list, int, int]
) -> None:
    call, maker, chain = generator
    head, item, kept, loop_body, loop_exit = loop
    loc = start.loc
    target = start.value.value

    # the generator is made where the loop starts, not where it was written:
    # take its call, and the names it was passed through, out of where they are
    names = set(chain)
    for other in func_ir.blocks.values():
        other.body = [
            stmt for stmt in other.body
            if not (isinstance(stmt, ir.Assign) and stmt.target.name in names)
        ]

    # and call it in place of the `getiter`. What follows the call is the way
    # out of the loop, which is where the generator's return then goes
    i = block.body.index(start)
    block.body = block.body[:i] + [ir.Assign(call, target, loc), ir.Jump(loop_exit, loc)]
    func_ir._definitions = build_definitions(func_ir.blocks)
    generator_blocks = _inlined(func_ir, block, i, _function_of(func_ir, maker))

    # the yield hands its value to the loop's body, and what follows the
    # yield is where the body's jumps back to the loop's head now go
    yields = [
        (label, j) for label, generator_block in generator_blocks.items()
        for j, stmt in enumerate(generator_block.body)
        if isinstance(stmt, ir.Assign) and isinstance(stmt.value, ir.Yield)
    ]
    if len(yields) != 1:
        raise AssertionError(f"a generator expression yields in one place, and this one in {len(yields)}")

    label, j = yields[0]
    yielding = func_ir.blocks[label]
    resume = next_label()
    func_ir.blocks[resume] = ir.Block(yielding.scope, yielding.loc)
    func_ir.blocks[resume].body = yielding.body[j + 1:]
    value = yielding.body[j].value.value
    yielding.body = yielding.body[:j] + [ir.Assign(value, item, loc)] + kept + [ir.Jump(loop_body, loc)]

    # the loop's head removed, and every jump to it sent to `resume`
    del func_ir.blocks[head]
    for other in func_ir.blocks.values():
        jump = other.terminator
        if isinstance(jump, ir.Jump) and jump.target == head:
            other.body[-1] = ir.Jump(resume, jump.loc)
        elif isinstance(jump, ir.Branch) and head in (jump.truebr, jump.falsebr):
            other.body[-1] = ir.Branch(
                jump.cond, resume if jump.truebr == head else jump.truebr,
                resume if jump.falsebr == head else jump.falsebr, jump.loc
            )

    _remove_function(func_ir, maker)


_INLINED_BY_PYTHON = (builtins.any, builtins.all, builtins.tuple, builtins.list, builtins.set)


def _is_call_of_bool(
    func_ir: ir.FunctionIR,
    value: Any
) -> bool:
    if not (_is_op(value, "call") and len(value.args) == 1):
        return False

    callee = guard(get_definition, func_ir, value.func)
    return isinstance(callee, (ir.Global, ir.FreeVar)) and callee.value is bool


def _keep_the_calls(func_ir: ir.FunctionIR) -> bool:
    """Where Python 3.14+ compiled `any(<genexpr>)` both ways, keep the call.

    The test is `any is <the builtin any>`, between two globals whose values
    numba has; where they are the same object the two branches compute the
    same value, and the branch with the call is taken unconditionally. The
    other, which numba mistranslates, becomes unreachable and is removed.
    """
    changed = False
    for block in func_ir.blocks.values():
        branch = block.terminator
        if not isinstance(branch, ir.Branch):
            continue

        # the test, out of a call of `bool` if it is in one
        test = guard(get_definition, func_ir, branch.cond)
        if _is_call_of_bool(func_ir, test):
            test = guard(get_definition, func_ir, test.args[0])
        if not (_is_op(test, "binop") and test.fn is operator.is_):
            continue

        left = guard(get_definition, func_ir, test.lhs)
        right = guard(get_definition, func_ir, test.rhs)
        if not (isinstance(left, (ir.Global, ir.FreeVar)) and isinstance(right, (ir.Global, ir.FreeVar))):
            continue
        if left.value is right.value and any(left.value is inlined for inlined in _INLINED_BY_PYTHON):
            block.body[-1] = ir.Jump(branch.falsebr, branch.loc)
            changed = True

    # the branch no longer taken, now unreachable
    if changed:
        for label in ir_utils.compute_cfg_from_blocks(func_ir.blocks).dead_nodes():
            del func_ir.blocks[label]

    return changed


def _is_module_attribute(
    func_ir: ir.FunctionIR,
    value: Any
) -> bool:
    if not _is_op(value, "getattr"):
        return False

    module = guard(get_definition, func_ir, value.value)
    return isinstance(module, (ir.Global, ir.FreeVar)) and inspect.ismodule(module.value)


def _remove_unread_temporaries(func_ir: ir.FunctionIR) -> None:
    """Remove temporaries nothing reads whose values have no effect.

    The rewrite leaves behind the consumers it replaced, as globals or as
    attributes of a module (`math.prod`), and the identity test of
    `_keep_the_calls`. numba cannot type `any` or `math.prod` as a value, nor
    an `is` between two functions, so they must go.
    Only compiler temporaries are removed, never a variable the user named.
    """
    while True:
        counts = _read_counts(func_ir)
        removed = False
        for block in func_ir.blocks.values():
            kept = []
            for stmt in block.body:
                if (isinstance(stmt, ir.Assign) and stmt.target.name.startswith("$")
                        and stmt.target.name not in counts):
                    value = stmt.value
                    if (isinstance(value, (ir.Global, ir.FreeVar, ir.Const, ir.Var))
                            or (_is_op(value, "binop") and value.fn is operator.is_)
                            or _is_call_of_bool(func_ir, value)
                            or _is_module_attribute(func_ir, value)):
                        removed = True
                        continue
                kept.append(stmt)
            block.body = kept

        if not removed:
            return


def compile_generator_expressions(func_ir: ir.FunctionIR) -> bool:
    """Replace each generator expression of a function by the loop that consumes it.

    A function with no generator expression is left as it is, after one
    pass over its statements. One the fusion does not reach (used twice, or
    handed to a function that is not one of the consumers) is an error, with
    the forms that compile; numba itself rejects every one.

    :param func_ir: The function, before type inference, changed in place.
    :type func_ir: ir.FunctionIR
    :return: Whether anything was changed.
    :rtype: bool
    :raises numba.core.errors.UnsupportedError: If a generator expression is
        left that no loop can replace, or the fusion itself fails.
    """
    if not _has_one(func_ir):
        return False

    try:
        ir_utils.remove_dels(func_ir.blocks)
        func_ir._definitions = build_definitions(func_ir.blocks)
        if _keep_the_calls(func_ir):
            func_ir._definitions = build_definitions(func_ir.blocks)

        while _inline_function_holding_one(func_ir) or _inline_consumer(func_ir) or _fuse_loop(func_ir):
            func_ir._definitions = build_definitions(func_ir.blocks)

        _remove_unread_temporaries(func_ir)
        _remove_unread_functions(func_ir)
        func_ir._definitions = build_definitions(func_ir.blocks)
    except errors.NumbaError:
        # an error in the user's code, found while its generator was read
        raise
    except Exception as error:
        # a failure of the rewrite itself, which is FRLab's and is said to be
        raise errors.UnsupportedError(
            f"FRLab.njit could not compile a generator expression in {func_ir.func_id.func_qualname} as a "
            f"loop ({type(error).__name__}: {error}). This is a fault in FRLab, not in the function: written "
            f"as a for loop, it compiles.", loc=func_ir.loc) from error

    left = _first_generator_expression(func_ir)
    if left is not None:
        raise errors.UnsupportedError(_UNSUPPORTED, loc=left.loc)
    return True


# ── The length of an iterator, for array comprehensions ─────────────────────
#
# numba turns `np.array([... for x in xs])` into a loop filling an array of
# `length_of_iterator(iter(xs))` items, a function of its own that knows
# ranges, arrays, lists and tuples. The iterators below are added to it with
# `numba.extending.overload`, as a type is added to `len`: numba's function is
# not replaced, and it still computes the lengths it knew.

def _inner_length(
    context: Any,
    builder: Any,
    iterator_type: Any,
    iterator: Any
) -> Any:
    """The length of an iterator held inside another, by `length_of_iterator`, numba's or the overload below."""
    function_type = context.typing_context.resolve_value_type(inline_closurecall.length_of_iterator)
    inner_signature = function_type.get_call_type(context.typing_context, (iterator_type,), {})
    length = context.get_function(function_type, inner_signature)(builder, (iterator,))
    return context.cast(builder, length, inner_signature.return_type, types.intp)


@intrinsic
def _length(typingctx, val):
    """The number of items `val` has left: `reg.run(n)`, a register's own iterator, `enumerate` or `zip`."""
    if isinstance(val, RunType):
        def codegen(context, builder, sig, args):
            iterator = cgutils.create_struct_proxy(sig.args[0])(context, builder, value=args[0])
            with builder.if_then(iterator.forever, likely=False):
                context.call_conv.return_user_exc(
                    builder, ValueError,
                    ("reg.run() with no count never ends, and an array cannot hold its states: give it a count",)
                )

            remaining = builder.load(iterator.remaining)
            zero = remaining.type(0)
            return builder.select(builder.icmp_signed("<", remaining, zero), zero, remaining)

        return signature(types.intp, val), codegen

    if isinstance(val, (BitsType, StatesType)):
        def codegen(context, builder, sig, args):
            iterator = cgutils.create_struct_proxy(sig.args[0])(context, builder, value=args[0])
            register_type = sig.args[0].register
            length = context.get_function(len, signature(types.intp, register_type))(
                builder, (iterator.register,)
            )
            return builder.sub(length, builder.load(iterator.index))

        return signature(types.intp, val), codegen

    if isinstance(val, types.EnumerateType):
        def codegen(context, builder, sig, args):
            enumerated = cgutils.create_struct_proxy(sig.args[0])(context, builder, value=args[0])
            return _inner_length(context, builder, sig.args[0].source_type, enumerated.iter)

        return signature(types.intp, val), codegen

    if isinstance(val, types.ZipType):
        def codegen(context, builder, sig, args):
            zipped = cgutils.create_struct_proxy(sig.args[0])(context, builder, value=args[0])
            shortest = None
            for index, source_type in enumerate(sig.args[0].source_types):
                length = _inner_length(context, builder, source_type, getattr(zipped, f"iter{index}"))
                if shortest is None:
                    shortest = length
                else:
                    shortest = builder.select(builder.icmp_signed("<", length, shortest), length, shortest)

            return shortest

        return signature(types.intp, val), codegen

    return None


def _length_of_more(val):
    if isinstance(val, (RunType, BitsType, StatesType, types.EnumerateType, types.ZipType)):
        return lambda val: _length(val)
    return None


if hasattr(inline_closurecall, "length_of_iterator"):
    overload(inline_closurecall.length_of_iterator)(_length_of_more)
else:
    warnings.warn(
        "numba has no length_of_iterator: array comprehensions over reg.run(n) are not "
        "compiled with this numba", errors.NumbaWarning, stacklevel=2
    )


# ── any, all and sum over other iterables ───────────────────────────────────
#
# numba has no `any` or `all`, and its `sum` takes the containers it lists; a
# register, iterable inside numba over its bits, is not one of them.

@overload(sum)
def _sum_of(iterable, start=0):
    if isinstance(iterable, RegisterLikeType):
        return _sum
    return None


@overload(any)
def _any_of(iterable):
    if isinstance(iterable, types.IterableType):
        return _any
    return None


@overload(all)
def _all_of(iterable):
    if isinstance(iterable, types.IterableType):
        return _all
    return None


# ── The pipeline, and njit ───────────────────────────────────────────────────

class _NamedPass(type(FunctionPass)):
    """Names the pass in numba's errors: `add_pass_after` describes a pass by `str` of its class."""

    def __str__(cls) -> str:
        return "compile generator expressions as loops"


@register_pass(mutates_CFG=True, analysis_only=False)
class FuseGeneratorExpressions(FunctionPass, metaclass=_NamedPass):
    """The compiler pass: `compile_generator_expressions` on the function being compiled."""

    _name = "frlab_fuse_generator_expressions"

    def __init__(self) -> None:
        FunctionPass.__init__(self)

    def run_pass(self, state: Any) -> bool:
        return compile_generator_expressions(state.func_ir)


class NumbaPipeline(compiler.Compiler):
    """numba's compiler with one pass added, which compiles generator expressions as loops.

    It is numba's default pipeline (`numba.core.compiler.Compiler`) with
    `FuseGeneratorExpressions` placed before the pass that inlines closures,
    the pass in which numba rejects a generator expression. Name it in a
    call of numba's own decorator, `numba.njit(pipeline_class=NumbaPipeline)`,
    or use `FRLab.njit`, which is that call. In object mode, where numba's
    lowering cannot take the fused loop, the pipeline is numba's unchanged.
    """

    def define_pipelines(self) -> list:
        pipelines = super().define_pipelines()
        if not self.state.flags.force_pyobject:
            for pipeline in pipelines:
                # after `with` blocks are lifted out, and before closures are inlined
                pipeline.add_pass_after(FuseGeneratorExpressions, WithLifting)
                pipeline.finalize()
        return pipelines


def njit(
    *args: Any,
    **kwargs: Any
) -> Any:
    """`numba.njit` with one more compiler pass, which compiles generator expressions as loops.

    This is numba's decorator, called with `pipeline_class=NumbaPipeline`:
    it takes numba's arguments (a function, signatures, `cache`, `parallel`,
    `nogil`, ...), sets none of them, and returns numba's dispatcher, so
    numba's documentation and its error messages apply to the function as
    they stand. A function it compiles calls, and is called by, functions
    compiled with `numba.njit`.

    What it adds is that `sum(f.eval(r) for r in reg.run(n))` compiles, to
    the loop that adds up the values: a generator expression handed to `sum`,
    `any`, `all`, `min`, `max`, `list`, `set`, `dict`, `sorted`, `next` or
    `math.prod`, or looped over by `for`. numba itself rejects every
    generator expression. FRLab's objects do not need this decorator: a
    register, a Boolean function or an ANF passes into a `numba.njit`
    function as well, where loops and list comprehensions over them compile.

    :param args: numba's positional arguments: the function, when used as a
        bare decorator, or its signatures.
    :type args: Any
    :param kwargs: numba's options. A `pipeline_class` given here is used in
        place of `NumbaPipeline`; subclass `NumbaPipeline` to keep the pass.
    :type kwargs: Any
    :return: What `numba.njit` returns: the compiled function's dispatcher,
        or a decorator.
    :rtype: Any
    """
    if "pipeline_class" not in kwargs:
        kwargs["pipeline_class"] = NumbaPipeline
    return numba.njit(*args, **kwargs)
