"""A numba type for `FeedbackRegister`, so that a `@numba.njit` function can clock one.

`FeedbackRegister.py` registers its class here when it is imported. From then
on a plain `numba.njit` function takes a register whose feedback function is
compiled, and uses it as Python does:

.. code-block:: python

    @numba.njit
    def ones_in_cell_0(reg, clocks):
        total = 0
        for r in reg.run(clocks):
            total += r[0]
        return total

Inside numba a register supports `clock()`, `run()` and `run(n)` (in a `for`
loop), `reg[i]` and `reg[i] = v` for an integer `i`, `for bit in reg`,
`len(reg)` and `reg.size`, `reset()`, `set_state(state)` from an integer or an array or list
of bits, `period(compiled, safe, limit)` with Python's defaults and results,
and `int(reg)`; a state that `run` yields supports the same, and cannot leave
the function. A Boolean function takes either in place of the state,
`f.eval(r)`, as does its compiled form, `f(r)` (`NumbaTypes`). When the
function returns, the Python register holds the state the numba code left it
in, as if Python had made the same calls. Comprehensions and generator
expressions over a register compile to these loops (`NumbaComprehensions`).

**A bit is an integer.** `reg[i]`, and each bit `for bit in reg` yields, is
an `int64`, as it is a Python `int` in Python, and not the `uint8` the state
is stored as: sums of bits do not wrap at 256, and `reg[0] - reg[1]` is -1
for cells 0 and 1, where numba's difference of two `uint8` values is
2**64 - 1. Iterating reads each cell as the loop reaches it; Python's
iterates the state as it was when the loop began, which differs only for a
loop that changes the register it iterates. Iterating a batch yields each
state as a `uint8` array, a copy, as `reg[j]` is.

**A batch.** A register holding a batch of states (`Sliced.SlicedStates`)
is a type of its own in numba, with the calls Python makes on one:
`clock()` and `run` clock every state, `reg[j, i]` and `reg[j, i] = v` are
bit `i` of state `j`, `reg[j]` is a copy of state `j` and `reg[j] = bits`
sets it, `len(reg)` is the number of states and `reg.size` the number of
bits in each. Its states stay bit-sliced throughout, and a clock is one call
of the bit-sliced kernel per group of `64 * words` states, as in Python, so
a numba loop clocks a batch without Python's cost per clock, about 300 ns,
which is most of the cost of a clock of a small batch. A function that may
be passed either kind is compiled once for each.

**How the state is held.** A register whose update has a packed form
(`Packed`), cell i at bit i mod 64 of word i // 64, holds its state that
way inside numba when its packed kernel clocks faster than its byte kernel,
which `CompiledUpdate.clocks_packed` times once; otherwise it holds bytes, as
in Python. Both compute the same states. Held packed, the state is packed as
the register is passed in, into two buffers of words allocated beside the
flag below, and unpacked back into the Python register's bytes on return if
numba clocked or wrote it, with the state before the last clock in
`_prev_state`, as Python's clock leaves it; both are code emitted into those
steps, so passing a register in costs the same either way. In the benchmarks
a clock packed cost 1.06 ns on `fibonacci_32` and `tfunction_32`, against 2.8
and 11.4 ns on bytes.

**How a clock is made.** A register clocks by writing the successor of its
state into its spare buffer and swapping the two, which costs nothing beyond
the kernel call. Numba cannot change the attributes of the Python object it
was given, so inside numba the register holds both arrays and a flag saying
which of them is current: a clock writes into the other one and flips the
flag. When the numba function returns to Python, if the flag is set, the
Python register's `_state` and `_prev_state` references are swapped to match
(numba's `reflect` step, which runs as a function's arguments are released)
and the flag cleared. A clock in numba therefore costs what calling the
compiled update by hand on two buffers costs; copying the successor back into
one array instead measured two to three times slower on small registers. A
batch's flag has a second bit, set by any clock or write: on return its
states are told that their blocks changed, so that Python reads the matrix
afresh.

**What `run` yields.** Numba counts references to the arrays a register
holds, and passing the register out of the iterator on every clock would
count them on every clock: about 20 ns each, more than a whole clock of a
small register. The loop variable of `run` is therefore a view of the
register: the same calls on the same memory, holding plain pointers that are
not counted. The iterator holds the register itself, and with it the memory
the view points into, until the loop ends.

**What is checked.** Passing in a register checks, in Python, that its
feedback function is compiled and that both its arrays are contiguous
arrays of the shape the update was compiled for (for a batch, also that
the update has a bit-sliced kernel, which only the llvm backend makes); the
kernel calls inside need no further check. Indices are checked against the
register's size and, for a batch, its number of states, and may be negative
as in Python.

Returning the register to Python returns the object that was passed in.

**Limits.** The register cannot be used in a numba generator function, which
raises when it compiles: a
generator outlives the call that creates it, and the swap above would be made
before the generator had clocked. (A generator that only passes the register
on to another function is not caught.) A register passed twice to one call
would be two registers: held as bytes, sharing memory, each with its own
flag; held packed, two copies, and the Python register is left with the state
of the one handed back last. Numba's integers have 64 bits, so `int(reg)`
raises OverflowError on a register of more than 63 bits. `reset()` and
`set_state` cannot change whether a register holds one state or a batch, or
how many states a batch holds, which Python can: they raise ValueError, and
the change is made in Python. `copy()` and `str(reg)` are not available
inside numba.
"""
import operator
from typing import Any

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.core.compiler import Flags
from numba.core.errors import TypingError, UnsupportedError
from numba.core.imputils import RefType, impl_ret_borrowed, iternext_impl
from numba.core.pythonapi import reflect
from numba.core.typing.templates import (
    AbstractTemplate,
    AttributeTemplate,
    bound_function,
    infer_getattr,
    infer_global,
    signature,
)
from numba.core.utils import pysignature
from numba.extending import (
    NativeValue,
    box,
    intrinsic,
    lower_builtin,
    lower_getattr,
    models,
    register_model,
    typeof_impl,
    unbox,
)

from FRLab.Compilation import Drivers
from FRLab.Compilation.Drivers import emit_kernel_call
from FRLab.Compilation.Sliced import SlicedStates, pack_group

_STATE = types.Array(types.uint8, 1, "C")
_WORDS = types.Array(types.uint64, 1, "C")
_BLOCKS = types.Array(types.uint64, 3, "C")
_MATRIX = types.Array(types.uint8, 2, "C")
# what `period()` returns: `(period, preperiod)`, or None if the search gave up
_PERIOD = types.Optional(types.UniTuple(types.int64, 2))
_BYTE = ir.IntType(8)
_WORD = ir.IntType(64)

# The bits of a register's flag: whether its spare buffer holds the current
# state, whether (for a batch, or a packed state) its state was written in
# numba, and whether (for a packed state) it was clocked.
_SWAPPED = 1
_WRITTEN = 2
_CLOCKED = 4

# How a register holds its state inside numba: a byte per cell, as in Python;
# the packed layout of its update, cell i at bit i mod 64 of word i // 64,
# when its family gives one (`Packed`); or, for a batch, bit-sliced.
BYTES = "bytes"
PACKED = "packed"
SLICED = "sliced"
# The arrays of the Python register a register holds in numba: a packed
# state's words live in an allocation of numba's own (`_unbox_register`).
_BUFFERS = {BYTES: _STATE, PACKED: _STATE, SLICED: _BLOCKS}
_SEEDS = {BYTES: _STATE, PACKED: _STATE, SLICED: _MATRIX}
_NAMES = {BYTES: "FeedbackRegister", PACKED: "FeedbackRegister(packed)", SLICED: "FeedbackRegister(batch)"}

# ── The types and what they hold ────────────────────────────────────────────

class RegisterLikeType(types.IterableType):
    """What a register and a view of one have in common: everything numba code can call.

    It is iterable, as in Python: over the bits of one state, or the states
    of a batch.

    :ivar layout: How the state is held: `BYTES`, `PACKED` or, for a batch, `SLICED`.
    :vartype layout: str
    """

    def __init__(self,
        layout: str,
        name: str
    ) -> None:
        self.layout = layout
        super().__init__(name=name)

    @property
    def batch(self) -> bool:
        """Whether the register holds a batch of states."""
        return self.layout == SLICED

    @property
    def iterator_type(self) -> types.SimpleIteratorType:
        return StatesType(self) if self.batch else BitsType(self)


class RegisterType(RegisterLikeType):
    """The numba type of a `FeedbackRegister` passed in from Python."""

    def __init__(self, layout: str) -> None:
        super().__init__(layout, _NAMES[layout])


class RegisterViewType(RegisterLikeType):
    """A register as `run` yields it: the same memory, held without reference counts."""

    def __init__(self, layout: str) -> None:
        name = _NAMES[layout]
        super().__init__(layout, f"{name[:-1]}, view)" if name.endswith(")") else f"{name}(view)")


class RunType(types.SimpleIteratorType):
    """The iterator `reg.run(...)` returns, for a register or a view of one."""

    def __init__(self, register: RegisterLikeType) -> None:
        self.register = register
        super().__init__(f"FeedbackRegister.run({register})", _view_type(register.layout))


class BitsType(types.SimpleIteratorType):
    """The iterator over a register of one state: its bits, each what `reg[i]` is."""

    def __init__(self, register: RegisterLikeType) -> None:
        self.register = register
        super().__init__(f"iter({register})", types.int64)


class StatesType(types.SimpleIteratorType):
    """The iterator over a batch: its states, each the copy `reg[j]` is."""

    def __init__(self, register: RegisterLikeType) -> None:
        self.register = register
        super().__init__(f"iter({register})", types.Array(types.uint8, 1, "C"))


_REGISTERS = {layout: RegisterType(layout) for layout in (BYTES, PACKED, SLICED)}
_VIEWS = {layout: RegisterViewType(layout) for layout in (BYTES, PACKED, SLICED)}


def _view_type(layout: str) -> RegisterViewType:
    return _VIEWS[layout]


# A view is what the calls work on: the two buffers, the flag saying which of
# them holds the current state, the compiled update's address and size, and
# the seed `reset` returns to, as bytes: one state, or a batch's states one
# per row, `seed_rows` of them. A packed state is `words` words, and its
# update the packed kernel. A batch's buffers are its blocks, `groups` groups
# of `size` blocks of `words` words, holding `rows` states; its update is the
# bit-sliced kernel, which clocks one group a call. A register of one state
# also carries the period searches of its update's packed form, which
# `period()` runs on as Python's does, and the words of a state in that form:
# each 0 when the update has no packed form.
_VIEW_FIELDS = {
    BYTES: ["words", "period_safe", "period_unsafe"],
    PACKED: ["words", "period_safe", "period_unsafe"],
    SLICED: ["words", "groups", "rows"]
}


@register_model(RegisterViewType)
class _ViewModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        cell = types.uint8 if fe_type.layout == BYTES else types.uint64
        members = [
            ("state", types.CPointer(cell)),
            ("prev_state", types.CPointer(cell)),
            ("swapped", types.CPointer(types.uint8)),
            ("address", types.intp),
            ("size", types.intp),
            ("seed", types.CPointer(types.uint8)),
            ("seed_rows", types.intp),
        ]
        members += [(field, types.intp) for field in _VIEW_FIELDS[fe_type.layout]]
        super().__init__(dmm, fe_type, members)


# A register is a view, together with the references that keep its memory
# alive (the arrays, the seed and the flag's allocation) and the Python object
# that the swap is made on when the call returns. Held packed, the arrays are
# the Python register's bytes, which the state is unpacked into on return, and
# the two buffers of words follow the flag in its allocation.
@register_model(RegisterType)
class _RegisterModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        buffer = _BUFFERS[fe_type.layout]
        super().__init__(dmm, fe_type, [
            ("view", _view_type(fe_type.layout)),
            ("state", buffer),
            ("prev_state", buffer),
            ("seed", _SEEDS[fe_type.layout]),
            ("swapped", types.MemInfoPointer(types.uint8)),
            ("parent", types.pyobject),
        ])


# The iterator's counters live on the stack of the function looping, as those
# of numba's own `range` do.
@register_model(RunType)
class _RunModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [
            ("register", fe_type.register),
            ("remaining", types.EphemeralPointer(types.int64)),
            ("started", types.EphemeralPointer(types.int8)),
            ("forever", types.boolean),
        ])


@register_model(BitsType)
@register_model(StatesType)
class _CellsModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [
            ("register", fe_type.register),
            ("index", types.EphemeralPointer(types.intp)),
        ])


def register_numba_type(register_class: type) -> None:
    """Give `register_class`, `FeedbackRegister`, its numba type.

    Called from `FeedbackRegister.py`: this package is built beneath the
    registers, and cannot import the class itself. The type depends on what
    the register holds, one state or a batch, and so is chosen on every call.

    :param register_class: The class whose instances numba should accept.
    :type register_class: type
    """
    typeof_impl.register(register_class)(_typeof_register)


def _typeof_register(
    register: Any,
    context: object
) -> RegisterType:
    if type(register._state) is SlicedStates:
        return _REGISTERS[SLICED]

    # an update whose family gives a packed form clocks on it, where that is faster
    compiled = getattr(register.fn, "_compiled", None)
    if compiled is not None and compiled.clocks_packed:
        return _REGISTERS[PACKED]
    return _REGISTERS[BYTES]


# ── Passing a register in, and its state back out ───────────────────────────

def _parts(register: Any) -> tuple:
    """Check that a register can be clocked in numba, and give what numba holds of it.

    For one state: the two arrays, the seed, the update's address and its
    size, then the words of a packed state and the packed period searches
    (`_VIEW_FIELDS`); held packed, the packed kernel's address in place of
    the update's, the state being packed as numba takes it in. For a batch:
    the two arrays of blocks, the seed, the bit-sliced kernel's address, the
    size, and the words per block, the number of groups and the number of
    states.
    """
    compiled = getattr(register.fn, "_compiled", None)
    if compiled is None:
        raise ValueError(
            "Register Feedback Function is not compiled! "
            "Compile the function before passing the register into numba"
        )

    # a buffered run has the state in its buffer: numba holds the register's own arrays
    if register._buffered is not None: register._leave_buffer()

    state, prev_state = register._state, register._prev_state
    if type(state) is SlicedStates:
        return _batch_parts(
            state, prev_state, compiled, _seed_matrix(register._seed, compiled.size)
        )

    for array in (state, prev_state):
        if not (isinstance(array, np.ndarray) and array.dtype == np.uint8 and array.ndim == 1
                and array.flags.c_contiguous and array.shape[0] == compiled.size):
            raise ValueError(
                "the register's state is not a contiguous uint8 array "
                "of the size its update was compiled for"
            )

    seed = _seed_state(register._seed)

    # timing the layouts compiles the packed form, if the update has one
    clocks_packed = compiled.clocks_packed
    packed = compiled.packed
    periods = (0, 0, 0) if packed is None else (
        packed.program.words, packed._period_safe, packed._period_unsafe
    )
    address = packed.step_address if clocks_packed else compiled._address
    return state, prev_state, seed, address, compiled.size, *periods


def _seed_state(seed: Any) -> np.ndarray:
    """The seed of a register of one state, as numba holds it: its bytes, or none if it is a batch."""
    if isinstance(seed, np.ndarray) and seed.ndim == 1:
        return np.ascontiguousarray(seed, dtype=np.uint8)
    # resetting to a batch makes the register hold one, which is done in Python
    return np.empty(0, np.uint8)


def _seed_matrix(
    seed: Any,
    size: int
) -> np.ndarray:
    """The seed of a register holding a batch, as numba holds it: one state per row, or none if it is one state."""
    if isinstance(seed, SlicedStates):
        seed = seed.matrix()
    if isinstance(seed, np.ndarray) and seed.ndim == 2:
        return np.ascontiguousarray(seed, dtype=np.uint8)
    return np.empty((0, size), np.uint8)


def _batch_parts(
    state: SlicedStates,
    prev_state: Any,
    compiled: Any,
    seed: np.ndarray
) -> tuple:
    """`_parts` for a register holding a batch."""
    address = compiled._sliced_kernel_for(state)
    if not address:
        raise ValueError(
            "the register's update has no bit-sliced kernel for its batch: "
            "a batch register is clocked in numba only when compiled with the llvm backend"
        )

    groups, size, words = state.blocks.shape
    for blocks in (state.blocks, getattr(prev_state, "blocks", None)):
        if not (isinstance(blocks, np.ndarray) and blocks.dtype == np.uint64 and blocks.flags.c_contiguous
                and blocks.shape == (groups, compiled.size, words)):
            raise ValueError("the register's states are not blocks of the shape its update was compiled for")

    return state.blocks, prev_state.blocks, seed, address, size, words, groups, state.rows


@unbox(RegisterType)
def _unbox_register(typ, obj, c):
    builder = c.builder
    register = cgutils.create_struct_proxy(typ)(c.context, builder)
    view = cgutils.create_struct_proxy(_view_type(typ.layout))(c.context, builder)
    buffer = _BUFFERS[typ.layout]
    failed = cgutils.alloca_once_value(builder, cgutils.true_bit)

    parts_function = c.pyapi.unserialize(c.pyapi.serialize_object(_parts))
    parts = c.pyapi.call_function_objargs(parts_function, [obj])
    with cgutils.if_likely(builder, cgutils.is_not_null(builder, parts)):
        # the tuple's items are borrowed; the arrays are kept alive by the
        # references numba takes when it unboxes them
        register.state = c.unbox(buffer, c.pyapi.tuple_getitem(parts, 0)).value
        register.prev_state = c.unbox(buffer, c.pyapi.tuple_getitem(parts, 1)).value
        register.seed = c.unbox(_SEEDS[typ.layout], c.pyapi.tuple_getitem(parts, 2)).value
        fields = ["address", "size"] + _VIEW_FIELDS[typ.layout]
        for position, field in enumerate(fields, start=3):
            setattr(view, field, c.unbox(types.intp, c.pyapi.tuple_getitem(parts, position)).value)
        c.pyapi.decref(parts)

        state_bytes = c.context.make_array(buffer)(c.context, builder, value=register.state).data
        if typ.layout != PACKED:
            view.state = state_bytes
            view.prev_state = c.context.make_array(buffer)(c.context, builder, value=register.prev_state).data

        seed = c.context.make_array(_SEEDS[typ.layout])(c.context, builder, value=register.seed)
        view.seed = seed.data
        view.seed_rows = builder.extract_value(seed.shape, 0)

        # the flag is allocated, not on the stack, so that no copy of the view
        # can outlive it while the register is alive; a packed state's two
        # buffers of words follow it, eight bytes on, so that they are aligned
        length = c.context.get_constant(types.intp, 1)
        if typ.layout == PACKED:
            buffers_bytes = builder.mul(view.words, c.context.get_constant(types.intp, 16))
            length = builder.add(c.context.get_constant(types.intp, 8), buffers_bytes)

        flag = c.context.nrt.meminfo_alloc_unchecked(builder, length)
        register.swapped = flag
        with builder.if_else(cgutils.is_null(builder, flag)) as (no_memory, allocated):
            with no_memory:
                c.pyapi.err_set_string("PyExc_MemoryError", "no memory for the register's flag")
            with allocated:
                data = builder.bitcast(c.context.nrt.meminfo_data(builder, flag), _BYTE.as_pointer())
                view.swapped = data
                builder.store(ir.Constant(_BYTE, 0), view.swapped)

                # the two buffers of words after the flag, the state packed into the first
                if typ.layout == PACKED:
                    words = builder.gep(data, [c.context.get_constant(types.intp, 8)])
                    cgutils.memset(builder, words, buffers_bytes, 0)
                    view.state = builder.bitcast(words, _WORD.as_pointer())
                    view.prev_state = builder.gep(view.state, [view.words])
                    _emit_pack(builder, state_bytes, view.state, view.size)

                builder.store(cgutils.false_bit, failed)

    register.view = view._getvalue()
    register.parent = obj
    return NativeValue(register._getvalue(), is_error=builder.load(failed))


def _emit_pack(
    builder: ir.IRBuilder,
    cells: ir.Value,
    words: ir.Value,
    size: ir.Value
) -> None:
    """Pack `size` cells, a byte each, into zeroed words: cell i to bit i mod 64 of word i // 64."""
    with cgutils.for_range(builder, size) as loop:
        bit = builder.zext(
            builder.and_(builder.load(builder.gep(cells, [loop.index])), ir.Constant(_BYTE, 1)), _WORD
        )
        word = builder.gep(words, [builder.lshr(loop.index, ir.Constant(loop.index.type, 6))])
        shift = builder.zext(builder.and_(loop.index, ir.Constant(loop.index.type, 63)), _WORD)
        builder.store(builder.or_(builder.load(word), builder.shl(bit, shift)), word)


def _emit_unpack(
    builder: ir.IRBuilder,
    words: ir.Value,
    cells: ir.Value,
    size: ir.Value
) -> None:
    """The inverse of `_emit_pack`: bit i mod 64 of word i // 64 into the byte of cell i."""
    with cgutils.for_range(builder, size) as loop:
        word = builder.load(builder.gep(words, [builder.lshr(loop.index, ir.Constant(loop.index.type, 6))]))
        shift = builder.zext(builder.and_(loop.index, ir.Constant(loop.index.type, 63)), _WORD)
        bit = builder.and_(builder.lshr(word, shift), ir.Constant(_WORD, 1))
        builder.store(builder.trunc(bit, _BYTE), builder.gep(cells, [loop.index]))


@box(RegisterType)
def _box_register(typ, value, c):
    # returning the register returns the object passed in, which the swap
    # below brings up to date as the call returns
    parent = cgutils.create_struct_proxy(typ)(c.context, c.builder, value=value).parent
    c.pyapi.incref(parent)
    return parent


def _flag_set(
    builder: ir.IRBuilder,
    flag: ir.Value,
    bit: int
) -> ir.Value:
    return builder.icmp_unsigned("!=", builder.and_(flag, ir.Constant(_BYTE, bit)), ir.Constant(_BYTE, 0))


@reflect(RegisterType)
def _reflect_register(typ, value, c):
    builder = c.builder
    register = cgutils.create_struct_proxy(typ)(c.context, builder, value=value)
    view = cgutils.create_struct_proxy(_view_type(typ.layout))(c.context, builder, value=register.view)
    flag = builder.load(view.swapped)

    if typ.layout == PACKED:
        # the Python register holds bytes: the state is unpacked back into
        # them, and after a clock the state before it into `_prev_state`, where
        # a clock in Python leaves it
        with builder.if_then(_flag_set(builder, flag, _WRITTEN)):
            current, before, _ = _buffers(builder, view)
            state_bytes = c.context.make_array(_STATE)(c.context, builder, value=register.state).data
            _emit_unpack(builder, current, state_bytes, view.size)
            with builder.if_then(_flag_set(builder, flag, _CLOCKED)):
                prev_bytes = c.context.make_array(_STATE)(c.context, builder, value=register.prev_state).data
                _emit_unpack(builder, before, prev_bytes, view.size)

        builder.store(ir.Constant(_BYTE, 0), view.swapped)
        return

    # the buffers were swapped an odd number of times in numba: swap the Python
    # register's references to match, as its own clock() would have
    with builder.if_then(_flag_set(builder, flag, _SWAPPED)):
        state = c.pyapi.object_getattr_string(register.parent, "_state")
        prev_state = c.pyapi.object_getattr_string(register.parent, "_prev_state")
        c.pyapi.object_setattr_string(register.parent, "_state", prev_state)
        c.pyapi.object_setattr_string(register.parent, "_prev_state", state)
        c.pyapi.decref(state)
        c.pyapi.decref(prev_state)

    if typ.batch:
        # a batch's blocks were written behind its states' backs: the matrices
        # they hold of them are out of date
        with builder.if_then(_flag_set(builder, flag, _WRITTEN)):
            for name in ("_state", "_prev_state"):
                states = c.pyapi.object_getattr_string(register.parent, name)
                c.pyapi.decref(c.pyapi.call_method(states, "changed"))
                c.pyapi.decref(states)

    builder.store(ir.Constant(_BYTE, 0), view.swapped)


# ── Code shared by the calls ────────────────────────────────────────────────

def _view_of(
    context,
    builder,
    typ: RegisterLikeType,
    value: ir.Value
):
    """The view a register or a view value works through, in a function that may use one."""
    if isinstance(getattr(context, "fndesc", None) and context.fndesc.restype, types.Generator):
        # the swap is made when the generator is created, before it clocks
        raise UnsupportedError("a FeedbackRegister cannot be used in a numba generator function")

    if isinstance(typ, RegisterType):
        value = cgutils.create_struct_proxy(typ)(context, builder, value=value).view
    return cgutils.create_struct_proxy(_view_type(typ.layout))(context, builder, value=value)


def _buffers(
    builder: ir.IRBuilder,
    view
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """The current state, the spare buffer, and the flag saying which is which."""
    flag = builder.load(view.swapped)
    swapped = _flag_set(builder, flag, _SWAPPED)
    current = builder.select(swapped, view.prev_state, view.state)
    spare = builder.select(swapped, view.state, view.prev_state)
    return current, spare, flag


def _emit_clock(
    builder: ir.IRBuilder,
    typ: RegisterLikeType,
    view
) -> None:
    """Write the successor into the spare buffer, and make it the current state."""
    current, spare, flag = _buffers(builder, view)
    flag = builder.xor(flag, ir.Constant(_BYTE, _SWAPPED))

    if typ.batch:
        # one call of the bit-sliced kernel per group, each `size * words` words on
        group_words = builder.mul(view.size, view.words)
        with cgutils.for_range(builder, view.groups) as loop:
            offset = builder.mul(loop.index, group_words)
            emit_kernel_call(
                builder, view.address, [builder.gep(current, [offset]), builder.gep(spare, [offset])],
                returns_bit=False
            )

        flag = builder.or_(flag, ir.Constant(_BYTE, _WRITTEN))
    else:
        emit_kernel_call(builder, view.address, [current, spare], returns_bit=False)
        if typ.layout == PACKED:
            flag = builder.or_(flag, ir.Constant(_BYTE, _WRITTEN | _CLOCKED))

    builder.store(flag, view.swapped)


def _emit_index(
    context,
    builder,
    index_type,
    index: ir.Value,
    bound: ir.Value,
    message: str
) -> ir.Value:
    """`index` as an `intp` in `[0, bound)`, counted from the end if negative; raises IndexError otherwise."""
    index = context.cast(builder, index, index_type, types.intp)
    if index_type.signed:
        negative = builder.icmp_signed("<", index, ir.Constant(index.type, 0))
        index = builder.select(negative, builder.add(index, bound), index)

    with cgutils.if_unlikely(builder, builder.icmp_unsigned(">=", index, bound)):
        context.call_conv.return_user_exc(builder, IndexError, (message,))

    return index


def _emit_bit_pointer(
    context,
    builder,
    view,
    index_type,
    index: ir.Value
) -> ir.Value:
    """A pointer to bit `index` of the current state of one register."""
    index = _emit_index(context, builder, index_type, index, view.size, "register index out of range")
    current, _, _ = _buffers(builder, view)
    return builder.gep(current, [index])


def _emit_packed_bit(
    context,
    builder,
    view,
    index_type,
    index: ir.Value
) -> tuple[ir.Value, ir.Value]:
    """The word holding bit `index` of a packed state, and the bit's place in it: word `index // 64`, bit `index mod 64`."""
    index = _emit_index(context, builder, index_type, index, view.size, "register index out of range")
    current, _, _ = _buffers(builder, view)
    word = builder.gep(current, [builder.lshr(index, ir.Constant(index.type, 6))])
    shift = builder.zext(builder.and_(index, ir.Constant(index.type, 63)), _WORD)
    return word, shift


def _emit_lane(
    context,
    builder,
    view,
    index_type,
    index: ir.Value
) -> tuple[ir.Value, ir.Value]:
    """The word holding bit `i` of state `j` of a batch, for `index = (j, i)`, and the bit's place in it.

    State $`j`$ is lane $`r = j \\bmod 64W`$ of group $`g = \\lfloor j / 64W \\rfloor`$,
    and its bit $`i`$ is bit $`r \\bmod 64`$ of word $`\\lfloor r / 64 \\rfloor`$
    of block $`i`$ of that group (`Sliced`).
    """
    row = _emit_index(
        context, builder, index_type[0], builder.extract_value(index, 0), view.rows,
        "batch index out of range"
    )
    bit = _emit_index(
        context, builder, index_type[1], builder.extract_value(index, 1), view.size,
        "register index out of range"
    )

    # `words` is the kernel's, a power of two (`slice_words`), so the division
    # by the lanes of a group is a shift and the remainder a mask
    lanes = builder.mul(view.words, ir.Constant(view.words.type, 64))
    group = builder.lshr(row, builder.cttz(lanes, cgutils.true_bit))
    lane = builder.and_(row, builder.sub(lanes, ir.Constant(lanes.type, 1)))

    block = builder.add(builder.mul(group, view.size), bit)
    word = builder.add(builder.mul(block, view.words), builder.lshr(lane, ir.Constant(lane.type, 6)))
    shift = builder.zext(builder.and_(lane, ir.Constant(lane.type, 63)), _WORD)

    current, _, _ = _buffers(builder, view)
    return builder.gep(current, [word]), shift


def emit_current_state(
    context,
    builder: ir.IRBuilder,
    typ: RegisterLikeType,
    value: ir.Value
) -> tuple:
    """The current state of a register of one state, or a view of one, as a pointer to its bytes or words, and its size."""
    view = _view_of(context, builder, typ, value)
    current, _, _ = _buffers(builder, view)
    return current, view.size


@intrinsic
def batch_view(typingctx, register):
    """The current blocks of a batch register or view, and their shape, for numba code working on them.

    :return: The address of the blocks holding the current states, the bits
        in a state, the words in a block, the number of groups and the
        number of states.
    """
    if not isinstance(register, RegisterLikeType) or not register.batch:
        return None
    signature = types.UniTuple(types.intp, 5)(register)

    def codegen(context, builder, sig, args):
        view = _view_of(context, builder, sig.args[0], args[0])
        current, _, _ = _buffers(builder, view)
        address = builder.ptrtoint(current, view.size.type)
        return context.make_tuple(
            builder, sig.return_type, [address, view.size, view.words, view.groups, view.rows]
        )

    return signature, codegen


def _borrowed_array(
    context,
    builder,
    array_type,
    data: ir.Value,
    shape: list[ir.Value]
) -> ir.Value:
    """An array over memory the register keeps alive: no reference of its own is counted."""
    array = context.make_array(array_type)(context, builder)
    itemsize = context.get_abi_sizeof(context.get_data_type(array_type.dtype))

    # C-contiguous strides, from the last axis back
    strides = []
    stride = context.get_constant(types.intp, itemsize)
    for extent in reversed(shape):
        strides.insert(0, stride)
        stride = builder.mul(stride, extent)

    context.populate_array(
        array, data=builder.bitcast(data, array.data.type), shape=shape, strides=strides,
        itemsize=context.get_constant(types.intp, itemsize), meminfo=None
    )
    return array._getvalue()


@intrinsic
def _seed_of(typingctx, register):
    """The seed `reset` returns to, read-only: one state's bytes, or a batch's states one per row."""
    if not isinstance(register, RegisterLikeType):
        return None
    result = types.Array(types.uint8, 2 if register.batch else 1, "C", readonly=True)

    def codegen(context, builder, sig, args):
        view = _view_of(context, builder, sig.args[0], args[0])
        shape = [view.seed_rows, view.size] if sig.args[0].batch else [view.seed_rows]
        return _borrowed_array(context, builder, sig.return_type, view.seed, shape)

    return result(register), codegen


@intrinsic
def _current_state(typingctx, register):
    """The current state of a register of one state, as an array numba code can write: bytes, or packed words."""
    if not isinstance(register, RegisterLikeType) or register.batch:
        return None
    result = _WORDS if register.layout == PACKED else _STATE

    def codegen(context, builder, sig, args):
        view = _view_of(context, builder, sig.args[0], args[0])
        current, _, _ = _buffers(builder, view)
        length = view.words if sig.args[0].layout == PACKED else view.size
        return _borrowed_array(context, builder, sig.return_type, current, [length])

    return result(register), codegen


@intrinsic
def _current_blocks(typingctx, register):
    """A batch's current blocks, `(groups, size, words)`, as an array numba code can write."""
    if not isinstance(register, RegisterLikeType) or not register.batch:
        return None

    def codegen(context, builder, sig, args):
        view = _view_of(context, builder, sig.args[0], args[0])
        current, _, _ = _buffers(builder, view)
        return _borrowed_array(
            context, builder, sig.return_type, current, [view.groups, view.size, view.words]
        )

    return _BLOCKS(register), codegen


@intrinsic
def _update_of(typingctx, register):
    """The address of the kernel a register clocks with, and the words of its state or block."""
    if not isinstance(register, RegisterLikeType):
        return None

    def codegen(context, builder, sig, args):
        view = _view_of(context, builder, sig.args[0], args[0])
        return context.make_tuple(builder, sig.return_type, [view.address, view.words])

    return types.UniTuple(types.intp, 2)(register), codegen


@intrinsic
def _packed_periods(typingctx, register):
    """The packed period searches of a register of one state, safe and unsafe: 0 when it has none."""
    if not isinstance(register, RegisterLikeType) or register.batch:
        return None

    def codegen(context, builder, sig, args):
        view = _view_of(context, builder, sig.args[0], args[0])
        return context.make_tuple(builder, sig.return_type, [view.period_safe, view.period_unsafe])

    return types.UniTuple(types.intp, 2)(register), codegen


@intrinsic
def _mark_written(typingctx, register):
    """Note that a packed state or a batch's blocks were written, so that Python's are brought up to date on return."""
    if not isinstance(register, RegisterLikeType):
        return None

    def codegen(context, builder, sig, args):
        view = _view_of(context, builder, sig.args[0], args[0])
        builder.store(builder.or_(builder.load(view.swapped), ir.Constant(_BYTE, _WRITTEN)), view.swapped)
        return context.get_dummy_value()

    return types.none(register), codegen


# ── Typing ──────────────────────────────────────────────────────────────────

# The Python signatures of the methods taking arguments, against which numba
# folds keyword arguments and defaults.
def _set_state_stub(state):
    """`FeedbackRegister.set_state`."""


def _period_stub(compiled=True, safe=True, limit=None):
    """`FeedbackRegister.period`."""


def _limit_type(limit) -> bool:
    return isinstance(limit, (types.Integer, types.NoneType, types.Omitted))


def _register_method_typing(register_class: type) -> None:
    """Type the methods and attributes of `register_class`."""

    @infer_getattr
    class _RegisterAttributes(AttributeTemplate):
        key = register_class

        @bound_function("FeedbackRegister.clock")
        def resolve_clock(self, register, args, kws):
            if not args and not kws:
                return signature(types.none)
            return None

        @bound_function("FeedbackRegister.run")
        def resolve_run(self, register, args, kws):
            limit = args[0] if args else kws.get("limit")
            if len(args) + len(kws) > 1 or (kws and "limit" not in kws):
                return None

            if limit is None:
                return signature(RunType(register))
            if _limit_type(limit):
                return signature(RunType(register), limit)
            return None

        @bound_function("FeedbackRegister.reset")
        def resolve_reset(self, register, args, kws):
            if not args and not kws:
                return signature(types.none)
            return None

        @bound_function("FeedbackRegister.set_state")
        def resolve_set_state(self, register, args, kws):
            try:
                state = pysignature(_set_state_stub).bind(*args, **kws).arguments["state"]
            except TypeError:
                return None

            if register.batch:
                # one state per row, as many as the batch holds
                if not (isinstance(state, types.Array) and state.ndim == 2 and _is_bit(state.dtype)):
                    raise TypingError(
                        "a register holding a batch is set in numba from a two-dimensional "
                        f"array, one state per row, not {state}"
                    )
            elif not (isinstance(state, types.Integer) or _is_bits(state)):
                raise TypingError(
                    "a register is set in numba from an integer, or a one-dimensional "
                    f"array or list of bits, not {state}"
                )

            return signature(types.none, state).replace(pysig=pysignature(_set_state_stub))

        @bound_function("FeedbackRegister.period")
        def resolve_period(self, register, args, kws):
            try:
                arguments = pysignature(_period_stub).bind(*args, **kws).arguments
            except TypeError:
                return None

            # an omitted argument still has a place in the signature, as its default
            compiled = arguments.get("compiled", types.Omitted(True))
            safe = arguments.get("safe", types.Omitted(True))
            limit = arguments.get("limit", types.Omitted(None))

            for flag in (compiled, safe):
                if not isinstance(flag, (types.Boolean, types.Omitted)):
                    raise TypingError(f"period's compiled and safe are booleans, not {flag}")
            if not (
                _limit_type(limit)
                or (isinstance(limit, types.Optional) and isinstance(limit.type, types.Integer))
            ):
                raise TypingError(f"period's limit is an integer or None, not {limit}")

            return signature(_PERIOD, compiled, safe, limit).replace(pysig=pysignature(_period_stub))

        def resolve_size(self, register):
            return types.intp


for _class in (RegisterType, RegisterViewType):
    _register_method_typing(_class)


def _is_cell(index) -> bool:
    """Whether `index` is a pair of integers, `(j, i)`: bit `i` of state `j` of a batch."""
    return (isinstance(index, types.BaseTuple) and len(index) == 2
            and all(isinstance(part, types.Integer) for part in index))


def _is_bit(value) -> bool:
    return isinstance(value, (types.Integer, types.Boolean))


def _is_bits(value) -> bool:
    return (
        isinstance(value, (types.Array, types.List)) and getattr(value, "ndim", 1) == 1
        and _is_bit(value.dtype)
    )


@infer_global(operator.getitem)
class _GetItem(AbstractTemplate):
    def generic(self, args, kws):
        if len(args) != 2 or not isinstance(args[0], RegisterLikeType):
            return None

        register, index = args
        if isinstance(index, types.Integer):
            # a bit of one state, or a copy of one state of a batch. A bit is
            # an int64, numba's Python int, as `reg[i]` is an int in Python:
            # typed uint8 it would stay unsigned in arithmetic, and
            # `reg[0] - reg[1]` be 2**64 - 1 here where Python gives -1
            result = types.Array(types.uint8, 1, "C") if register.batch else types.int64
            return signature(result, *args)

        if register.batch and _is_cell(index):
            return signature(types.int64, *args)
        return None


@infer_global(operator.setitem)
class _SetItem(AbstractTemplate):
    def generic(self, args, kws):
        if len(args) != 3 or not isinstance(args[0], RegisterLikeType):
            return None

        register, index, value = args
        if not register.batch and isinstance(index, types.Integer) and _is_bit(value):
            return signature(types.none, *args)
        if register.batch and _is_cell(index) and _is_bit(value):
            return signature(types.none, *args)
        if register.batch and isinstance(index, types.Integer) and _is_bits(value):
            return signature(types.none, *args)
        return None


@infer_global(int)
class _Int(AbstractTemplate):
    def generic(self, args, kws):
        if len(args) != 1 or kws or not isinstance(args[0], RegisterLikeType):
            return None
        if args[0].batch:
            raise TypingError("a register holding a batch has one state per row, and no single integer value")

        # the state as Python's int(reg) reads it, cell i the bit of 2**i, in a
        # numba integer: a register of more than 63 bits raises OverflowError
        return signature(types.int64, *args)


@infer_global(len)
class _Len(AbstractTemplate):
    def generic(self, args, kws):
        if len(args) == 1 and isinstance(args[0], RegisterLikeType):
            return signature(types.intp, *args)
        return None


# ── Lowering ────────────────────────────────────────────────────────────────

@lower_builtin("FeedbackRegister.clock", RegisterLikeType)
def _lower_clock(context, builder, sig, args):
    _emit_clock(builder, sig.args[0], _view_of(context, builder, sig.args[0], args[0]))
    return context.get_dummy_value()


@lower_getattr(RegisterLikeType, "size")
def _lower_size(context, builder, typ, value):
    return _view_of(context, builder, typ, value).size


@lower_builtin(len, RegisterLikeType)
def _lower_len(context, builder, sig, args):
    # as in Python: the bits of one state, or the states of a batch
    view = _view_of(context, builder, sig.args[0], args[0])
    return view.rows if sig.args[0].batch else view.size


def _state_of_batch(register, index):
    state = np.empty(register.size, np.uint8)
    for i in range(register.size):
        state[i] = register[index, i]
    return state


def _set_state_of_batch(register, index, bits):
    if len(bits) != register.size:
        raise ValueError("a state of the batch is set from as many bits as the register's size")
    for i in range(register.size):
        register[index, i] = bits[i]


def _compile_into_caller(context, builder, implementation, sig, args):
    """Compile a numba implementation for `sig`, marked to be inlined, and call it."""
    flags = Flags()
    flags.nrt = True
    flags.forceinline = True
    compiled = context.compile_subroutine(builder, implementation, sig, flags=flags)
    return context.call_internal(builder, compiled.fndesc, sig, args)


@lower_builtin(operator.getitem, RegisterLikeType, types.Integer)
def _lower_getitem(context, builder, sig, args):
    if sig.args[0].batch:
        return _compile_into_caller(context, builder, _state_of_batch, sig, args)

    view = _view_of(context, builder, sig.args[0], args[0])
    if sig.args[0].layout == PACKED:
        word, shift = _emit_packed_bit(context, builder, view, sig.args[1], args[1])
        return builder.and_(builder.lshr(builder.load(word), shift), ir.Constant(_WORD, 1))

    return builder.zext(builder.load(_emit_bit_pointer(context, builder, view, sig.args[1], args[1])), _WORD)


@lower_builtin(operator.getitem, RegisterLikeType, types.BaseTuple)
def _lower_getitem_cell(context, builder, sig, args):
    view = _view_of(context, builder, sig.args[0], args[0])
    word, shift = _emit_lane(context, builder, view, sig.args[1], args[1])
    return builder.and_(builder.lshr(builder.load(word), shift), ir.Constant(_WORD, 1))


@lower_builtin(operator.setitem, RegisterLikeType, types.Integer, types.Any)
def _lower_setitem(context, builder, sig, args):
    if sig.args[0].batch:
        _compile_into_caller(context, builder, _set_state_of_batch, sig, args)
        return context.get_dummy_value()

    view = _view_of(context, builder, sig.args[0], args[0])
    if sig.args[0].layout == PACKED:
        word, shift = _emit_packed_bit(context, builder, view, sig.args[1], args[1])
        _emit_write_bit(context, builder, view, word, shift, args[2], sig.args[2])
        return context.get_dummy_value()

    pointer = _emit_bit_pointer(context, builder, view, sig.args[1], args[1])
    builder.store(context.cast(builder, args[2], sig.args[2], types.uint8), pointer)
    return context.get_dummy_value()


@lower_builtin(operator.setitem, RegisterLikeType, types.BaseTuple, types.Any)
def _lower_setitem_cell(context, builder, sig, args):
    view = _view_of(context, builder, sig.args[0], args[0])
    word, shift = _emit_lane(context, builder, view, sig.args[1], args[1])
    _emit_write_bit(context, builder, view, word, shift, args[2], sig.args[2])
    return context.get_dummy_value()


def _emit_write_bit(
    context,
    builder,
    view,
    word: ir.Value,
    shift: ir.Value,
    value: ir.Value,
    value_type
) -> None:
    """Set bit `shift` of the word at `word` to bit 0 of `value`, as Python's write keeps it, and mark the state written."""
    bit = builder.and_(context.cast(builder, value, value_type, types.uint64), ir.Constant(_WORD, 1))
    cleared = builder.and_(builder.load(word), builder.not_(builder.shl(ir.Constant(_WORD, 1), shift)))
    builder.store(builder.or_(cleared, builder.shl(bit, shift)), word)

    flag = builder.load(view.swapped)
    builder.store(builder.or_(flag, ir.Constant(_BYTE, _WRITTEN)), view.swapped)


@lower_builtin("FeedbackRegister.run", RegisterLikeType)
@lower_builtin("FeedbackRegister.run", RegisterLikeType, types.Any)
def _lower_run(context, builder, sig, args):
    run_type = sig.return_type
    iterator = cgutils.create_struct_proxy(run_type)(context, builder)
    iterator.register = args[0]

    forever = len(sig.args) == 1 or not isinstance(sig.args[1], types.Integer)
    if forever:
        limit = ir.Constant(ir.IntType(64), 0)
    else:
        limit = context.cast(builder, args[1], sig.args[1], types.int64)
    iterator.remaining = cgutils.alloca_once_value(builder, limit)
    iterator.started = cgutils.alloca_once_value(builder, ir.Constant(_BYTE, 0))
    iterator.forever = cgutils.true_bit if forever else cgutils.false_bit

    # the iterator holds the register, and with it the memory the views point into
    return impl_ret_borrowed(context, builder, run_type, iterator._getvalue())


@lower_builtin("iternext", RunType)
@iternext_impl(RefType.UNTRACKED)
def _lower_run_next(context, builder, sig, args, result):
    # As Python's run(): the first state yielded is the register's state when
    # the loop starts, and each later one is clocked first. The register is
    # clocked once for each state yielded, the last time when the loop asks
    # for a state after the last.
    run_type = sig.args[0]
    iterator = cgutils.create_struct_proxy(run_type)(context, builder, value=args[0])
    view = _view_of(context, builder, run_type.register, iterator.register)

    # a clock before every state but the first
    with builder.if_then(builder.icmp_unsigned("!=", builder.load(iterator.started), ir.Constant(_BYTE, 0))):
        _emit_clock(builder, run_type.register, view)
    builder.store(ir.Constant(_BYTE, 1), iterator.started)

    # a state while any remain, or forever
    remaining = builder.load(iterator.remaining)
    valid = builder.or_(iterator.forever, builder.icmp_signed(">", remaining, ir.Constant(remaining.type, 0)))
    result.set_valid(valid)
    with builder.if_then(valid):
        builder.store(builder.sub(remaining, ir.Constant(remaining.type, 1)), iterator.remaining)
        result.yield_(view._getvalue())


# Iterating a register reads `reg[0]`, `reg[1]`, ... as the loop reaches them,
# up to `len(reg)`: the bits of one state, or the states of a batch. (Python
# iterates over the bits as they were when the loop began; the two differ
# only for a loop that changes the register it is iterating over.)

@lower_builtin("getiter", RegisterLikeType)
def _lower_iter(context, builder, sig, args):
    iterator = cgutils.create_struct_proxy(sig.return_type)(context, builder)
    iterator.register = args[0]
    iterator.index = cgutils.alloca_once_value(builder, context.get_constant(types.intp, 0))
    # the iterator holds the register, as `run`'s does
    return impl_ret_borrowed(context, builder, sig.return_type, iterator._getvalue())


def _emit_next_cell(
    context,
    builder,
    sig,
    args,
    result
) -> None:
    iterator_type = sig.args[0]
    register_type = iterator_type.register
    iterator = cgutils.create_struct_proxy(iterator_type)(context, builder, value=args[0])

    index = builder.load(iterator.index)
    length = context.get_function(len, signature(types.intp, register_type))(builder, (iterator.register,))
    valid = builder.icmp_signed("<", index, length)
    result.set_valid(valid)

    with builder.if_then(valid):
        read = context.get_function(
            operator.getitem, signature(iterator_type.yield_type, register_type, types.intp)
        )
        result.yield_(read(builder, (iterator.register, index)))
        builder.store(builder.add(index, context.get_constant(types.intp, 1)), iterator.index)


@lower_builtin("iternext", BitsType)
@iternext_impl(RefType.UNTRACKED)
def _lower_next_bit(context, builder, sig, args, result):
    _emit_next_cell(context, builder, sig, args, result)


@lower_builtin("iternext", StatesType)
@iternext_impl(RefType.NEW)
def _lower_next_state(context, builder, sig, args, result):
    # each state is a new array, which the loop owns
    _emit_next_cell(context, builder, sig, args, result)


# ── The methods written as numba code ───────────────────────────────────────
#
# Each is compiled into the calling function from the calls above, as Python
# would make them.

def _reset(register):
    seed = _seed_of(register)
    if len(seed) != len(register):
        raise ValueError(
            "the register's seed holds another number of states than the register: "
            "resetting it changes what it holds, which is done in Python"
        )

    register.set_state(seed)


def _set_bits(register, bits):
    if len(bits) != register.size:
        raise ValueError("a state is set from as many bits as the register's size")

    state = _current_state(register)
    for i in range(register.size):
        state[i] = bits[i]


def _set_packed_bits(register, bits):
    if len(bits) != register.size:
        raise ValueError("a state is set from as many bits as the register's size")

    # cell i is bit i mod 64 of word i // 64 (`Packed`)
    words = _current_state(register)
    words[:] = 0
    for i in range(register.size):
        words[i >> 6] |= np.uint64(bits[i] & 1) << np.uint64(i & 63)

    _mark_written(register)


@njit
def _integer_state(value, size):
    """A state given as an integer, as Python's set_state reads it, as a word: cell i is bit i of its binary form."""
    if value < 0:
        raise ValueError("the state is outside the register's capacity")

    # (as a uint64: a uint64 meeting a plain integer would be a float in numba)
    bits = np.uint64(value)
    if size < 64 and bits >> np.uint64(size) != 0:
        raise ValueError("the state is outside the register's capacity")
    return bits


def _set_integer(register, value):
    bits = _integer_state(value, register.size)
    state = _current_state(register)
    for i in range(register.size):
        state[i] = np.uint8((bits >> np.uint64(i)) & np.uint64(1)) if i < 64 else np.uint8(0)


def _set_packed_integer(register, value):
    words = _current_state(register)
    words[:] = 0
    words[0] = _integer_state(value, register.size)
    _mark_written(register)


def _set_batch(register, states):
    blocks = _current_blocks(register)
    if states.shape[0] != len(register) or states.shape[1] != register.size:
        raise ValueError(
            "a batch is set from as many states as it holds, one per row, "
            "each of the register's size"
        )

    # into the bit-sliced layout, as Python holds a batch (`Sliced`)
    lanes = 64 * blocks.shape[2]
    for g in range(blocks.shape[0]):
        pack_group(states, g * lanes, min(lanes, len(register) - g * lanes), blocks[g])

    _mark_written(register)


def _int_of(register):
    if register.size > 63:
        raise OverflowError("the state of a register of more than 63 bits does not fit in a numba integer")

    state = _current_state(register)
    value = np.uint64(0)

    # eight cells at a time: with byte j of a word holding cell j, 0 or 1,
    # multiplying by 2**56 + 2**49 + ... + 2**7 (the term 2**(56 - 7j) for
    # byte j) moves cell j to bit 56 + j, and no two other partial products
    # meet or carry into bits 56 to 63, so the top byte is the eight bits
    chunks = register.size >> 3
    for c in range(chunks):
        word = np.uint64(0)
        for j in range(8):
            word |= np.uint64(state[8 * c + j] & 1) << np.uint64(8 * j)
        value |= ((word * np.uint64(0x0102040810204080)) >> np.uint64(56)) << np.uint64(8 * c)

    # the cells left over, one at a time
    for i in range(8 * chunks, register.size):
        value |= np.uint64(state[i] & 1) << np.uint64(i)

    return np.int64(value)


def _int_of_packed(register):
    if register.size > 63:
        raise OverflowError("the state of a register of more than 63 bits does not fit in a numba integer")

    # the state is word 0, cell i at bit i, past its size masked off
    words = _current_state(register)
    return np.int64(words[0] & ((np.uint64(1) << np.uint64(register.size)) - np.uint64(1)))


@njit
def _default_limit(compiled, safe, batch, limit):
    # the limits Python's period() chooses
    if limit is not None:
        if limit < 0:
            raise ValueError("period's limit must not be negative")
        return np.uint64(limit)

    if batch:
        return np.uint64(2**25 if compiled else 2**14)
    if compiled:
        return np.uint64(2**25 if safe else 2**26)
    return np.uint64(2**14 if safe else 2**16)


def _period_of(register, compiled=True, safe=True, limit=None):
    # the searches Python's period() runs, on a copy of the state: on the
    # packed form if the update has one, otherwise on bytes
    searches = _default_limit(compiled, safe, False, limit)
    state = np.empty(register.size, np.uint8)
    for i in range(register.size):
        state[i] = register[i]

    address, words = _update_of(register)
    period_safe, period_unsafe = _packed_periods(register)
    if period_safe != 0:
        result = Drivers.period_packed(
            state, period_safe if safe else period_unsafe, register.size, words, searches, safe
        )
    elif safe:
        result = Drivers.period_safe(state, address, register.size, searches)
    else:
        result = Drivers.period_unsafe(state, address, register.size, searches)

    if result is None:
        return None

    # unpacked, not indexed: numba types an index of an optional tuple but cannot lower it
    period, preperiod = result
    return (np.int64(period), np.int64(preperiod))


def _period_of_batch(register, compiled=True, safe=True, limit=None):
    # the batch's period, on its blocks, as Python's period() finds it
    searches = _default_limit(compiled, safe, True, limit)
    address, words = _update_of(register)
    blocks = _current_blocks(register)

    if safe:
        result = Drivers.period_blocks_safe(blocks, len(register), address, words, register.size, searches)
    else:
        result = Drivers.period_blocks_unsafe(blocks, len(register), address, words, register.size, searches)

    if result is None:
        return None

    # unpacked, not indexed: numba types an index of an optional tuple but cannot lower it
    period, preperiod = result
    return (np.int64(period), np.int64(preperiod))


@lower_builtin("FeedbackRegister.reset", RegisterLikeType)
def _lower_reset(context, builder, sig, args):
    _compile_into_caller(context, builder, _reset, sig, args)
    return context.get_dummy_value()


@lower_builtin("FeedbackRegister.set_state", RegisterLikeType, types.Any)
def _lower_set_state(context, builder, sig, args):
    packed = sig.args[0].layout == PACKED
    if sig.args[0].batch:
        implementation = _set_batch
    elif isinstance(sig.args[1], types.Integer):
        implementation = _set_packed_integer if packed else _set_integer
    else:
        implementation = _set_packed_bits if packed else _set_bits

    _compile_into_caller(context, builder, implementation, sig, args)
    return context.get_dummy_value()


@lower_builtin("FeedbackRegister.period", RegisterLikeType, types.VarArg(types.Any))
def _lower_period(context, builder, sig, args):
    implementation = _period_of_batch if sig.args[0].batch else _period_of
    return _compile_into_caller(context, builder, implementation, sig, args)


# `period()` returns an optional tuple, and its natural use is `p[0]` once `p`
# is known not to be None. numba types an index of an optional tuple, as an
# index of the tuple, but has no code for it, and fails while compiling. This
# is that code: the optional is unwrapped as numba unwraps one everywhere else
# (raising TypeError if it is None), then indexed. Only an index numba could
# not compile before reaches it.
@lower_builtin("static_getitem", types.Optional, types.IntegerLiteral)
def _lower_optional_index(context, builder, sig, args):
    optional = sig.args[0]
    if not isinstance(optional.type, types.BaseTuple):
        raise NotImplementedError(optional)

    value = context.cast(builder, args[0], optional, optional.type)
    implementation = context.get_function(
        "static_getitem", signature(sig.return_type, optional.type, sig.args[1])
    )
    return implementation(builder, (value, args[1]))


@lower_builtin(int, RegisterLikeType)
def _lower_int(context, builder, sig, args):
    implementation = _int_of_packed if sig.args[0].layout == PACKED else _int_of
    return _compile_into_caller(context, builder, implementation, sig, args)
