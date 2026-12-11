"""A numba type for `FeedbackRegister`, so that a `@numba.njit` function can clock one.

`FeedbackRegister.py` registers its class here when it is imported. From then
on a plain `numba.njit` function takes a register whose feedback function is
compiled, and uses it as Python does:

```python
@numba.njit
def ones_in_cell_0(reg, clocks):
    total = 0
    for r in reg.run(clocks):
        total += r[0]
    return total
```

Inside numba a register supports `clock()`, `run()` and `run(n)` (in a `for`
loop), `reg[i]` and `reg[i] = v` for an integer `i`, `len(reg)` and
`reg.size`; a state that `run` yields supports the same, and cannot leave
the function. When the function returns, the Python register holds the state
the numba code left it in, as if Python had made the same calls.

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
one array instead measured two to three times slower on small registers.

**What `run` yields.** Numba counts references to the arrays a register
holds, and passing the register out of the iterator on every clock would
count them on every clock: about 20 ns each, more than a whole clock of a
small register. The loop variable of `run` is therefore a view of the
register: the same calls on the same memory, holding plain pointers that are
not counted. The iterator holds the register itself, and with it the memory
the view points into, until the loop ends.

**What is checked.** Passing in a register checks, in Python, that its
feedback function is compiled and that both its arrays are contiguous `uint8`
arrays of the length the update was compiled for; the kernel calls inside
need no further check. `reg[i]` checks `i` against the register's size.

Returning the register to Python returns the object that was passed in.

**Limits.** The register cannot be used in a numba generator function, which
raises when it compiles: a
generator outlives the call that creates it, and the swap above would be made
before the generator had clocked. (A generator that only passes the register
on to another function is not caught.) A register passed twice to one call
would be two registers sharing memory, each with its own flag.
"""
import operator
from typing import Any

import numpy as np
from llvmlite import ir
from numba import types
from numba.core import cgutils
from numba.core.errors import UnsupportedError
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
from numba.extending import (
    NativeValue,
    box,
    lower_builtin,
    lower_getattr,
    models,
    register_model,
    typeof_impl,
    unbox,
)

from FRLab.Compilation.Drivers import emit_kernel_call

_STATE = types.Array(types.uint8, 1, "C")
_BYTE = ir.IntType(8)

# ── The types and what they hold ────────────────────────────────────────────

class RegisterLikeType(types.Type):
    """What a register and a view of one have in common: everything numba code can call."""


class RegisterType(RegisterLikeType):
    """The numba type of a `FeedbackRegister` passed in from Python."""

    def __init__(self) -> None:
        super().__init__(name="FeedbackRegister")


class RegisterViewType(RegisterLikeType):
    """A register as `run` yields it: the same memory, held without reference counts."""

    def __init__(self) -> None:
        super().__init__(name="FeedbackRegister(view)")


class RunType(types.SimpleIteratorType):
    """The iterator `reg.run(...)` returns, for a register or a view of one."""

    def __init__(self, register: RegisterLikeType) -> None:
        self.register = register
        super().__init__(f"FeedbackRegister.run({register})", register_view_type)


register_type = RegisterType()
register_view_type = RegisterViewType()


# A view is what the calls work on: the two buffers, the flag saying which of
# them holds the current state, and the compiled update's address and size.
@register_model(RegisterViewType)
class _ViewModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [
            ("state", types.CPointer(types.uint8)),
            ("prev_state", types.CPointer(types.uint8)),
            ("swapped", types.CPointer(types.uint8)),
            ("address", types.intp),
            ("size", types.intp),
        ])


# A register is a view, together with the references that keep its memory
# alive (the arrays and the flag's allocation) and the Python object that the
# swap is made on when the call returns.
@register_model(RegisterType)
class _RegisterModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [
            ("view", register_view_type),
            ("state", _STATE),
            ("prev_state", _STATE),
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


def register_numba_type(register_class: type) -> None:
    """Give `register_class`, `FeedbackRegister`, its numba type.

    Called from `FeedbackRegister.py`: this package is built beneath the
    registers, and cannot import the class itself.

    :param register_class: The class whose instances numba should accept.
    :type register_class: type
    """
    typeof_impl.register(register_class)(lambda register, context: register_type)


# ── Passing a register in, and its state back out ───────────────────────────

def _parts(register: Any) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Check that a register can be clocked in numba, and give what numba holds of it."""
    if np.ndim(register._state) != 1:
        raise ValueError("A batch register cannot be passed into numba; pass a single register")
    compiled = getattr(register.fn, "_compiled", None)
    if compiled is None:
        raise ValueError("Register Feedback Function is not compiled! "
                         "Compile the function before passing the register into numba")
    for array in (register._state, register._prev_state):
        if not (isinstance(array, np.ndarray) and array.dtype == np.uint8 and array.ndim == 1
                and array.flags.c_contiguous and array.shape[0] == compiled.size):
            raise ValueError("the register's state is not a contiguous uint8 array "
                             "of the size its update was compiled for")
    return register._state, register._prev_state, compiled._address, compiled.size


@unbox(RegisterType)
def _unbox_register(typ, obj, c):
    builder = c.builder
    register = cgutils.create_struct_proxy(typ)(c.context, builder)
    view = cgutils.create_struct_proxy(register_view_type)(c.context, builder)
    failed = cgutils.alloca_once_value(builder, cgutils.true_bit)

    parts_function = c.pyapi.unserialize(c.pyapi.serialize_object(_parts))
    parts = c.pyapi.call_function_objargs(parts_function, [obj])
    with cgutils.if_likely(builder, cgutils.is_not_null(builder, parts)):
        # the tuple's items are borrowed; the arrays are kept alive by the
        # references numba takes when it unboxes them
        register.state = c.unbox(_STATE, c.pyapi.tuple_getitem(parts, 0)).value
        register.prev_state = c.unbox(_STATE, c.pyapi.tuple_getitem(parts, 1)).value
        view.address = c.unbox(types.intp, c.pyapi.tuple_getitem(parts, 2)).value
        view.size = c.unbox(types.intp, c.pyapi.tuple_getitem(parts, 3)).value
        c.pyapi.decref(parts)
        view.state = c.context.make_array(_STATE)(c.context, builder, value=register.state).data
        view.prev_state = c.context.make_array(_STATE)(c.context, builder, value=register.prev_state).data

        # the flag is allocated, not on the stack, so that no copy of the view
        # can outlive it while the register is alive
        flag = c.context.nrt.meminfo_alloc_unchecked(builder, c.context.get_constant(types.uintp, 1))
        register.swapped = flag
        with builder.if_else(cgutils.is_null(builder, flag)) as (no_memory, allocated):
            with no_memory:
                c.pyapi.err_set_string("PyExc_MemoryError", "no memory for the register's flag")
            with allocated:
                view.swapped = builder.bitcast(c.context.nrt.meminfo_data(builder, flag), _BYTE.as_pointer())
                builder.store(ir.Constant(_BYTE, 0), view.swapped)
                builder.store(cgutils.false_bit, failed)

    register.view = view._getvalue()
    register.parent = obj
    return NativeValue(register._getvalue(), is_error=builder.load(failed))


@box(RegisterType)
def _box_register(typ, value, c):
    # returning the register returns the object passed in, which the swap
    # below brings up to date as the call returns
    parent = cgutils.create_struct_proxy(typ)(c.context, c.builder, value=value).parent
    c.pyapi.incref(parent)
    return parent


@reflect(RegisterType)
def _reflect_register(typ, value, c):
    # the buffers were swapped an odd number of times in numba: swap the Python
    # register's references to match, as its own clock() would have
    builder = c.builder
    register = cgutils.create_struct_proxy(typ)(c.context, builder, value=value)
    view = cgutils.create_struct_proxy(register_view_type)(c.context, builder, value=register.view)
    with builder.if_then(builder.icmp_unsigned("!=", builder.load(view.swapped), ir.Constant(_BYTE, 0))):
        state = c.pyapi.object_getattr_string(register.parent, "_state")
        prev_state = c.pyapi.object_getattr_string(register.parent, "_prev_state")
        c.pyapi.object_setattr_string(register.parent, "_state", prev_state)
        c.pyapi.object_setattr_string(register.parent, "_prev_state", state)
        c.pyapi.decref(state)
        c.pyapi.decref(prev_state)
        builder.store(ir.Constant(_BYTE, 0), view.swapped)


# ── Code shared by the calls ────────────────────────────────────────────────

def _view_of(context, builder, typ: RegisterLikeType, value: ir.Value):
    """The view a register or a view value works through, in a function that may use one."""
    if isinstance(getattr(context, "fndesc", None) and context.fndesc.restype, types.Generator):
        # the swap is made when the generator is created, before it clocks
        raise UnsupportedError("a FeedbackRegister cannot be used in a numba generator function")
    if isinstance(typ, RegisterType):
        value = cgutils.create_struct_proxy(typ)(context, builder, value=value).view
    return cgutils.create_struct_proxy(register_view_type)(context, builder, value=value)


def _buffers(builder: ir.IRBuilder, view) -> tuple[ir.Value, ir.Value, ir.Value]:
    """The current state, the spare buffer, and the flag saying which is which."""
    flag = builder.load(view.swapped)
    swapped = builder.icmp_unsigned("!=", flag, ir.Constant(_BYTE, 0))
    current = builder.select(swapped, view.prev_state, view.state)
    spare = builder.select(swapped, view.state, view.prev_state)
    return current, spare, flag


def _emit_clock(builder: ir.IRBuilder, view) -> None:
    """Write the successor into the spare buffer, and make it the current state."""
    current, spare, flag = _buffers(builder, view)
    emit_kernel_call(builder, view.address, [current, spare], returns_bit=False)
    builder.store(builder.xor(flag, ir.Constant(_BYTE, 1)), view.swapped)


def _emit_bit_pointer(context, builder, view, index_type, index: ir.Value) -> ir.Value:
    """A pointer to bit `index` of the current state, which may be negative; raises IndexError out of range."""
    index = context.cast(builder, index, index_type, types.intp)
    if index_type.signed:
        negative = builder.icmp_signed("<", index, ir.Constant(index.type, 0))
        index = builder.select(negative, builder.add(index, view.size), index)
    with cgutils.if_unlikely(builder, builder.icmp_unsigned(">=", index, view.size)):
        context.call_conv.return_user_exc(builder, IndexError, ("register index out of range",))
    current, _, _ = _buffers(builder, view)
    return builder.gep(current, [index])


# ── Typing ──────────────────────────────────────────────────────────────────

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

        def resolve_size(self, register):
            return types.intp


for _class in (RegisterType, RegisterViewType):
    _register_method_typing(_class)


@infer_global(operator.getitem)
class _GetItem(AbstractTemplate):
    def generic(self, args, kws):
        if len(args) == 2 and isinstance(args[0], RegisterLikeType) and isinstance(args[1], types.Integer):
            return signature(types.uint8, *args)
        return None


@infer_global(operator.setitem)
class _SetItem(AbstractTemplate):
    def generic(self, args, kws):
        if (len(args) == 3 and isinstance(args[0], RegisterLikeType) and isinstance(args[1], types.Integer)
                and isinstance(args[2], (types.Integer, types.Boolean))):
            return signature(types.none, *args)
        return None


@infer_global(len)
class _Len(AbstractTemplate):
    def generic(self, args, kws):
        if len(args) == 1 and isinstance(args[0], RegisterLikeType):
            return signature(types.intp, *args)
        return None


# ── Lowering ────────────────────────────────────────────────────────────────

@lower_builtin("FeedbackRegister.clock", RegisterLikeType)
def _lower_clock(context, builder, sig, args):
    _emit_clock(builder, _view_of(context, builder, sig.args[0], args[0]))
    return context.get_dummy_value()


@lower_getattr(RegisterLikeType, "size")
def _lower_size(context, builder, typ, value):
    return _view_of(context, builder, typ, value).size


@lower_builtin(len, RegisterLikeType)
def _lower_len(context, builder, sig, args):
    return _view_of(context, builder, sig.args[0], args[0]).size


@lower_builtin(operator.getitem, RegisterLikeType, types.Integer)
def _lower_getitem(context, builder, sig, args):
    view = _view_of(context, builder, sig.args[0], args[0])
    return builder.load(_emit_bit_pointer(context, builder, view, sig.args[1], args[1]))


@lower_builtin(operator.setitem, RegisterLikeType, types.Integer, types.Any)
def _lower_setitem(context, builder, sig, args):
    view = _view_of(context, builder, sig.args[0], args[0])
    pointer = _emit_bit_pointer(context, builder, view, sig.args[1], args[1])
    builder.store(context.cast(builder, args[2], sig.args[2], types.uint8), pointer)
    return context.get_dummy_value()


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

    with builder.if_then(builder.icmp_unsigned("!=", builder.load(iterator.started), ir.Constant(_BYTE, 0))):
        _emit_clock(builder, view)
    builder.store(ir.Constant(_BYTE, 1), iterator.started)

    remaining = builder.load(iterator.remaining)
    valid = builder.or_(iterator.forever, builder.icmp_signed(">", remaining, ir.Constant(remaining.type, 0)))
    result.set_valid(valid)
    with builder.if_then(valid):
        builder.store(builder.sub(remaining, ir.Constant(remaining.type, 1)), iterator.remaining)
        result.yield_(view._getvalue())
