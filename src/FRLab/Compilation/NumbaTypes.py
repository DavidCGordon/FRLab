"""Numba types for the compiled handles, so that a `@numba.njit` function can take one.

Importing `FRLab.Compilation` registers a numba type for `CompiledUpdate` and
for `CompiledFunction`. From then on, any function compiled with plain
`numba.njit` accepts a handle as an argument and calls it the way Python does:

```python
@numba.njit
def ones_in_cell_0(F, start, clocks):
    a = start.copy()
    b = np.empty_like(a)
    total = 0
    for _ in range(clocks):
        F(a, out=b)          # one clock, written into b
        a, b = b, a
        total += a[0]
    return total

ones_in_cell_0(fn._compiled, reg._state, 10**8)
```

Inside numba a handle is a small struct holding its kernel's address and the
length of the states it reads, copied out of the Python object when the
function is called. A call goes straight to the kernel through that address,
with no Python in between. Because the address is data and not part of the
compiled code, one compiled function serves every handle, and a function
compiled with `cache=True` stays valid in later processes.

Calls follow the shape rule of the Python handles
(docs/architecture/compilation/compilation-design/Interface Changes.md): a
one-dimensional `uint8` array is one state, a two-dimensional one a batch, one
state per row. Inside numba a batch is evaluated row by row with the byte
kernel; the bit-sliced kernel is compiled lazily from Python, and is not
reached from here.

The checks are the ones Python makes. A state of the wrong length, or an `out`
of the wrong shape, raises `ValueError`, since the kernel would otherwise read
or write past the end of an array; so does an `out` overlapping the input,
since the kernel writes some bits before it has read all of them. An argument
of the wrong kind, such as an array of another dtype, is rejected when the
calling function compiles.

A call on one state is the inner loop of most experiments, so it is written as
code emitted straight into the caller: a few comparisons and the kernel call,
which costs what calling the kernel by hand costs. Written as a numba function,
it would cost about 10 ns more per call, a function boundary and the
reference counting of the arrays passed across it, as much as a whole clock of
a small register. The other calls allocate their result or loop over a batch,
which outweighs that, so they are written as ordinary numba code.
"""
from collections.abc import Callable

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.core.compiler import Flags
from numba.core.errors import TypingError
from numba.core.imputils import impl_ret_borrowed
from numba.core.typing.templates import (
    AttributeTemplate,
    bound_function,
    infer_getattr,
    signature,
)
from numba.core.utils import pysignature
from numba.extending import (
    NativeValue,
    lower_builtin,
    make_attribute_wrapper,
    models,
    register_model,
    typeof_impl,
    unbox,
)

from FRLab.Compilation import Drivers
from FRLab.Compilation.Drivers import emit_kernel_call
from FRLab.Compilation.Runtime import CompiledFunction, CompiledUpdate

# ── The types and what they hold ────────────────────────────────────────────

class CompiledUpdateType(types.Type):
    """The numba type of a `CompiledUpdate`."""

    def __init__(self) -> None:
        super().__init__(name="CompiledUpdate")


class CompiledFunctionType(types.Type):
    """The numba type of a `CompiledFunction`."""

    def __init__(self) -> None:
        super().__init__(name="CompiledFunction")


compiled_update_type = CompiledUpdateType()
compiled_function_type = CompiledFunctionType()


@typeof_impl.register(CompiledUpdate)
def _typeof_update(handle: CompiledUpdate, context: object) -> CompiledUpdateType:
    return compiled_update_type


@typeof_impl.register(CompiledFunction)
def _typeof_function(handle: CompiledFunction, context: object) -> CompiledFunctionType:
    return compiled_function_type


# A handle is its kernel's address and the length of the states it reads: an
# update reads and writes `size` bits, and a function reads the first `width`.
# (numba's struct fields may not start with an underscore, so the Python
# attribute `_address` becomes the field `address`.)
@register_model(CompiledUpdateType)
class _UpdateModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [("address", types.intp), ("size", types.intp)])


@register_model(CompiledFunctionType)
class _FunctionModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [("address", types.intp), ("width", types.intp)])


make_attribute_wrapper(CompiledUpdateType, "address", "address")
make_attribute_wrapper(CompiledUpdateType, "size", "size")
make_attribute_wrapper(CompiledFunctionType, "address", "address")
make_attribute_wrapper(CompiledFunctionType, "width", "width")


def _unbox_handle(typ, obj, c, length: str) -> NativeValue:
    """Copy a handle's address and state length out of the Python object."""
    handle = cgutils.create_struct_proxy(typ)(c.context, c.builder)
    for field, attribute_name in (("address", "_address"), (length, length)):
        attribute = c.pyapi.object_getattr_string(obj, attribute_name)
        setattr(handle, field, c.unbox(types.intp, attribute).value)
        c.pyapi.decref(attribute)
    return NativeValue(handle._getvalue(), is_error=c.pyapi.c_api_error())


@unbox(CompiledUpdateType)
def _unbox_update(typ, obj, c):
    return _unbox_handle(typ, obj, c, "size")


@unbox(CompiledFunctionType)
def _unbox_function(typ, obj, c):
    return _unbox_handle(typ, obj, c, "width")


# ── Typing the calls ────────────────────────────────────────────────────────
#
# numba types `F(...)`, for a value `F` of one of these types, as a call of the
# type's `__call__` method. The two functions below give its result type for
# each kind of call, and reject at compile time any argument the kernel
# cannot take.

def _call_stub(state, out=None):
    """The Python signature of a handle's call, against which numba folds `out=`."""


def _omitted(out) -> bool:
    """Whether `out` was left out of a call, or passed as None."""
    return out is None or isinstance(out, (types.NoneType, types.Omitted))


def _require_states(state) -> None:
    if not isinstance(state, types.Array) or state.dtype != types.uint8 or state.ndim not in (1, 2):
        raise TypingError("a compiled handle takes a uint8 array of one state (one dimension) "
                          f"or a batch of states, one per row (two dimensions), not {state}")


def _require_out(out, ndim: int) -> None:
    if not isinstance(out, types.Array) or out.dtype != types.uint8 or out.ndim != ndim:
        raise TypingError(f"out must be a {ndim}-dimensional uint8 array, not {out}")
    if out.layout != "C":
        raise TypingError("out must be C-contiguous: the kernel writes its result as one block of bytes")


def _update_result(state, out) -> types.Type:
    """An update returns a state for a state, and a batch for a batch: `out` if given."""
    _require_states(state)
    if _omitted(out):
        return types.Array(types.uint8, state.ndim, "C")
    _require_out(out, state.ndim)
    return out


def _function_result(state, out) -> types.Type:
    """A function returns one bit for a state, and one bit per row for a batch: `out` if given."""
    _require_states(state)
    if state.ndim == 1:
        if not _omitted(out):
            raise TypingError("out is only for a batch of states")
        return types.uint8
    if _omitted(out):
        return types.Array(types.uint8, 1, "C")
    _require_out(out, 1)
    return out


def _register_call_typing(handle_type: type, result: Callable) -> None:
    """Type `__call__` on `handle_type`, with `result` giving the type of its result."""

    @infer_getattr
    class _CallTyping(AttributeTemplate):
        key = handle_type

        @bound_function(f"{handle_type.__name__}.__call__")
        def resolve___call__(self, handle, args, kws):
            arguments = pysignature(_call_stub).bind(*args, **kws).arguments
            # an omitted `out` still has a place in the signature, as its default
            state, out = arguments["state"], arguments.get("out", types.Omitted(None))
            return signature(result(state, out), state, out).replace(pysig=pysignature(_call_stub))


_register_call_typing(CompiledUpdateType, _update_result)
_register_call_typing(CompiledFunctionType, _function_result)


# ── Code for a call on one state ────────────────────────────────────────────

def _raise_if(context, builder: ir.IRBuilder, condition: ir.Value, message: str) -> None:
    """Emit: if `condition`, raise `ValueError(message)` from the calling function."""
    with cgutils.if_unlikely(builder, condition):
        context.call_conv.return_user_exc(builder, ValueError, (message,))


def _emit_overlap(builder: ir.IRBuilder, a, b) -> ir.Value:
    """Emit whether two `uint8` arrays share any byte: whether their byte ranges intersect."""
    a_start = builder.ptrtoint(a.data, a.nitems.type)
    b_start = builder.ptrtoint(b.data, b.nitems.type)
    a_end = builder.add(a_start, a.nitems)
    b_end = builder.add(b_start, b.nitems)
    return builder.and_(builder.icmp_unsigned("<", a_start, b_end),
                        builder.icmp_unsigned("<", b_start, a_end))


def _emit_next_state_into(context, builder, sig, args):
    """`F(state, out=out)` on one state: check both lengths and the overlap, then clock."""
    handle_type, state_type, out_type = sig.args
    handle = cgutils.create_struct_proxy(handle_type)(context, builder, value=args[0])
    state = context.make_array(state_type)(context, builder, value=args[1])
    out = context.make_array(out_type)(context, builder, value=args[2])

    wrong_length = builder.or_(builder.icmp_signed("!=", state.nitems, handle.size),
                               builder.icmp_signed("!=", out.nitems, handle.size))
    _raise_if(context, builder, wrong_length, "the state's or out's length is not the register's size")
    _raise_if(context, builder, _emit_overlap(builder, state, out), "out must not overlap the input")

    emit_kernel_call(builder, handle.address, [state.data, out.data], returns_bit=False)
    return impl_ret_borrowed(context, builder, out_type, args[2])


def _emit_value(context, builder, sig, args):
    """`f(state)` on one state: check its length, then evaluate."""
    handle_type, state_type = sig.args[:2]
    handle = cgutils.create_struct_proxy(handle_type)(context, builder, value=args[0])
    state = context.make_array(state_type)(context, builder, value=args[1])

    too_short = builder.icmp_signed("<", state.nitems, handle.width)
    _raise_if(context, builder, too_short, "the state is shorter than the highest bit the function reads")

    return emit_kernel_call(builder, handle.address, [state.data], returns_bit=True)


# ── numba code for the other calls ──────────────────────────────────────────
#
# Each of these reduces its call to the ones above, or runs a batch through a
# driver. They are compiled into the calling function as numba code.

def _copy_then_call(handle, state, out=None):
    # the kernel reads its input as one block of bytes
    return handle(np.ascontiguousarray(state), out)


def _next_state(handle, state, out=None):
    return handle(state, np.empty(handle.size, np.uint8))


def _next_states(handle, state, out=None):
    return handle(state, np.empty_like(state))


def _values(handle, state, out=None):
    return handle(state, np.empty(state.shape[0], np.uint8))


@njit(inline="always")
def _overlap(a, b):
    # `_emit_overlap` for numba code: the pointers are compared as unsigned
    # integers of one width, as numba compares a mix of signed and unsigned
    # integers as floats
    a_start, b_start = np.uintp(a.ctypes.data), np.uintp(b.ctypes.data)
    return a_start < b_start + np.uintp(b.nbytes) and b_start < a_start + np.uintp(a.nbytes)


def _next_states_into(handle, state, out=None):
    if state.shape[1] != handle.size or out.shape != state.shape:
        raise ValueError("out does not have the shape of the batch of states")
    if _overlap(state, out):
        raise ValueError("out must not overlap the input")
    Drivers.step_rows(handle.address, handle.size, state, out)
    return out


def _values_into(handle, state, out=None):
    if state.shape[1] < handle.width:
        raise ValueError("the states are shorter than the highest bit the function reads")
    if out.shape[0] != state.shape[0]:
        raise ValueError("out does not have one entry per state")
    if _overlap(state, out):
        raise ValueError("out must not overlap the input")
    Drivers.evaluate_rows(handle.address, handle.width, state, out)
    return out


def _compile_into_caller(context, builder, implementation, sig, args):
    """Compile a numba implementation for `sig`, marked to be inlined, and call it."""
    flags = Flags()
    flags.nrt = True
    flags.forceinline = True
    compiled = context.compile_subroutine(builder, implementation, sig, flags=flags)
    return context.call_internal(builder, compiled.fndesc, sig, args)


# ── Lowering the calls ──────────────────────────────────────────────────────
#
# numba looks for the code of `F(...)` under the type of `F`, with `F` as the
# first argument, the state as the second and `out`, if given, as the third.

@lower_builtin(CompiledUpdateType, types.VarArg(types.Any))
def _lower_update_call(context, builder, sig, args):
    state_type = sig.args[1]
    out_given = len(sig.args) > 2 and not _omitted(sig.args[2])
    if state_type.layout != "C":
        implementation = _copy_then_call
    elif state_type.ndim == 1 and out_given:
        return _emit_next_state_into(context, builder, sig, args)
    elif state_type.ndim == 1:
        implementation = _next_state
    elif out_given:
        implementation = _next_states_into
    else:
        implementation = _next_states
    return _compile_into_caller(context, builder, implementation, sig, args)


@lower_builtin(CompiledFunctionType, types.VarArg(types.Any))
def _lower_function_call(context, builder, sig, args):
    state_type = sig.args[1]
    out_given = len(sig.args) > 2 and not _omitted(sig.args[2])
    if state_type.layout != "C":
        implementation = _copy_then_call
    elif state_type.ndim == 1:
        return _emit_value(context, builder, sig, args)
    elif out_given:
        implementation = _values_into
    else:
        implementation = _values
    return _compile_into_caller(context, builder, implementation, sig, args)
