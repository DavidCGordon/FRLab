"""`BooleanANF` inside `numba.njit` functions.

A `BooleanANF` passed to a compiled function arrives as its graded arrays
over its own space of variables (`BooleanLogic/GradedANF.py`, "Index
spaces"); there, `+` and `^`, `*` and `&`, `~`, `==`, `len` and `degree()`
run the graded kernels directly, with no call back into Python, and an ANF
returned to Python is a `BooleanANF` again:

.. code-block:: python

    from numba import njit

    @njit
    def square_sum(polynomials):
        total = polynomials[0] * polynomials[0]
        for p in polynomials[1:]:
            total = total + p * p
        return total

A small ANF, held in Python as a frozenset, is converted to arrays as it
enters; the result takes the form its size and variables choose as it leaves.
Two ANFs over different variables, ints or any others, are combined over the
union of their spaces, as in Python.

Importing `BooleanANF` registers the type, so nothing needs importing from
here.
"""
import operator

import numpy as np
from numba import types
from numba.core import cgutils
from numba.extending import (
    NativeValue,
    box,
    intrinsic,
    make_attribute_wrapper,
    models,
    overload,
    overload_method,
    register_model,
    typeof_impl,
    unbox,
)

from FRLab.BooleanLogic.BooleanANF import BooleanANF
from FRLab.BooleanLogic.GradedANF import (
    compare_rows,
    same_space,
    spaced_add,
    spaced_multiply,
)

TERMS = types.uint64[:, ::1]
STARTS = types.int64[::1]
SPACE = types.int64[::1]


class BooleanANFType(types.Type):
    """The numba type of a `BooleanANF`: its graded arrays and the space they are over."""

    def __init__(self) -> None:
        super().__init__(name="BooleanANF")


boolean_anf = BooleanANFType()


@typeof_impl.register(BooleanANF)
def _typeof_boolean_anf(value, context):
    return boolean_anf


@register_model(BooleanANFType)
class _BooleanANFModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        members = [("terms", TERMS), ("starts", STARTS), ("space", SPACE)]
        super().__init__(dmm, fe_type, members)


make_attribute_wrapper(BooleanANFType, "terms", "terms")
make_attribute_wrapper(BooleanANFType, "starts", "starts")
make_attribute_wrapper(BooleanANFType, "space", "space")


@intrinsic
def _anf(typingctx, terms, starts, space):
    """The ANF of graded arrays over a space, inside a compiled function."""

    def codegen(context, builder, signature, args):
        anf = cgutils.create_struct_proxy(boolean_anf)(context, builder)
        anf.terms, anf.starts, anf.space = args
        # the ANF holds the arrays: one more reference to each
        context.nrt.incref(builder, TERMS, args[0])
        context.nrt.incref(builder, STARTS, args[1])
        context.nrt.incref(builder, SPACE, args[2])
        return anf._getvalue()

    return boolean_anf(TERMS, STARTS, SPACE), codegen


@unbox(BooleanANFType)
def _unbox_boolean_anf(typ, obj, c):
    parts = c.pyapi.call_method(obj, "_numba_parts", ())
    terms = c.unbox(TERMS, c.pyapi.tuple_getitem(parts, 0))
    starts = c.unbox(STARTS, c.pyapi.tuple_getitem(parts, 1))
    space = c.unbox(SPACE, c.pyapi.tuple_getitem(parts, 2))
    # the unboxed arrays hold their own references to the numpy arrays
    c.pyapi.decref(parts)

    anf = cgutils.create_struct_proxy(typ)(c.context, c.builder)
    anf.terms, anf.starts, anf.space = terms.value, starts.value, space.value

    is_error = c.builder.or_(c.builder.or_(terms.is_error, starts.is_error), space.is_error)
    return NativeValue(anf._getvalue(), is_error=is_error)


@box(BooleanANFType)
def _box_boolean_anf(typ, val, c):
    anf = cgutils.create_struct_proxy(typ)(c.context, c.builder, value=val)
    # boxing each array takes over its reference, as boxing the ANF takes over the ANF's
    terms = c.box(TERMS, anf.terms)
    starts = c.box(STARTS, anf.starts)
    space = c.box(SPACE, anf.space)

    make = c.pyapi.unserialize(c.pyapi.serialize_object(BooleanANF._from_numba))
    result = c.pyapi.call_function_objargs(make, (terms, starts, space))

    for obj in (make, terms, starts, space):
        c.pyapi.decref(obj)
    return result


# ── operations ───────────────────────────────────────────────────────────────

def _both_anfs(
    a,
    b
) -> bool:
    return isinstance(a, BooleanANFType) and isinstance(b, BooleanANFType)


@overload(operator.xor)
@overload(operator.add)
def _sum(a, b):
    if _both_anfs(a, b):
        def impl(a, b):
            terms, starts, space = spaced_add(a.terms, a.starts, a.space, b.terms, b.starts, b.space)
            return _anf(terms, starts, space)
        return impl


@overload(operator.and_)
@overload(operator.mul)
def _product(a, b):
    if _both_anfs(a, b):
        def impl(a, b):
            terms, starts, space = spaced_multiply(a.terms, a.starts, a.space, b.terms, b.starts, b.space)
            return _anf(terms, starts, space)
        return impl


@overload(operator.invert)
def _complement(a):
    if isinstance(a, BooleanANFType):
        def impl(a):
            # 1 is one empty monomial, over no variables
            one = np.zeros((1, 1), np.uint64)
            terms, starts, space = spaced_add(
                a.terms, a.starts, a.space,
                one, np.array([0, 1], np.int64), np.zeros(0, np.int64)
            )
            return _anf(terms, starts, space)
        return impl


@overload(operator.eq)
def _equal(a, b):
    if _both_anfs(a, b):
        def impl(a, b):
            # each polynomial's space is compact, so equal ones have equal spaces
            if a.terms.shape[0] != b.terms.shape[0] or not same_space(a.space, b.space):
                return False
            for i in range(a.terms.shape[0]):
                if compare_rows(a.terms, i, b.terms, i) != 0:
                    return False
            return True
        return impl


@overload(len)
def _length(a):
    if isinstance(a, BooleanANFType):
        return lambda a: a.terms.shape[0]


@overload_method(BooleanANFType, "degree")
def _degree(a):
    return lambda a: max(a.starts.shape[0] - 2, 0)
