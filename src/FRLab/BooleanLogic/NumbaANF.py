"""`BooleanANF` inside `numba.njit` functions.

A `BooleanANF` passed to a compiled function arrives as its graded arrays
(`BooleanLogic/GradedANF.py`) and whether its indices are `_NAMES`'; there, `+`
and `^`, `*` and `&`, `~`, `==`, `len` and `degree()` run the graded kernels
directly, with no call back into Python, and an ANF returned to Python is a
`BooleanANF` again:

```python
from numba import njit

@njit
def square_sum(polynomials):
    total = polynomials[0] * polynomials[0]
    for p in polynomials[1:]:
        total = total + p * p
    return total
```

A small ANF, held in Python as a frozenset of ints, is converted to arrays as
it enters; the result takes the tier its size chooses as it leaves. Two ANFs
whose variables are indexed differently (one over ints only, one over other
variables too) cannot be combined inside a compiled function, since the
shared map of variables lives in Python; that raises a `ValueError`. A
constant combines with either.

Importing `BooleanANF` registers the type, so nothing needs importing from
here.
"""
import operator

import numpy as np
from numba import njit, types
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
from FRLab.BooleanLogic.GradedANF import add, compare_rows, multiply, multiply_monomial

TERMS = types.uint64[:, ::1]
STARTS = types.int64[::1]


class BooleanANFType(types.Type):
    """The numba type of a `BooleanANF`: its graded arrays and whether its indices are `_NAMES`'."""

    def __init__(self) -> None:
        super().__init__(name="BooleanANF")


boolean_anf = BooleanANFType()


@typeof_impl.register(BooleanANF)
def _typeof_boolean_anf(value, context):
    return boolean_anf


@register_model(BooleanANFType)
class _BooleanANFModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        members = [("terms", TERMS), ("starts", STARTS), ("named", types.boolean)]
        super().__init__(dmm, fe_type, members)


make_attribute_wrapper(BooleanANFType, "terms", "terms")
make_attribute_wrapper(BooleanANFType, "starts", "starts")
make_attribute_wrapper(BooleanANFType, "named", "named")


@intrinsic
def _anf(typingctx, terms, starts, named):
    """The ANF of graded arrays, inside a compiled function."""

    def codegen(context, builder, signature, args):
        anf = cgutils.create_struct_proxy(boolean_anf)(context, builder)
        anf.terms, anf.starts, anf.named = args
        # the ANF holds the arrays: one more reference to each
        context.nrt.incref(builder, TERMS, args[0])
        context.nrt.incref(builder, STARTS, args[1])
        return anf._getvalue()

    return boolean_anf(TERMS, STARTS, types.boolean), codegen


@unbox(BooleanANFType)
def _unbox_boolean_anf(typ, obj, c):
    parts = c.pyapi.call_method(obj, "_numba_parts", ())
    terms = c.unbox(TERMS, c.pyapi.tuple_getitem(parts, 0))
    starts = c.unbox(STARTS, c.pyapi.tuple_getitem(parts, 1))
    named = c.unbox(types.boolean, c.pyapi.tuple_getitem(parts, 2))
    # the unboxed arrays hold their own references to the numpy arrays
    c.pyapi.decref(parts)
    anf = cgutils.create_struct_proxy(typ)(c.context, c.builder)
    anf.terms, anf.starts, anf.named = terms.value, starts.value, named.value
    is_error = c.builder.or_(c.builder.or_(terms.is_error, starts.is_error), named.is_error)
    return NativeValue(anf._getvalue(), is_error=is_error)


@box(BooleanANFType)
def _box_boolean_anf(typ, val, c):
    anf = cgutils.create_struct_proxy(typ)(c.context, c.builder, value=val)
    # boxing each array takes over its reference, as boxing the ANF takes over the ANF's
    terms = c.box(TERMS, anf.terms)
    starts = c.box(STARTS, anf.starts)
    named = c.box(types.boolean, anf.named)
    make = c.pyapi.unserialize(c.pyapi.serialize_object(BooleanANF._from_numba))
    result = c.pyapi.call_function_objargs(make, (terms, starts, named))
    for obj in (make, terms, starts, named):
        c.pyapi.decref(obj)
    return result


# ── operations ───────────────────────────────────────────────────────────────

@njit(cache=True)
def _widened(terms, words):
    """`terms` with `words` words per row, zeros on top."""
    if terms.shape[1] == words:
        return terms
    wider = np.zeros((terms.shape[0], words), np.uint64)
    wider[:, :terms.shape[1]] = terms
    return wider


@njit(cache=True)
def _form(a_named, a_starts, b_named, b_starts):
    """Whether the result of combining two ANFs is over `_NAMES`' indices.

    A constant has no variables, so it combines with either form.
    """
    if a_named != b_named and a_starts.shape[0] > 2 and b_starts.shape[0] > 2:
        raise ValueError("an ANF over int variables and one over other variables cannot be "
                         "combined inside a compiled function")
    return a_named or b_named


def _both_anfs(a, b) -> bool:
    return isinstance(a, BooleanANFType) and isinstance(b, BooleanANFType)


@overload(operator.xor)
@overload(operator.add)
def _sum(a, b):
    if _both_anfs(a, b):
        def impl(a, b):
            named = _form(a.named, a.starts, b.named, b.starts)
            words = max(a.terms.shape[1], b.terms.shape[1])
            terms, starts = add(_widened(a.terms, words), a.starts, _widened(b.terms, words), b.starts)
            return _anf(terms, starts, named)
        return impl


@overload(operator.and_)
@overload(operator.mul)
def _product(a, b):
    if _both_anfs(a, b):
        def impl(a, b):
            named = _form(a.named, a.starts, b.named, b.starts)
            words = max(a.terms.shape[1], b.terms.shape[1])
            mine, theirs = _widened(a.terms, words), _widened(b.terms, words)
            if theirs.shape[0] == 1:
                terms, starts = multiply_monomial(mine, theirs[0])
            elif mine.shape[0] == 1:
                terms, starts = multiply_monomial(theirs, mine[0])
            else:
                terms, starts = multiply(mine, theirs)
            return _anf(terms, starts, named)
        return impl


@overload(operator.invert)
def _complement(a):
    if isinstance(a, BooleanANFType):
        def impl(a):
            one = np.zeros((1, a.terms.shape[1]), np.uint64)
            terms, starts = add(a.terms, a.starts, one, np.array([0, 1], np.int64))
            return _anf(terms, starts, a.named)
        return impl


@overload(operator.eq)
def _equal(a, b):
    if _both_anfs(a, b):
        def impl(a, b):
            if a.named != b.named or a.terms.shape[0] != b.terms.shape[0]:
                return False
            words = max(a.terms.shape[1], b.terms.shape[1])
            mine, theirs = _widened(a.terms, words), _widened(b.terms, words)
            for i in range(mine.shape[0]):
                if compare_rows(mine, i, theirs, i) != 0:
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
