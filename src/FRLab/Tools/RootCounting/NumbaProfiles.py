"""`MonomialProfile` and `RootExpression` inside `numba.njit` functions.

A profile or an expression passed to a compiled function arrives as its
table (`WeightTables.py`), one array; there, `+` and `^`, `*` and `&`,
`~`, `==` and `len` run the table kernels directly, with no call back into
Python, and one returned to Python is a `MonomialProfile` or a
`RootExpression` again:

.. code-block:: python

    from numba import njit

    @njit
    def product_of_all(profiles):
        total = profiles[0]
        for profile in profiles[1:]:
            total = total * profile
        return total

Counting stays in Python: `upper()`, `lower()` and the methods that list
terms or monomials return exact integers of any size, which compiled code
does not have, so a compiled function returns the profile and the caller
counts it.

Importing `MonomialProfile` or `RootExpression` registers its type, so
nothing needs importing from here.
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
    register_model,
    typeof_impl,
    unbox,
)

from FRLab.Tools.RootCounting.MonomialProfile import MonomialProfile
from FRLab.Tools.RootCounting.RootExpression import RootExpression
from FRLab.Tools.RootCounting.WeightTables import (
    LENGTHS,
    expression_add,
    expression_multiply,
    profile_add,
    profile_multiply,
)

TABLE = types.int64[:, ::1]


class MonomialProfileType(types.Type):
    """The numba type of a `MonomialProfile`: its table."""

    def __init__(self) -> None:
        super().__init__(name="MonomialProfile")


class RootExpressionType(types.Type):
    """The numba type of a `RootExpression`: its table."""

    def __init__(self) -> None:
        super().__init__(name="RootExpression")


monomial_profile = MonomialProfileType()
root_expression = RootExpressionType()


@typeof_impl.register(MonomialProfile)
def _typeof_monomial_profile(value, context):
    return monomial_profile


@typeof_impl.register(RootExpression)
def _typeof_root_expression(value, context):
    return root_expression


@register_model(MonomialProfileType)
@register_model(RootExpressionType)
class _TableModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [("table", TABLE)])


make_attribute_wrapper(MonomialProfileType, "table", "table")
make_attribute_wrapper(RootExpressionType, "table", "table")


@unbox(MonomialProfileType)
@unbox(RootExpressionType)
def _unbox_table(typ, obj, c):
    held = c.pyapi.object_getattr_string(obj, "_table")
    # the unboxed array holds its own reference to the numpy array
    array = c.unbox(TABLE, held)
    c.pyapi.decref(held)

    table = cgutils.create_struct_proxy(typ)(c.context, c.builder)
    table.table = array.value
    return NativeValue(table._getvalue(), is_error=array.is_error)


@box(MonomialProfileType)
@box(RootExpressionType)
def _box_table(typ, val, c):
    table = cgutils.create_struct_proxy(typ)(c.context, c.builder, value=val)
    python_class = MonomialProfile if isinstance(typ, MonomialProfileType) else RootExpression

    # boxing the array takes over its reference, as boxing the profile takes
    # over the profile's
    array = c.box(TABLE, table.table)

    # the class made of the array, in Python
    make = c.pyapi.unserialize(c.pyapi.serialize_object(python_class._from_table))
    result = c.pyapi.call_function_objargs(make, (array,))
    c.pyapi.decref(make)
    c.pyapi.decref(array)
    return result


@intrinsic
def _of_table(typingctx, table, like):
    """A profile or an expression, the kind `like` is, of a table, inside a compiled function."""
    kind = like

    def codegen(context, builder, signature, args):
        made = cgutils.create_struct_proxy(kind)(context, builder)
        made.table = args[0]
        # the profile holds the table: one more reference to it
        context.nrt.incref(builder, TABLE, args[0])
        return made._getvalue()

    return kind(TABLE, kind), codegen


# ── operations ───────────────────────────────────────────────────────────────

def _both(
    a,
    b,
    table_type
) -> bool:
    return isinstance(a, table_type) and isinstance(b, table_type)


@overload(operator.xor)
@overload(operator.add)
def _sum(a, b):
    if _both(a, b, MonomialProfileType):
        return lambda a, b: _of_table(profile_add(a.table, b.table), a)
    if _both(a, b, RootExpressionType):
        return lambda a, b: _of_table(expression_add(a.table, b.table), a)


@overload(operator.and_)
@overload(operator.mul)
def _product(a, b):
    if _both(a, b, MonomialProfileType):
        return lambda a, b: _of_table(profile_multiply(a.table, b.table), a)
    if _both(a, b, RootExpressionType):
        return lambda a, b: _of_table(expression_multiply(a.table, b.table), a)


@overload(operator.invert)
def _complement(a):
    # the complement adds the constant: one term over no key, for an expression
    # with Jordan length 1
    if isinstance(a, MonomialProfileType):
        return lambda a: _of_table(profile_add(a.table, np.empty((3, 0), np.int64)), a)
    if isinstance(a, RootExpressionType):
        def expressions(a):
            one = np.empty((2, 1), np.int64)
            one[0, 0] = LENGTHS
            one[1, 0] = 2
            return _of_table(expression_add(a.table, one), a)
        return expressions


@overload(operator.eq)
def _equal(a, b):
    # a table has one form, so equal profiles have equal tables
    if _both(a, b, MonomialProfileType) or _both(a, b, RootExpressionType):
        return lambda a, b: np.array_equal(a.table, b.table)


@overload(len)
def _length(a):
    # below the rows of a profile's blocks and sizes, of an expression's field degrees
    if isinstance(a, MonomialProfileType):
        return lambda a: a.table.shape[0] - 2
    if isinstance(a, RootExpressionType):
        return lambda a: a.table.shape[0] - 1
