"""The numba backend: generated Python compiled with numba, as before the LLVM backend.

It serves a function the gate-by-gate strategy cannot lower (a node class it
does not know, whose meaning only its own `_generate_python` hook states), and
`compile(backend="numba")`. It compiles each node's generated Python exactly
as `compile()` did before `FRLab.Compilation` existed, but exposes the result
with the same C signatures as the LLVM backend, through `numba.cfunc`, so the
drivers call either backend's kernels the same way.
"""
from typing import Any

import numba
import numpy as np
from numba import types


def compile_update(
    lines: list[str],
    size: int
) -> tuple[Any, int]:
    """Compile `void k(const u8 *curr_state, u8 *next_state)` from generated statements.

    :param lines: Statements that read `curr_state` and write `next_state`, as
        `FeedbackFunction.generate_python("next_state", "curr_state")` gives them.
    :type lines: list[str]
    :param size: The length of both arrays.
    :type size: int
    :return: The compiled callback, which must be kept alive while its address
        is used, and its address.
    :rtype: tuple[Any, int]
    """
    source = (
        "def kernel(inp, outp):\n"
        f"    curr_state = carray(inp, ({size},))\n"
        f"    next_state = carray(outp, ({size},))\n"
        + "".join(f"    {line}\n" for line in lines)
    )
    namespace: dict[str, Any] = {"carray": numba.carray, "np": np}
    exec(source, namespace)

    callback = numba.cfunc(types.void(types.CPointer(types.uint8), types.CPointer(types.uint8)))(
        namespace["kernel"]
    )
    return callback, callback.address


def compile_function(
    lines: list[str],
    width: int,
    output_name: str = "output"
) -> tuple[Any, int]:
    """Compile `u8 k(const u8 *array)` from generated statements.

    :param lines: Statements that read `array` and assign `output_name`, as
        `BooleanFunction.generate_python()` gives them.
    :type lines: list[str]
    :param width: The length of the array the statements read.
    :type width: int
    :param output_name: The variable the last statement assigns.
    :type output_name: str
    :return: The compiled callback, which must be kept alive while its address
        is used, and its address.
    :rtype: tuple[Any, int]
    """
    source = (
        "def kernel(inp):\n"
        f"    array = carray(inp, ({max(width, 1)},))\n"
        + "".join(f"    {line}\n" for line in lines)
        + f"    return {output_name}\n"
    )
    namespace: dict[str, Any] = {"carray": numba.carray, "np": np}
    exec(source, namespace)

    callback = numba.cfunc(types.uint8(types.CPointer(types.uint8)))(namespace["kernel"])
    return callback, callback.address
