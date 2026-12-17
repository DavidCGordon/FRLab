"""Lowering `BooleanFunction` DAGs to a `Program`: the gate-by-gate strategy.

Each gate of the DAG becomes one two-input operation per argument after the
first (an n-argument XOR, AND or OR is folded left into n - 1 of them), and a
complemented gate (XNOR, NAND, NOR) is its gate followed by a NOT. A node
reached along several paths, within one bit's function or across bits, is
lowered once, so the program keeps the DAG's sharing.

The update is first rewritten by `FRLab.BooleanLogic.Optimization.optimize`
when that lowers its operation count, the same rule `generate_python` follows
(docs/architecture/boolean-logic/Logic Optimization.md §6).

Only node classes whose meaning on bits is known are lowered: exactly `VAR`,
`CONST` with the value 0 or 1, `NOT`, `XOR`, `AND`, `OR`, `XNOR`, `NAND` and
`NOR`. A subclass may mean something else, as `Optimization` also assumes
(§1 there), so any other node raises `Unsupported`, and the caller falls back
to a backend that compiles the node's own generated code.
"""
from collections.abc import Sequence

import numpy as np

from FRLab.BooleanLogic import (
    AND,
    CONST,
    NAND,
    NOR,
    NOT,
    OR,
    VAR,
    XNOR,
    XOR,
    BooleanFunction,
)
from FRLab.BooleanLogic.Optimization import operation_count
from FRLab.BooleanLogic.Optimization import optimize as optimize_functions

from FRLab.Compilation import IR

_GATES = {
    XOR: (IR.XOR, False), AND: (IR.AND, False), OR: (IR.OR, False),
    XNOR: (IR.XOR, True), NAND: (IR.AND, True), NOR: (IR.OR, True),
}


class Unsupported(Exception):
    """A node the gate-by-gate strategy cannot lower."""


def _constant_bit(value: object) -> int | None:
    """The bit a `CONST` value stands for, or None if it is not the integer 0 or 1."""
    if isinstance(value, (bool, int, np.integer)) and value in (0, 1):
        return int(value)
    return None


def choose_functions(
    functions: Sequence[BooleanFunction],
    optimize: bool
) -> list[BooleanFunction]:
    """The functions to lower: the optimized rewrite where it saves operations.

    :param functions: One function per output.
    :type functions: Sequence[BooleanFunction]
    :param optimize: Whether to try the rewrite at all.
    :type optimize: bool
    :return: The functions as written, or their optimized rewrite if it has fewer operations.
    :rtype: list[BooleanFunction]
    """
    functions = list(functions)
    if optimize:
        rewritten = optimize_functions(functions)
        if operation_count(rewritten) < operation_count(functions):
            return rewritten
    return functions


def lower(
    functions: Sequence[BooleanFunction],
    width: int
) -> IR.Program:
    """Lower one function per output to a straight-line program.

    :param functions: The function computing each output.
    :type functions: Sequence[BooleanFunction]
    :param width: The minimum length of the states the program reads, such as
        the register's size for an update.
    :type width: int
    :return: The program.
    :rtype: IR.Program
    :raises Unsupported: If a node is not one of the classes listed in the module docstring.
    """
    operations: list[tuple] = []
    values: dict[BooleanFunction, int] = {}
    inputs: dict[int, int] = {}
    constants: dict[int, int] = {}
    highest = width - 1

    def emit(op: tuple) -> int:
        operations.append(op)
        return len(operations) - 1

    # each node once, its arguments before it
    for function in functions:
        for node in function.postorder(stop=values.__contains__):
            kind = type(node)
            if kind is VAR:
                index = node.index
                if not isinstance(index, (int, np.integer)) or index < 0:
                    raise Unsupported(f"VAR with index {index!r}")

                if index not in inputs:
                    inputs[index] = emit((IR.INPUT, int(index)))
                highest = max(highest, int(index))
                values[node] = inputs[index]
            elif kind is CONST:
                bit = _constant_bit(node.value)
                if bit is None:
                    raise Unsupported(f"CONST with value {node.value!r}")

                if bit not in constants:
                    constants[bit] = emit((IR.CONST, bit))
                values[node] = constants[bit]
            elif kind is NOT:
                if len(node.args) != 1:
                    raise Unsupported(f"NOT with {len(node.args)} arguments")
                values[node] = emit((IR.NOT, values[node.args[0]]))
            elif kind in _GATES:
                if not node.args:
                    raise Unsupported(f"{kind.__name__} with no arguments")

                # fold left, then complement
                op, complemented = _GATES[kind]
                result = values[node.args[0]]
                for arg in node.args[1:]:
                    result = emit((op, result, values[arg]))
                if complemented:
                    result = emit((IR.NOT, result))
                values[node] = result
            else:
                raise Unsupported(f"node class {kind.__name__}")

    outputs = tuple(values[function] for function in functions)
    return IR.Program(tuple(operations), outputs, highest + 1)
