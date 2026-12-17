"""The intermediate representation the compiler lowers Boolean functions to.

A `Program` is a straight-line program: a list of operations with no branches,
each reading only values computed before it. It is the form every backend
reads, and the form whose operations a lane type gives meaning to: on the byte
layout a value is one bit held in a byte, on the bit-sliced layout it is one
bit of many independent states held in a word
(docs/architecture/compilation/compilation-design/Layouts and Observation.md).

Only the operations the gate-by-gate strategy needs exist so far: reading a
state bit, a constant, and the two-input gates with complement. Every
operation is a Boolean identity on each lane separately, which is what lets one
program serve every layout.
"""
from dataclasses import dataclass

INPUT = "input"
CONST = "const"
NOT = "not"
AND = "and"
OR = "or"
XOR = "xor"

BINARY = (AND, OR, XOR)


@dataclass(frozen=True)
class Program:
    """A straight-line program computing some outputs from the bits of a state.

    Operation `i` defines value `i`. An operation is a tuple whose first entry is
    its kind: `(INPUT, k)` reads bit `k` of the state, `(CONST, c)` is the
    constant `c` in `{0, 1}`, `(NOT, a)` complements value `a`, and
    `(AND, a, b)`, `(OR, a, b)`, `(XOR, a, b)` combine values `a` and `b`, with
    `a, b < i`. Output `j` of the program is the value `outputs[j]`.

    :ivar operations: The operations, in an order where each reads only earlier values.
    :vartype operations: tuple[tuple, ...]
    :ivar outputs: The value computed for each output.
    :vartype outputs: tuple[int, ...]
    :ivar width: The length a state must have: one more than the highest bit read,
        and at least the number of outputs for an update, which reads and writes
        states of one length.
    :vartype width: int
    """
    operations: tuple[tuple, ...]
    outputs: tuple[int, ...]
    width: int

    @property
    def gate_count(self) -> int:
        """The number of operations that compute something: gates and complements.

        :return: The number of `NOT`, `AND`, `OR` and `XOR` operations.
        :rtype: int
        """
        return sum(1 for op in self.operations if op[0] not in (INPUT, CONST))
