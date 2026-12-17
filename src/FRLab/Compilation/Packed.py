"""The packed strategy: an update as its families' facts plus a residue of gates.

On the packed layout the state is one unsigned integer, cell `i` at bit `i`
(docs/architecture/compilation/compilation-design/Layouts and Observation.md).
A `Facts.Fact` computes one block of it in a few word operations: a shift, a
product modulo a polynomial, a counter. Whatever the facts do not account for
is the **residue**: for each bit, the sum over GF(2) of the ANF of its function
in the update and the ANF its fact gives it (the whole function, for a bit no
fact covers). The residue is lowered gate by gate, on bits read out of the
word, and XORed in. Bit `i` of the result is then

.. math::

    \\mathrm{fact}_i(v) \\oplus \\mathrm{residue}_i(v)
      = \\mathrm{fact}_i(v) \\oplus \\mathrm{fact}_i(v) \\oplus f_i(v) = f_i(v),

by the uniqueness of the ANF, whatever the fact claims. The facts decide only
the speed; a CMPR's chaining, a CrossJoin's nonlinear terms and a nonlinear
Fibonacci feedback are residues.

The packed layout is cell-exact, so it serves every workload that sees the
state only at its ends; `period()` uses it.
"""
import random
from collections.abc import Sequence
from dataclasses import dataclass

from FRLab.BooleanLogic import BooleanFunction
from FRLab.BooleanLogic.BooleanANF import BooleanANF

from FRLab.Compilation import IR, Lowering
from FRLab.Compilation.Facts import Fact, LinearFact, PythonWords

# The ANF of a function can be far larger than its DAG; a bit whose ANF has
# more terms than this is not worth packing, and planning stops.
MAX_ANF_TERMS = 4096


@dataclass(frozen=True)
class PackedProgram:
    """An update on the packed layout: facts, and a residue program XORed into them.

    :ivar size: The number of bits in a state.
    :vartype size: int
    :ivar facts: The facts used, their blocks disjoint.
    :vartype facts: tuple[Fact, ...]
    :ivar residue: The residue's gates: output `j` is added to bit `residue_bits[j]`.
    :vartype residue: IR.Program
    :ivar residue_bits: The bit each residue output is added to.
    :vartype residue_bits: tuple[int, ...]
    """
    size: int
    facts: tuple[Fact, ...]
    residue: IR.Program
    residue_bits: tuple[int, ...]

    @property
    def bits(self) -> int:
        """The width of the words the kernel computes on: a multiple of 64 holding the state and every fact's scratch."""
        widest = max([self.size, *(fact.scratch for fact in self.facts)])
        return 64 * -(-widest // 64)

    @property
    def words(self) -> int:
        """The number of 64-bit words a state occupies in memory."""
        return -(-self.size // 64)


def _check_blocks(
    facts: Sequence[Fact],
    size: int
) -> None:
    covered = [False] * size
    for fact in facts:
        if fact.width < 1 or fact.low < 0 or fact.low + fact.width > size:
            raise ValueError(f"{fact!r} covers bits outside a state of {size} bits")

        for bit in range(fact.low, fact.low + fact.width):
            if covered[bit]:
                raise ValueError(f"{fact!r} overlaps another fact's block at bit {bit}")
            covered[bit] = True


def _check_anf(
    fact: Fact,
    samples: int = 64
) -> None:
    """Raise if a fact's step and its stated ANF disagree on sampled values of its block.

    The residue makes a fact's ANF harmless, but not a step that computes
    something other than that ANF. A `LinearFact` reads its ANF from its step,
    so only the others are sampled; the samples are fixed, so a fact either
    always passes or always fails.
    """
    if isinstance(fact, LinearFact):
        return

    words = PythonWords(max(fact.scratch, 1))
    anfs = fact.anf()
    sampler = random.Random(fact.width)
    for _ in range(samples):
        block = sampler.getrandbits(fact.width)
        state = {fact.low + k: block >> k & 1 for k in range(fact.width)}
        stepped = fact.step(words.constant(block)).value

        for k, anf in enumerate(anfs):
            # the ANF's value: the parity of the terms whose variables are all 1
            value = sum(all(state.get(v, 0) for v in term) for term in anf) & 1
            if value != stepped >> k & 1:
                raise ValueError(
                    f"{fact!r}: its step and its ANF disagree at bit {fact.low + k} "
                    f"of the block {block:#x}"
                )


def plan(
    functions: Sequence[BooleanFunction],
    facts: Sequence[Fact],
    gate_budget: int
) -> PackedProgram | None:
    """The packed form of an update, or None when it is not worth building.

    :param functions: Bit `i`'s next value is `functions[i]` of the current state.
    :type functions: Sequence[BooleanFunction]
    :param facts: What the family reports about blocks of bits.
    :type facts: Sequence[Fact]
    :param gate_budget: The most residue gates worth having, from the cost of
        the update's byte program, which the packed form must beat.
    :type gate_budget: int
    :return: The packed program; None when there are no facts, when a bit's ANF
        is too large to compute, or when the residue needs more gates than the
        budget.
    :rtype: PackedProgram | None
    :raises ValueError: If the facts' blocks overlap or leave the state, or a
        fact's step does not compute the ANF it states.
    """
    size = len(functions)
    if not facts:
        return None

    _check_blocks(facts, size)
    for fact in facts:
        _check_anf(fact)

    claimed: dict[int, BooleanANF] = {}
    for fact in facts:
        for k, anf in enumerate(fact.anf()):
            claimed[fact.low + k] = anf

    # the residue: what each bit's function adds to its fact's ANF
    residue: list[BooleanFunction] = []
    residue_bits: list[int] = []
    for bit, function in enumerate(functions):
        actual = BooleanANF.from_BooleanFunction(function)
        if len(actual) > MAX_ANF_TERMS:
            return None

        difference = actual ^ claimed.get(bit, BooleanANF())
        if len(difference):
            residue.append(difference.to_BooleanFunction())
            residue_bits.append(bit)

    try:
        program = Lowering.lower(Lowering.choose_functions(residue, True), 0)
    except Lowering.Unsupported:
        return None

    if program.width > size or program.gate_count > gate_budget:
        return None
    return PackedProgram(size, tuple(facts), program, tuple(residue_bits))
