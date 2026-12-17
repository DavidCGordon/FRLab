"""Facts a register family reports about its update, and the words they compute with.

A family does not generate code. It reports, through
`FeedbackFunction.compilation_facts`, what it knows about a block of its bits
in a form that says nothing about instructions: "bits 0 to 22 shift toward bit
0, with these taps", "bits 8 to 15 are multiplied by U modulo P", "bits 0 to 23
count upward". `Compilation` turns each fact into code on the packed layout,
where the block is one machine word (or a few) and the fact is a handful of
word operations instead of a gate per bit
(docs/architecture/compilation/compilation-design/Strategies for Linear Registers.md).

**A fact is never trusted.** Each fact gives the algebraic normal form of every
bit it computes (`Fact.anf`). Before a fact is used, `Packed.plan` compares
that ANF with the ANF of the bit's function in `fn_list`, and compiles their
sum, the *residue*, gate by gate beside the fact. The kernel computes the fact
XOR the residue, which is exactly the bit's function whatever the fact says:
a fact that is wrong, or describes `fn_list` as it was before a change, costs
speed and never correctness. A CMPR's chaining is such a residue, on purpose:
its blocks report the product, and the chaining is whatever is left.

**Writing a fact.** A fact computes its block's next value from the current
one with the operators of a `Word`: `^ & | + -`, shifts by a constant,
`parity()` and `reverse(width)`. The same `step` is run by the LLVM backend,
which emits an instruction per operator, and by `PythonWords`, which computes
on Python integers. A `LinearFact` takes its ANF from the latter, by stepping
each unit vector, so a linear fact needs only `step`; a nonlinear one, such as
`Increment`, also writes `anf` down. These are the tools a family outside the
library uses too: subclass `LinearFact` or `Fact`, and return instances from
`compilation_facts`.
"""
from dataclasses import dataclass
from typing import Any

from FRLab.BooleanLogic.BooleanANF import BooleanANF


class Word:
    """A value of the word program a fact's `step` builds: an unsigned integer of the builder's width.

    The operators record an operation with the builder that made the word and
    return the result. An `int` operand is a constant. Arithmetic is modulo
    `2**bits`, as on the machine, so `-(w & 1)` is the word of all ones when
    bit 0 of `w` is set and 0 otherwise.

    :ivar builder: The builder the value belongs to.
    :vartype builder: Any
    :ivar value: What the builder knows the value by: an `int` for
        `PythonWords`, the name of an LLVM value for the LLVM backend.
    :vartype value: Any
    """
    __slots__ = ("builder", "value")

    def __init__(self,
        builder: Any,
        value: Any
    ) -> None:
        self.builder = builder
        self.value = value

    def _word(self, other: "Word | int") -> "Word":
        return other if isinstance(other, Word) else self.builder.constant(other)

    def __xor__(self, other: "Word | int") -> "Word":
        return self.builder.binary("xor", self, self._word(other))

    def __and__(self, other: "Word | int") -> "Word":
        return self.builder.binary("and", self, self._word(other))

    def __or__(self, other: "Word | int") -> "Word":
        return self.builder.binary("or", self, self._word(other))

    def __add__(self, other: "Word | int") -> "Word":
        return self.builder.binary("add", self, self._word(other))

    def __sub__(self, other: "Word | int") -> "Word":
        return self.builder.binary("sub", self, self._word(other))

    __rxor__ = __xor__
    __rand__ = __and__
    __ror__ = __or__
    __radd__ = __add__

    def __rsub__(self, other: int) -> "Word":
        return self.builder.binary("sub", self._word(other), self)

    def __neg__(self) -> "Word":
        return self.builder.binary("sub", self.builder.constant(0), self)

    def __lshift__(self, places: int) -> "Word":
        return self.builder.shift("shl", self, places)

    def __rshift__(self, places: int) -> "Word":
        return self.builder.shift("lshr", self, places)

    def parity(self) -> "Word":
        """The XOR of all the word's bits, as the word 0 or 1."""
        return self.builder.parity(self)

    def reverse(self, width: int) -> "Word":
        """The low `width` bits in reverse order: bit `k` goes to bit `width - 1 - k`.

        Bits from `width` up are dropped, and the result's bits from `width` up are 0.
        """
        return self.builder.reverse(self, width)

    def highest_bit(self) -> "Word":
        """The word's highest set bit alone, $`2^{\\lfloor \\log_2 w \\rfloor}`$; the word must not be 0."""
        return self.builder.highest_bit(self)


class PythonWords:
    """A builder that computes a word program on Python integers, at once.

    It is the reference meaning of every operation, and what a `LinearFact`
    derives its ANF with.

    :ivar bits: The width of every word.
    :vartype bits: int
    """

    def __init__(self, bits: int) -> None:
        self.bits = bits
        self._mask = (1 << bits) - 1

    def constant(self, value: int) -> Word:
        return Word(self, value & self._mask)

    def binary(self,
        op: str,
        a: Word,
        b: Word
    ) -> Word:
        x, y = a.value, b.value
        result = {"xor": x ^ y, "and": x & y, "or": x | y, "add": x + y, "sub": x - y}[op]
        return Word(self, result & self._mask)

    def shift(self,
        op: str,
        a: Word,
        places: int
    ) -> Word:
        result = a.value << places if op == "shl" else a.value >> places
        return Word(self, result & self._mask)

    def parity(self, a: Word) -> Word:
        return Word(self, a.value.bit_count() & 1)

    def reverse(self,
        a: Word,
        width: int
    ) -> Word:
        bits = a.value & ((1 << width) - 1)
        return Word(self, int(format(bits, f"0{width}b")[::-1], 2) if width else 0)

    def highest_bit(self, a: Word) -> Word:
        if not a.value:
            raise ValueError("the highest bit of 0 is not defined")
        return Word(self, 1 << (a.value.bit_length() - 1))


def _block_mask(width: int) -> int:
    return (1 << width) - 1


@dataclass(frozen=True)
class Fact:
    """What a family knows about the next value of one block of bits.

    The block is the bits `low` to `low + width - 1` of the state, read as the
    word $`b = \\sum_{k} v_{low + k} 2^k`$; `step` computes its next value from
    $`b`$ alone. Blocks of the facts of one update do not overlap.

    :ivar low: The first state bit of the block.
    :vartype low: int
    :ivar width: The number of bits in the block.
    :vartype width: int
    """
    low: int
    width: int

    @property
    def scratch(self) -> int:
        """The width of the words `step` needs: at least `width`, more where an intermediate value is wider."""
        return self.width

    def step(self, block: Word) -> Word:
        """The block's next value; bits from `width` up are ignored.

        :param block: The block's current value, in a word of `scratch` bits or more.
        :type block: Word
        :return: The next value.
        :rtype: Word
        """
        raise NotImplementedError

    def anf(self) -> list[BooleanANF]:
        """The ANF of each bit's next value, over the state's bits.

        :return: For each `k < width`, the ANF of bit `low + k`'s next value,
            whose variables are state bit indices.
        :rtype: list[BooleanANF]
        """
        raise NotImplementedError


class LinearFact(Fact):
    """A fact whose `step` is an affine map over GF(2): its ANF is read off its columns.

    With $`e_j`$ the block with only bit $`j`$ set, bit $`k`$ of the next value is
    $`c_k \\oplus \\bigoplus_j a_{kj} v_{low+j}`$, where $`c = \\mathrm{step}(0)`$ and
    $`a_{kj}`$ is bit $`k`$ of $`\\mathrm{step}(e_j) \\oplus c`$. This holds only for
    an affine `step`, which is what subclassing this class asserts; if it does
    not hold, the ANF is wrong, the residue absorbs the difference, and the
    kernel stays exact.
    """

    def anf(self) -> list[BooleanANF]:
        words = PythonWords(max(self.scratch, 1))
        mask = _block_mask(self.width)
        constant = self.step(words.constant(0)).value & mask
        columns = [(self.step(words.constant(1 << j)).value & mask) ^ constant for j in range(self.width)]

        # bit k: the columns with bit k set, and the constant's bit k
        anfs = []
        for k in range(self.width):
            terms = [[self.low + j] for j in range(self.width) if columns[j] >> k & 1]
            if constant >> k & 1:
                terms.append([])
            anfs.append(BooleanANF(terms))
        return anfs


@dataclass(frozen=True)
class Shift(LinearFact):
    """A shift toward the block's bit 0, with Galois taps and Fibonacci feedback.

    The next value is

    .. math::

        b' = (b \\gg 1) \\oplus (T \\wedge -(b \\wedge 1)) \\oplus (\\operatorname{parity}(b \\wedge J) \\ll (w-1)),

    $`w`$ the width: each bit takes the bit above it; bit 0 leaving the block
    is added to the bits set in the tap word $`T`$ (a Galois LFSR); and the top
    bit receives the parity of the bits set in the feedback word $`J`$ (a
    Fibonacci LFSR). Either word may be 0.

    :ivar taps: $`T`$, the bits bit 0 is added to.
    :vartype taps: int
    :ivar feedback: $`J`$, the bits whose parity enters the top bit.
    :vartype feedback: int
    """
    taps: int = 0
    feedback: int = 0

    def step(self, block: Word) -> Word:
        result = block >> 1
        if self.taps:
            result = result ^ (-(block & 1) & self.taps)
        if self.feedback:
            result = result ^ ((block & self.feedback).parity() << (self.width - 1))
        return result


def _degree(polynomial: int) -> int:
    return polynomial.bit_length() - 1


@dataclass(frozen=True)
class Product(LinearFact):
    """Multiplication by a fixed polynomial modulo another, in $`\\mathbb{F}_2[x]/P`$.

    The block is the polynomial $`s(x) = \\sum_k v_{low+k} x^k`$, and its next
    value is $`U s \\bmod P`$, where $`P`$ has degree `width`. Polynomials are
    given as words, bit $`k`$ the coefficient of $`x^k`$.

    The product $`U s`$ is the XOR of $`s \\ll j`$ over the bits $`j`$ of $`U`$.
    It is reduced by folding: writing it as $`l + x^w h`$, with $`l`$ its low
    $`w`$ bits, $`P' = P - x^w \\equiv x^w`$ gives $`l + P' h`$, of lower degree
    when $`\\deg P' < w`$, and the fold repeats until the high part is empty.
    When that would take more operations than one masked XOR per column of the
    map, the map is applied by its columns $`x^j U \\bmod P`$ instead.

    :ivar multiplier: $`U`$, of degree below `width`.
    :vartype multiplier: int
    :ivar modulus: $`P`$, of degree exactly `width`.
    :vartype modulus: int
    """
    multiplier: int = 2
    modulus: int = 0

    def __post_init__(self) -> None:
        if _degree(self.modulus) != self.width:
            raise ValueError(
                f"the modulus has degree {_degree(self.modulus)}, and the block {self.width} bits"
            )
        if _degree(self.multiplier) >= self.width:
            raise ValueError("the multiplier's degree must be below the block's width")

    @property
    def scratch(self) -> int:
        return self.width + max(_degree(self.multiplier), 0) + 1

    def _folds(self) -> list[int]:
        """The degree bound of the high part before each fold."""
        tail = self.modulus ^ (1 << self.width)
        high = max(_degree(self.multiplier), 0)
        folds = []
        while high > 0:
            folds.append(high)
            high = high + max(_degree(tail), 0) - self.width
        return folds

    def _fold_cost(self) -> int:
        tail_terms = (self.modulus ^ (1 << self.width)).bit_count()
        return 2 * self.multiplier.bit_count() + sum(
            3 if high == 1 else 2 * tail_terms + 3 for high in self._folds())

    def _columns(self) -> list[int]:
        columns = []
        column = self.multiplier
        for _ in range(self.width):
            columns.append(column)
            column <<= 1
            if column >> self.width & 1:
                column ^= self.modulus
        return columns

    def step(self, block: Word) -> Word:
        block = block & _block_mask(self.width)

        # folding costs more than the map's columns: apply the columns
        if self._fold_cost() > 4 * self.width:
            result = block.builder.constant(0)
            for j, column in enumerate(self._columns()):
                if column:
                    result = result ^ (-((block >> j) & 1) & column)
            return result

        # the product U s, unreduced
        product = block.builder.constant(0)
        for j in range(self.multiplier.bit_length()):
            if self.multiplier >> j & 1:
                product = product ^ (block << j)

        # reduce by folding the high part with P' = P - x^w
        tail = self.modulus ^ (1 << self.width)
        for high_degree in self._folds():
            high = product >> self.width
            product = product & _block_mask(self.width)
            if high_degree == 1:
                # the high part is one bit: add P' when it is set
                product = product ^ (-high & tail)
            else:
                for j in range(tail.bit_length()):
                    if tail >> j & 1:
                        product = product ^ (high << j)

        return product


@dataclass(frozen=True)
class Increment(Fact):
    """A counter: the block, read as a binary number, plus 1 modulo $`2^w`$.

    With `reversed`, the block's top bit is the least significant digit, as in
    `TFunction`: the number is $`\\sum_k v_{low+w-1-k} 2^k`$. Digit $`k`$
    (counting from the least significant) becomes
    $`d_k \\oplus \\prod_{j<k} d_j`$, the carry into it being the AND of every
    digit below, and digit 0 becomes $`d_0 \\oplus 1`$.

    :ivar reversed: Whether the block's top bit is the least significant digit.
    :vartype reversed: bool
    """
    reversed: bool = False

    @property
    def scratch(self) -> int:
        return self.width + 1

    def _bit(self, digit: int) -> int:
        return self.low + (self.width - 1 - digit if self.reversed else digit)

    def step(self, block: Word) -> Word:
        if not self.reversed:
            return block + 1

        # adding 1 with the top bit least significant turns the run of ones at
        # the top to zeros and the zero below it to one: every bit from the
        # highest zero up flips
        mask = (1 << self.width) - 1

        # or-ing in bit 0 makes the all-ones block flip every bit, to 0, and
        # changes nothing else, since a highest zero at bit 0 flips every bit too
        zeros = ((block ^ mask) & mask) | 1
        return block ^ (-zeros.highest_bit() & mask)

    def anf(self) -> list[BooleanANF]:
        anfs: list[BooleanANF | None] = [None] * self.width
        for digit in range(self.width):
            carry = [self._bit(j) for j in range(digit)]
            anfs[self._bit(digit) - self.low] = BooleanANF([[self._bit(digit)], carry])
        return anfs  # type: ignore[return-value]


def polynomial_word(coefficients: Any) -> int:
    """The word of a coefficient list: bit `k` is the coefficient of $`x^k`$.

    :param coefficients: The coefficients, lowest degree first.
    :type coefficients: Sequence[int]
    :return: The word.
    :rtype: int
    """
    return sum(1 << k for k, c in enumerate(coefficients) if c)

