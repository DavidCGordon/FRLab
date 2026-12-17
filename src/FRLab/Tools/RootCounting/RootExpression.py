"""Root expressions: which roots a register's output sequence can have.

Theory: `docs/theory/linear-complexity/Root Expressions and LC Estimation.md`
and its parts, and `Root Multiplicities and Jordan Decomposition.md`. An
expression is held as one array, a table of weights and Jordan lengths
(`WeightTables.py`), one row per term; it passes into a `numba.njit` function
and is added and multiplied there (`NumbaProfiles.py`).
"""
from collections.abc import Iterable, Mapping
from math import gcd, lcm
from typing import Self

import numpy as np

from FRLab.Reporting import get_logger

from FRLab.Tools.RootCounting.Combinatorics import binsum, powerset
from FRLab.Tools.RootCounting.EvaluationFunctions import pessimistic_expected_value
from FRLab.Tools.RootCounting.JordanSet import JordanSet
from FRLab.Tools.RootCounting.OverlappingRectangle import rectangle_solve
from FRLab.Tools.RootCounting.WeightTables import (
    ABSENT,
    LENGTHS,
    expression_add,
    expression_extend,
    expression_multiply,
    expression_of,
)

log = get_logger(__name__)


def _coprime_groups(basis):
    """Group the field degrees of a basis into classes connected by a common factor.

    Two degrees are linked when their gcd exceeds 1; the groups are the connected
    components of that relation. Fields in different groups have pairwise coprime
    degrees, so products across groups are injective (Proposition 3); within a
    group they need not be.

    :param basis: Field degrees, as filed in the basis table.
    :type basis: tuple[int, ...]
    :return: Lists of positions into `basis`, one list per group.
    :rtype: list[list[int]]
    """
    parent = list(range(len(basis)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            if gcd(basis[i], basis[j]) > 1:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(basis)):
        root = find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(i)
    return list(groups.values())


def _group_room(basis, group, pessimistic):
    """How many roots the products over one group of fields can take at most.

    The multiplicative groups GF(2^e)^* of the group's fields generate, inside
    the cyclic group GF(2^L)^* (L the lcm of the degrees), the subgroup of order
    lcm(2^e - 1), and every product lies in it. This holds whatever primitive
    polynomials the fields come from. A bound through exponent weights (a ball)
    would need the fields' generators to be compatible across the embeddings,
    which a CMPR's independently chosen blocks are not.

    The pessimistic version applies the same statistical model as
    `pessimistic_expected_value`: the root 1 is left out, and the count is
    scaled by (1 - 2^-L)^2.

    :param basis: Field degrees of the term.
    :type basis: tuple[int, ...]
    :param group: Positions into `basis` of one group (`_coprime_groups`).
    :type group: list[int]
    :param pessimistic: Whether to apply the statistical model.
    :type pessimistic: bool
    :return: The bound for the group.
    :rtype: int | float
    """
    order = lcm(*(2**basis[i] - 1 for i in group))
    if not pessimistic:
        return order
    degree = lcm(*(basis[i] for i in group))
    return (order - 1) * (2**degree - 1)**2 / 2**(2 * degree)


def _capped_basis_count(basis, rectangles, pessimistic):
    """Bound the count of one filed basis whose degrees are not pairwise coprime.

    `rectangle_solve` measures the union of the terms as boxes, which treats
    every tuple of roots as a different product. When degrees share a factor,
    different tuples can give the same product. Two further bounds hold
    regardless:
    * the sum over terms of each term's Jordan length times, per group of
      fields sharing a factor, the smaller of the group's box and its room
      (`_group_room`), groups multiplying since their degrees are coprime;
    * the largest Jordan length times the room of every group.

    The smallest of the three is returned.

    :param basis: Field degrees of the basis.
    :type basis: tuple[int, ...]
    :param rectangles: The filed terms: Jordan length first, then one count per field.
    :type rectangles: list[tuple]
    :param pessimistic: Whether the counts follow the statistical model (`lower`).
    :type pessimistic: bool
    :return: The capped count.
    :rtype: int | float
    """
    groups = _coprime_groups(basis)
    room = [_group_room(basis, group, pessimistic) for group in groups]
    per_term = 0
    for counts in rectangles:
        size = counts[0]
        for group, group_room in zip(groups, room):
            box = 1
            for i in group:
                box *= counts[i + 1]
            size *= min(box, group_room)
        per_term += size
    whole = max(counts[0] for counts in rectangles)
    for group_room in room:
        whole *= group_room
    return min(rectangle_solve(rectangles), per_term, whole)


def _warn_not_coprime(bases):
    log.warning(
        "Root expression has products over fields whose degrees are not "
        "pairwise coprime (%s); they are counted with min(box, the subgroup the "
        "fields generate), which is safe but may be loose.",
        ", ".join(str(b) for b in sorted(set(bases))),
    )


def is_embedded_subset(a,b):
    a_keyset = set(a.roots.keys())
    b_keyset = set(b.roots.keys())

    # there should be a strict subset relationship on keys:
    if not a_keyset.issubset(b_keyset):
        return False

    # all shared keys should have A <= B .
    for k in b_keyset.intersection(a_keyset):
        if a.roots[k] > b.roots[k]:
            return False

    # all non shared keys should be maximum (for each pair (b,c), b should equal c).
    for k in (b_keyset - a_keyset):
        if b.roots[k] != k:
            return False

    # if all conditions pass, return true
    return True


def is_root_subset(a,b):
    # all counts in A must be <= B to be a subset.
    for k in a.roots:
        if a.roots[k] > b.roots[k]:
            return False
    return True


_WORD = 2**64 - 1


def _length_bits(lengths: Iterable[int]) -> int:
    """A set of Jordan lengths as the integer with bit `m` set for each length `m` in it.

    :param lengths: The lengths; a `range` of consecutive lengths is read without listing it.
    :type lengths: Iterable[int]
    :return: The integer.
    :rtype: int
    :raises ValueError: If a length is below 1.
    """
    if isinstance(lengths, range) and lengths.step == 1:
        if lengths.start < 1:
            raise ValueError(f"a Jordan length is at least 1, not {lengths.start}")
        return (1 << lengths.stop) - (1 << lengths.start)

    if not isinstance(lengths, (set, frozenset, list, tuple, range)):
        # read once, so that an iterator is not used up by min()
        lengths = list(lengths)
    if min(lengths) < 1:
        raise ValueError(f"a Jordan length is at least 1, not {min(lengths)}")

    # few lengths: a bit at a time
    if len(lengths) <= 64:
        bits = 0
        for length in lengths:
            bits |= 1 << int(length)
        return bits

    # many: as flags, packed into bytes
    flags = np.zeros(max(lengths) + 1, np.uint8)
    flags[np.fromiter(lengths, np.int64, len(lengths))] = 1
    return int.from_bytes(np.packbits(flags, bitorder="little").tobytes(), "little")


def _signed(word: int) -> int:
    """A 64-bit word as the `int64` with the same bits, which is how a table holds Jordan lengths."""
    return word - 2**64 if word >= 2**63 else word


class RootExpression:
    """An upper bound on the roots of a sequence, which bounds its linear complexity.

    A sequence over GF(2) that satisfies a linear recurrence is a sum of
    exponentials at its roots, as the Fibonacci numbers are by Binet's formula,
    and its linear complexity is the number of roots present, each counted
    with its Jordan length (Root Expressions and Coset Classes; Root
    Multiplicities and Jordan Decomposition). A root expression is a sum of
    terms that together contain every root the sequence can have. A term is a
    product of coset classes <e . w>, one for each field degree `e` it
    involves, the roots of GF(2^e) of coset weight from 1 to `w`, together
    with a set of Jordan lengths; the term with no field is the root 1.

    Sums and products follow the five root-expression propositions. A product
    of two terms adds their weights field by field, up to the field's degree
    (Proposition 2), and takes the Jordan lengths of the tensor products of
    their lengths. In a sum, a term gives up a Jordan length that a term over
    the same fields with every weight at least as large also records, since
    that term already counts the same roots with that length; a term left
    with no length is dropped. So for each length, the terms over one set of
    fields that record it are pairwise incomparable. Two expressions are
    equal when they have the same terms with the same lengths.

    An expression does not change once made: `+`, `^`, `*`, `&`, `~` and
    `extend` return new expressions. `root_table` gives the terms as
    `JordanSet` objects.

    :param root_table: The terms, as sets of `JordanSet` filed under the sorted
        tuple of their field degrees. The terms are filed by their own fields,
        whatever key they are given under.
    :type root_table: Mapping[tuple[int, ...], Iterable[JordanSet]]
    :raises ValueError: If a weight is negative or a Jordan length is below 1.
    """

    __slots__ = ("_counted", "_table")

    def __init__(self,
        root_table: Mapping[tuple[int, ...], Iterable[JordanSet]]
    ) -> None:
        terms = [term for filed in root_table.values() for term in filed if term.mults]
        space = sorted({int(degree) for term in terms for degree in term.roots})
        if space and space[0] < 1:
            raise ValueError(f"the degree of a field is at least 1, not {space[0]}")
        column = {degree: i for i, degree in enumerate(space)}

        recorded = [_length_bits(term.mults) for term in terms]
        # as few words as hold the largest length m, which is bit m:
        # m // 64 + 1 of them
        words = (max((bits.bit_length() for bits in recorded), default=1) + 63) // 64

        rows = [space + [LENGTHS] * words]
        for term, bits in zip(terms, recorded, strict=True):
            # weights, capped at the field's degree
            row = [ABSENT] * len(space)
            for degree, weight in term.roots.items():
                if weight < 0:
                    raise ValueError(f"the class of degree {degree} has the negative weight {weight}")
                row[column[degree]] = min(int(weight), int(degree))

            # then lengths
            if words == 1:
                row.append(_signed(bits))
            else:
                row.extend(np.frombuffer(bits.to_bytes(8 * words, "little"), "<i8").tolist())
            rows.append(row)

        table = np.array(rows, np.int64)
        # one term is a table as it stands
        self._table = expression_of(table) if len(terms) > 1 else table
        self._counted: list[tuple[list[tuple[int, int]], int]] | None = None

    @classmethod
    def _from_table(cls, table: np.ndarray) -> Self:
        """The expression of a table already in its one form (`WeightTables.py`)."""
        expression = cls.__new__(cls)
        expression._table = table
        expression._counted = None
        return expression

    def _unpacked(self) -> tuple[list[int], list[tuple[list[int], int]]]:
        """The field degrees, and each term as its weights on them and its Jordan lengths as the bits of one integer."""
        table = self._table
        header = table[0].tolist()
        width = len(header)
        while width and header[width - 1] == LENGTHS:
            width -= 1

        # the lengths: one word read unsigned, or several joined into one integer
        weights = table[1:, :width].tolist()
        if width + 1 == len(header):
            recorded = [word & _WORD for word in table[1:, width].tolist()]
        else:
            recorded = [int.from_bytes(row.astype("<i8").tobytes(), "little") for row in table[1:, width:]]

        return header[:width], list(zip(weights, recorded, strict=True))

    def _rows(self) -> list[tuple[list[tuple[int, int]], int]]:
        """Each term as its (degree, weight) pairs, by degree, and its largest Jordan length."""
        counted = self._counted
        if counted is None:
            space, terms = self._unpacked()
            counted = [
                (
                    [(degree, weight) for degree, weight in zip(space, weights, strict=True) if weight >= 0],
                    bits.bit_length() - 1
                )
                for weights, bits in terms
            ]
            self._counted = counted
        return counted

    def _term_table(self) -> dict[tuple[int, ...], list[JordanSet]]:
        """The terms as new `JordanSet` objects, filed by field degrees, in the order of the table."""
        space, terms = self._unpacked()
        filed: dict[tuple[int, ...], list[JordanSet]] = {}
        for weights, bits in terms:
            roots = {degree: weight for degree, weight in zip(space, weights, strict=True) if weight >= 0}

            # the lengths: bit by bit when few, else unpacked from bytes
            if bits.bit_length() <= 256:
                lengths = {length for length in range(bits.bit_length()) if (bits >> length) & 1}
            else:
                flags = np.frombuffer(bits.to_bytes(bits.bit_length() // 8 + 1, "little"), np.uint8)
                lengths = set(np.flatnonzero(np.unpackbits(flags, bitorder="little")).tolist())

            field_tuple = tuple(roots)
            if field_tuple not in filed:
                filed[field_tuple] = []
            filed[field_tuple].append(JordanSet(roots, lengths))

        return filed

    @property
    def root_table(self) -> dict[tuple[int, ...], set[JordanSet]]:
        """The terms, as sets of `JordanSet` filed under the sorted tuple of their field degrees.

        :return: The terms; changing the table does not change the expression.
        :rtype: dict[tuple[int, ...], set[JordanSet]]
        """
        return {field_tuple: set(terms) for field_tuple, terms in self._term_table().items()}

    def __len__(self) -> int:
        return self._table.shape[0] - 1

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RootExpression):
            return NotImplemented
        # a table has one form, so equal expressions have equal tables
        return np.array_equal(self._table, other._table)

    def __hash__(self) -> int:
        return hash((self._table.shape, self._table.tobytes()))

    def extend(self, extension_jordan_set: JordanSet) -> "RootExpression":
        """Add a block's own roots, one Jordan length above any term that already contains them.

        This is the step "composition + <s . 1>" of the CMPR algorithm (How
        Root Expressions Are Propagated): the block's resolvent meets a root
        of its chaining input that is also one of its own a second time, so
        the roots of `extension_jordan_set` get one more than the largest
        Jordan length of a term that contains all of them.

        :param extension_jordan_set: The block's own class; its lengths are not read.
        :type extension_jordan_set: JordanSet
        :return: The extended expression.
        :rtype: RootExpression
        """
        roots = extension_jordan_set.roots
        degrees = sorted(roots)
        if degrees and degrees[0] < 1:
            raise ValueError(f"the degree of a field is at least 1, not {degrees[0]}")
        for degree in degrees:
            if roots[degree] < 0:
                raise ValueError(f"the class of degree {degree} has the negative weight {roots[degree]}")

        # the one term as a table; its length column is not read
        own = np.array([
            [*degrees, LENGTHS],
            [*(min(int(roots[degree]), degree) for degree in degrees), 0],
        ], np.int64)
        return RootExpression._from_table(expression_extend(self._table, own))

    def __str__(self) -> str:
        outstr = "{\n"
        for field_tuple, terms in self._term_table().items():
            outstr += f"{field_tuple}: " + " + ".join(str(term) for term in terms)
            outstr += "\n"
        outstr += "}"
        return outstr

    def __copy__(self) -> Self:
        # the table is never written to, so the copy shares it
        copy = type(self)._from_table(self._table)
        copy._counted = self._counted
        return copy

    def __deepcopy__(self, memo: dict) -> Self:
        return self.__copy__()

    def __xor__(self, other: "RootExpression") -> "RootExpression": return self.__add__(other)
    def __add__(self, other: "RootExpression") -> "RootExpression":
        """The union of the two expressions' roots (Proposition 4), each with the Jordan lengths either records."""
        if not isinstance(other, RootExpression):
            return NotImplemented
        return RootExpression._from_table(expression_add(self._table, other._table))

    def __and__(self, other: "RootExpression") -> "RootExpression": return self.__mul__(other)
    def __mul__(self, other: "RootExpression") -> "RootExpression":
        """The products of a root of each expression (Propositions 2 and 3), with the Jordan lengths of the products."""
        if not isinstance(other, RootExpression):
            return NotImplemented
        return RootExpression._from_table(expression_multiply(self._table, other._table))

    @classmethod
    def logical_one(cls) -> "RootExpression":
        """The constant sequence 1: the root 1 alone, with Jordan length 1."""
        return RootExpression._from_table(np.array([[LENGTHS], [2]], np.int64))

    @classmethod
    def logical_zero(cls) -> "RootExpression":
        """The zero sequence, which has no root."""
        return RootExpression._from_table(np.array([[LENGTHS]], np.int64))

    def __invert__(self) -> "RootExpression": return self ^ RootExpression.logical_one()


    """
    Evaluation
    """

    def upper(self) -> int:
        """Upper bound on the linear complexity: the number of roots the expression allows.

        When the field degrees of a basis are pairwise coprime this is the size of
        the union of the terms' root sets (see docs/theory/linear-complexity/root-expressions-and-lc-estimation/
        Estimating Linear Complexity.md, Counting a Root Expression). When
        they are not, distinct tuples can give the same product, and the box count
        overstates the term. For such a basis a warning is logged and the count
        is capped by `_capped_basis_count`: per term at the smaller of its box and
        the subgroup its fields generate. The caps hold whatever polynomials the
        fields come from, so the result stays an upper bound; how tight it is in
        between is not known.

        :return: The upper bound.
        :rtype: int
        """
        # initialize values
        linear_complexity = 0
        basis_table = {}

        # Assume any embedded sets are present:
        #  - this means no cleaning is necessary
        #  - but each embedded term might needs to be added to multiple entries in the basis table.
        #       - because the roots span across several subfields.
        for roots, max_mult in self._rows():
            # - All bases where b == c (contains the 1 coset)
            full = []
            # - All bases where b != c (no embedded sets)
            partial = []

            # Add each (b,c) pair to the right list:
            for b,c in roots:
                if b == c: full.append((b,binsum(b,c-1)))
                else: partial.append((b,binsum(b,c)))

            # Use the full list to distribute embedded sets to appropriate entries
            #   - every subset of bases in the full list represents a valid subfield
            for modifier in powerset(full):
                pairs = sorted(list(modifier) + partial)
                basis = tuple([x[0] for x in pairs])
                counts = tuple([max_mult] + [x[1] for x in pairs])

                if basis in basis_table:
                    basis_table[basis].append(counts)
                else:
                    basis_table[basis] = [counts]

        # evaluate the basis table using hyperrec algorithm
        not_coprime = []
        for basis, x in basis_table.items():
            if len(_coprime_groups(basis)) < len(basis):
                not_coprime.append(basis)
                linear_complexity += _capped_basis_count(basis, x, pessimistic=False)
            else:
                linear_complexity += rectangle_solve(x)
        if not_coprime:
            _warn_not_coprime(not_coprime)
        return linear_complexity


    def lower(self) -> float:
        """Statistical lower estimate of the linear complexity (not a bound).

        Each class is counted by `pessimistic_expected_value`, which leaves out
        the root 1 and scales by the chance that a coset survives. For a basis
        whose degrees are not pairwise coprime, the count is capped as in
        `upper` (`_capped_basis_count`), with the subgroup's room given the same
        statistical treatment. The two estimates then use the same caps, so the
        lower estimate does not exceed the upper bound on such a basis. The
        warning is left to `upper`, which is called alongside.

        :return: The estimate.
        :rtype: float
        """
        # initalize values:
        linear_complexity = 0
        basis_table = {}

        # add each term into the basis table.
        for roots, max_mult in self._rows():
            pairs = sorted([
                (b,pessimistic_expected_value(b,c))
                for b,c in roots
            ])

            basis = tuple([x[0] for x in pairs])
            counts = tuple([max_mult] + [x[1] for x in pairs])

            if basis in basis_table:
                basis_table[basis].append(counts)
            else:
                basis_table[basis] = [counts]

        # solve basis table using hyperrec algorithm:
        for basis, rectangle_list in basis_table.items():
            if len(_coprime_groups(basis)) < len(basis):
                linear_complexity += _capped_basis_count(basis, rectangle_list, pessimistic=True)
            else:
                linear_complexity += rectangle_solve(rectangle_list)
        return linear_complexity


# registers the numba types of both classes; at the end, because it imports this module
import FRLab.Tools.RootCounting.NumbaProfiles  # noqa: F401
