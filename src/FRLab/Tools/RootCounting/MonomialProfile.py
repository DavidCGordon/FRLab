"""Monomial profiles: which monomials the ANF of a register's bit can contain.

Theory: `docs/theory/linear-complexity/Monomial Profile Theory.md`. A profile
is held as one array, a table of weights (`WeightTables.py`), one row per term; it
passes into a `numba.njit` function and is added and multiplied there
(`NumbaProfiles.py`).
"""
from collections.abc import Iterable
from itertools import combinations, cycle, product, tee
from typing import Any, Self

import numpy as np

from FRLab.BooleanLogic import AND, CONST, VAR, XOR
from FRLab.BooleanLogic.BooleanFunction import BooleanFunction

from FRLab.Tools.RootCounting.Combinatorics import binsum, choose
from FRLab.Tools.RootCounting.OverlappingRectangle import rectangle_solve
from FRLab.Tools.RootCounting.WeightTables import (
    ABSENT,
    profile_add,
    profile_multiply,
    profile_of,
)


# A list of Blocks, and the corresponding weight
# Completely ignores constants (I hope that works)
class TermSet:
    def __init__(self,totals,counts):
        self.totals = totals
        self.counts = counts

    def __copy__(self):
        return TermSet(
            {k:v for k,v, in self.totals.items()},
            {k:v for k,v, in self.counts.items()}
        )

    def __mul__(self,other):
        output = TermSet({},{})
        for block_id in self.totals:
            if block_id in output.totals:
                output.counts[block_id] += self.counts[block_id]
            else:
                output.counts[block_id] = self.counts[block_id]
                output.totals[block_id] = self.totals[block_id]

        for block_id in other.totals:
            if block_id in output.totals:
                output.counts[block_id] += other.counts[block_id]
            else:
                output.counts[block_id] = other.counts[block_id]
                output.totals[block_id] = other.totals[block_id]

        # reduce the counts in each multiplication
        for block_id in output.totals:
            output.counts[block_id] = min(output.counts[block_id],output.totals[block_id])

        return output

    def __str__(self):
        # Largest block first; blocks of equal size by number, so that equal
        # terms always print alike.
        order = sorted(self.totals.keys(), key = lambda x: (-self.totals[x], x))
        return  "<" +  ", ".join(
            f"{block_id}:{self.counts[block_id]}/{self.totals[block_id]}" for block_id in order
        ) + ">"


def is_monomial_subset(a,b):
    # Don't exclude terms with smaller bases:
    # Because a termset represents terms with at least 1 variable (1 up to count)
    # but not zero, you can't have a term with a larger basis consume the smaller
    # ones without losing track of those monomials.
    if a.totals.keys() != b.totals.keys():
        return False

    # all counts in A must be < B to be a subset.
    for block_id in a.totals:
        compare_value = b.counts[block_id] if block_id in b.counts else 0
        if a.counts[block_id] > compare_value:
            return False
    return True


class MonomialProfile:
    """An upper bound on the monomials of a Boolean function of a register's state.

    A profile is a sum of terms. A term is a product of pairs <e . w>, one for
    each block of the register it involves, and stands for the monomials that
    use from 1 to `w` of that block's `e` variables, for every block of the
    term, and no other variable; the term with no block is the constant
    monomial 1. The profile stands for the union of its terms' monomials.

    Sums and products follow the propositions of Monomial Profile Theory. A
    product of two terms adds their weights block by block, up to the block's
    size (Proposition 2). Of two terms over the same blocks, one whose every
    weight is at most the other's adds no monomial (Proposition 5), and a
    profile does not keep it: its terms over one set of blocks are pairwise
    incomparable. Two profiles are equal when they have the same terms.

    A profile does not change once made: `+`, `^`, `*`, `&` and `~` return new
    profiles. `terms` gives the terms as `TermSet` objects.

    :param term_list: The terms. Terms that another term covers are left out.
    :type term_list: Iterable[TermSet] | None
    :raises ValueError: If two terms give one block different sizes, or a
        count is negative.
    """

    __slots__ = ("_listed", "_table")

    def __init__(self, term_list: Iterable[TermSet] | None = None) -> None:
        terms = [] if term_list is None else list(term_list)

        # the size of every block, which the terms must agree on
        sizes: dict[int, int] = {}
        for term in terms:
            for block, total in term.totals.items():
                if block in sizes and sizes[block] != total:
                    raise ValueError(f"block {block} has size {sizes[block]} in one term and {total} in another")
                sizes[block] = int(total)

        space = sorted(sizes)
        rows = [space, [sizes[block] for block in space]]
        for term in terms:
            row = []
            for block in space:
                if block not in term.totals:
                    row.append(ABSENT)
                    continue
                # a block listed without a count allows no variable of it
                count = int(term.counts[block]) if block in term.counts else 0
                if count < 0:
                    raise ValueError(f"block {block} has the negative count {count}")
                row.append(min(count, sizes[block]))
            rows.append(row)

        table = np.array(rows, np.int64).reshape(len(rows), len(space))
        # one term is a table as it stands
        self._table = profile_of(table) if len(terms) > 1 else table
        self._listed: list[TermSet] | None = None

    @classmethod
    def _from_table(cls, table: np.ndarray) -> Self:
        """The profile of a table already in its one form (`WeightTables.py`)."""
        profile = cls.__new__(cls)
        profile._table = table
        profile._listed = None
        return profile

    @classmethod
    def from_arrays(cls,
        blocks: Any,
        sizes: Any,
        counts: Any
    ) -> Self:
        """The profile whose terms are the rows of an array of counts.

        :param blocks: The blocks the terms involve, distinct.
        :type blocks: Sequence[int]
        :param sizes: The size of each of those blocks.
        :type sizes: Sequence[int]
        :param counts: One row per term and one column per block: the largest
            number of the block's variables in a monomial of the term, or -1
            where the term does not involve the block. A count above the
            block's size is read as the size.
        :type counts: numpy.ndarray
        :return: The profile; rows that another row covers are left out.
        :rtype: MonomialProfile
        :raises ValueError: If the shapes disagree, a block is listed twice, or
            a count is below -1.
        """
        blocks = np.asarray(blocks, np.int64).reshape(-1)
        sizes = np.asarray(sizes, np.int64).reshape(-1)
        counts = np.asarray(counts, np.int64)

        if counts.ndim != 2 or counts.shape[1] != blocks.shape[0] or sizes.shape != blocks.shape:
            raise ValueError("counts needs one column for each block, and sizes one size for each")
        if len(set(blocks.tolist())) != blocks.shape[0]:
            raise ValueError("a block is listed twice")
        if counts.size and counts.min() < ABSENT:
            raise ValueError(f"a count is at least 0, or {ABSENT} for a block the term leaves out, not {counts.min()}")

        # blocks in increasing order, counts capped at the sizes, unused blocks dropped
        order = np.argsort(blocks, kind="stable")
        counts = np.minimum(counts[:, order], sizes[order])
        used = (counts >= 0).any(axis=0)
        table = np.concatenate((blocks[order][used][None, :], sizes[order][used][None, :], counts[:, used]))
        return cls._from_table(profile_of(np.ascontiguousarray(table)))

    def _new_terms(self) -> list[TermSet]:
        """The terms as new `TermSet` objects, in the order of the table."""
        space, caps, *rows = self._table.tolist()
        terms = []
        for row in rows:
            totals = {}
            counts = {}
            for block, total, count in zip(space, caps, row, strict=True):
                if count >= 0:
                    totals[block] = total
                    counts[block] = count
            terms.append(TermSet(totals, counts))

        return terms

    def _term_list(self) -> list[TermSet]:
        """The terms in the order of the table, so that results built from them are the same every time.

        The list is kept and shared with copies of the profile, so it is for
        reading only; `terms` hands out new objects.
        """
        listed = self._listed
        if listed is None:
            listed = self._new_terms()
            self._listed = listed
        return listed

    @property
    def terms(self) -> frozenset[TermSet]:
        """The terms, each a `TermSet` of its blocks' sizes and counts.

        :return: The terms; changing one does not change the profile.
        :rtype: frozenset[TermSet]
        """
        return frozenset(self._new_terms())

    def __len__(self) -> int:
        return self._table.shape[0] - 2

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MonomialProfile):
            return NotImplemented
        # a table has one form, so equal profiles have equal tables
        return np.array_equal(self._table, other._table)

    def __hash__(self) -> int:
        return hash((self._table.shape, self._table.tobytes()))

    @classmethod
    def from_merged(cls, fn_list, blocks):
        total_len = sum(len(block) for block in blocks)
        # profiles do not change, so the bits of a block share one
        bitmap = [MonomialProfile.logical_zero()] * total_len

        for block_id in range(len(blocks)):
            block_profile = MonomialProfile([TermSet(
                totals={block_id:len(blocks[block_id])},
                counts={block_id:1}
            )])
            for bit in blocks[block_id]:
                bitmap[bit] = block_profile

        total_fn = XOR(*fn_list)
        total_fn = total_fn.remap_constants([
            (0, MonomialProfile.logical_zero()),
            (1, MonomialProfile.logical_one())
        ])

        return total_fn.eval_ANF(bitmap)

    def to_BooleanFunction(self) -> BooleanFunction:
        output = XOR()
        for term in self._term_list():
            if len(term.counts) == 0:
                output.add_arguments(CONST(1))
                continue

            term_fn = AND()
            for block,count in term.counts.items():
                term_fn.add_arguments(*([VAR(block)] * count))
            output.add_arguments(term_fn)

        return output

    def __str__(self) -> str:
        # Terms by degree, the number of bits multiplied (the constant term
        # first, then single bits, then products of two, ...), and within a
        # degree by block and count, so that a profile always prints the same
        # however its terms were built.
        # Within a term, the largest block first, and blocks of equal size by
        # number, as `TermSet` prints them.
        space, caps, *rows = self._table.tolist()
        columns = sorted(range(len(space)), key = lambda c: (-caps[c], space[c]))
        in_order = columns == list(range(len(space)))

        # each block's entry of the sort key and its text, for every count it can have
        entries = [[(space[c], count, caps[c]) for count in range(caps[c] + 1)] for c in range(len(space))]
        texts = [[f"{space[c]}:{count}/{caps[c]}" for count in range(caps[c] + 1)] for c in range(len(space))]
        degrees = np.maximum(self._table[2:], 0).sum(axis=1).tolist()

        keyed = []
        for row, degree in zip(rows, degrees, strict=True):
            present = [(c, count) for c, count in enumerate(row) if count >= 0]
            key = (degree, tuple([entries[c][count] for c, count in present]))
            if not in_order:
                present = [(c, row[c]) for c in columns if row[c] >= 0]
            keyed.append((key, "<" + ", ".join([texts[c][count] for c, count in present]) + ">"))

        keyed.sort()
        return " + ".join([text for _, text in keyed])

    def __copy__(self) -> Self:
        # the table is never written to, so the copy shares it
        copy = type(self)._from_table(self._table)
        copy._listed = self._listed
        return copy

    def __deepcopy__(self, memo: dict) -> Self:
        return self.__copy__()

    def __xor__(self, other: "MonomialProfile") -> "MonomialProfile": return self.__add__(other)
    def __add__(self, other: "MonomialProfile") -> "MonomialProfile":
        """The union of the two profiles' monomials (Proposition 4), redundant terms left out."""
        if not isinstance(other, MonomialProfile):
            return NotImplemented
        return MonomialProfile._from_table(profile_add(self._table, other._table))

    def __and__(self, other: "MonomialProfile") -> "MonomialProfile": return self.__mul__(other)
    def __mul__(self, other: "MonomialProfile") -> "MonomialProfile":
        """The products of a monomial of each profile (Propositions 2 and 3), redundant terms left out."""
        if not isinstance(other, MonomialProfile):
            return NotImplemented
        return MonomialProfile._from_table(profile_multiply(self._table, other._table))

    # When multiplying by Logical One, you should leave the result untouched
    # When adding with Logical One, you should add an indicator term
    # These effects are accomplished by the MonomialProfile with an Empty TermSet
    @classmethod
    def logical_one(cls) -> "MonomialProfile":
        return MonomialProfile._from_table(np.empty((3, 0), np.int64))

    # When multiplying by Logical Zero, you should cancel out terms
    # When adding with Logical zero, you should leave the result untouched
    # These effects are accomplished by the empty MonomialProfile
    @classmethod
    def logical_zero(cls) -> "MonomialProfile":
        return MonomialProfile._from_table(np.empty((2, 0), np.int64))

    # The Monomial Profile of an inverted function is the same
    def __invert__(self) -> "MonomialProfile": return self ^ MonomialProfile.logical_one()

    def upper(self) -> int:
        """The number of monomials the profile allows.

        The terms over one set of blocks are boxes anchored at the origin, one
        side per block, of length the number of monomials of the block's pair
        (Proposition 1); their union is measured by `rectangle_solve`. Terms
        over different sets of blocks share no monomial (Proposition 5), so
        the counts add. The constant monomial counts as one.

        :return: The number of monomials.
        :rtype: int
        """
        _, caps, *rows = self._table.tolist()
        num_monomials = 0
        start = 0

        while start < len(rows):
            # the rows of one set of blocks are adjacent in the table
            blocks = [c for c, count in enumerate(rows[start]) if count >= 0]
            end = start + 1
            while end < len(rows) and [c for c, count in enumerate(rows[end]) if count >= 0] == blocks:
                end += 1

            # the constant term counts one, the others the union of their boxes
            if not blocks:
                num_monomials += 1
            else:
                boxes = [tuple(binsum(caps[c], row[c]) for c in blocks) for row in rows[start:end]]
                num_monomials += rectangle_solve(boxes)
            start = end

        return num_monomials

    # for cube attacks:
    def get_cube_candidates(self):
        """Cube profiles for a cube attack, each with the degree its superpolys can reach.

        A candidate is a term of this profile with one variable removed from one
        block: a cube I with that per-block count. Summing the output over I leaves
        the superpoly, whose monomials come from the terms whose monomials can
        contain T_I -- those with at least the candidate's count in every block --
        with the candidate's variables removed. A term exceeding the candidate by
        e variables in total therefore contributes superpoly monomials of degree
        at most e, over the blocks where it exceeds it.

        So each candidate carries a degree bound, the largest excess over any term
        containing it, and target blocks, those where some containing term has
        variables to spare. Degree 1 is a linear superpoly. A candidate that only
        its own profile contains has a constant superpoly and says nothing about
        the state, so it is not returned; nor is a candidate with no variables,
        whose superpoly is the output itself.

        :return: ``(candidate, target_blocks, num_cubes, degree)`` for each
            candidate, where ``num_cubes`` counts the index sets with the
            candidate's per-block counts.
        :rtype: list[tuple[TermSet, tuple[int, ...], int, int]]
        """
        candidates = []
        already_added = set()
        terms = self._term_list()
        for term_set in terms:
            for block_id in term_set.totals:
                # create the candidate and check if it's already been processed
                candidate = term_set.__copy__()
                candidate.counts[block_id] -= 1
                # a cube of no variables sums nothing: its "superpoly" is the
                # output itself, which is an algebraic attack's system, not a cube's
                if sum(candidate.counts.values()) == 0:
                    continue
                # keyed by block, not by the sorted sizes and counts: those
                # collide for distinct candidates such as <0:1/7, 1:2/5> and
                # <0:2/7, 1:1/5>, and the second was silently dropped
                already_added_key = tuple(sorted(
                    (i, candidate.totals[i], candidate.counts[i]) for i in candidate.totals
                ))

                if already_added_key in already_added:
                    continue
                already_added.add(already_added_key)

                # the superpoly's degree bound and the blocks its monomials use
                degree = 0
                targets = set()
                for other in terms:

                    # compare over every block either side mentions: a containing
                    # term with variables in a block the candidate doesn't list
                    # still puts those variables in the superpoly
                    diffs = {}
                    for i in set(candidate.counts) | set(other.counts):
                        other_count = other.counts[i] if i in other.counts else 0
                        candidate_count = candidate.counts[i] if i in candidate.counts else 0
                        diffs[i] = other_count - candidate_count

                    if any(x < 0 for x in diffs.values()):
                        # This set "sticks out" past the other term and is not a subset
                        continue

                    # zero excess is the candidate's own profile: a constant
                    excess = sum(diffs.values())
                    if excess > 0:
                        degree = max(degree, excess)
                        for i, x in diffs.items():
                            if x > 0:
                                targets.add(i)

                if degree == 0:
                    continue

                num_cubes = 1
                for i in candidate.totals:
                    num_cubes *= choose(
                        candidate.totals[i],
                        candidate.counts[i]
                    )

                candidates.append((
                    candidate,
                    tuple(sorted(targets)),
                    num_cubes,
                    degree
                ))

        return candidates

    def get_monomials(self,complete_subsets=False):
        if complete_subsets:
            return self._get_monomials_complete()
        else:
            return self._get_monomials_exact()

    def _get_monomials_exact(self):
        # construct most general totals matrix:
        total_dim = 0
        terms = self._term_list()
        for term in terms:
            total_dim = max([total_dim, *term.totals.keys()])
        total_dim += 1

        totals = [0 for i in range(total_dim)]

        for term in terms:
            for k,v in term.totals.items():
                totals[k] = v

        # build basis table
        basis_table = {}
        for termset in terms:
            basis = tuple(sorted(termset.totals.keys()))
            values = tuple([termset.counts[id] for id in basis])

            # handle empty monomial profile:
            if basis == ():
                continue

            if basis in basis_table:
                basis_table[basis].append(values)
            else:
                basis_table[basis] = [values]

        # perform rollover for each basis:
        for basis, rects in basis_table.items():
            curr_vec = [1 for i in range(len(basis))]
            curr_vec[0] = 0

            # sort rectangles into correct order for iteration
            rects = sorted(rects, key = lambda x: x[0], reverse=True)
            for d in range(1,len(basis)):
                rects = sorted(rects, key = lambda x: x[d])

            rect_idx = 0
            while rect_idx < len(rects):
                # increment degree
                curr_vec[0] += 1

                # rollover loop:
                rollover_idx = 0
                rollover_copy = [x for x in curr_vec]
                # loop until indices are not too large:
                while any(
                    (rollover_copy[i] > rects[rect_idx][i])
                    for i in range(len(rects[rect_idx]))
                ):
                    # normal rollover for everything but last place:
                    if rollover_idx < len(basis)-1:
                        rollover_copy[rollover_idx] = 1
                        rollover_copy[rollover_idx + 1] += 1
                        rollover_idx += 1

                    # if necessary swap to next rect & reset rollover attempt:
                    elif rollover_idx == len(basis)-1:
                        rollover_copy = [x for x in curr_vec]
                        rollover_idx = 0
                        rect_idx += 1

                        if rect_idx == len(rects):
                            break

                # copy rollover back into curr_vec and begin the combinatorics:
                curr_vec = rollover_copy
                if rect_idx < len(rects):
                    # set up basic combinations objects
                    comb_iters = [combinations(range(totals[i]), 0) for i in range(total_dim)]

                    # insert the unique ones for this degree combination
                    for i in range(len(basis)):
                        comb_iters[basis[i]] = combinations(range(totals[basis[i]]), curr_vec[i])

                    # combine into a product iterator and yield
                    yield from iproduct(*comb_iters)

    def _get_monomials_complete(self):
        # convert counts to rectangle list
        terms = self._term_list()
        rects = [rect(term) for term in terms]

        # construct most general totals matrix:
        dim = max([0] + [len(r) for r in rects])
        totals = [0 for i in range(dim)]
        for term in terms:
            for k,v in term.totals.items():
                totals[k] = v

        # rounds of stable sorting to get rectangles in correct order
        rects = sorted(rects, key = safe_get(0), reverse=True)
        for d in range(1,dim):
            rects = sorted(rects, key = safe_get(d))

        # rollover loop which dynamically switches between the active term/rect
        rect_idx = 0
        curr_vec = [0 for i in range(dim)]

        # counteract the first incrementto start first yield with all zeroes
        # this allows the method to yield the constant term:
        curr_vec[0] -= 1

        while rect_idx < len(rects):
            # increment degree
            curr_vec[0] += 1

            # rollover loop:
            rollover_idx = 0
            rollover_copy = [x for x in curr_vec]

            # as long as any index is too large for the current rectangle:
            while any(
                (rollover_copy[i] > rects[rect_idx][i])
                for i in range(len(rects[rect_idx]))
            ):
                # normal rollover for everything but last place:
                if rollover_idx < len(rects[rect_idx])-1:
                    rollover_copy[rollover_idx] = 0
                    rollover_copy[rollover_idx + 1] += 1
                    rollover_idx += 1

                # if necessary swap to next rect & reset rollover attempt:
                elif rollover_idx == len(rects[rect_idx])-1:
                    rollover_copy = [x for x in curr_vec]
                    rollover_idx = 0
                    rect_idx += 1

                    if rect_idx == len(rects):
                        break

            # copy rollover back into curr_vec
            curr_vec = rollover_copy

            if rect_idx < len(rects):
                comb_iters = [combinations(range(totals[i]), curr_vec[i]) for i in range(dim)]
                yield from iproduct(*comb_iters)

# lazy product implementation for faster skipping of unusable sets :)
# attribution: https://discuss.python.org/t/a-product-function-which-supports-large-infinite-iterables/5753
def iproduct(*iterables, repeat=1):
    iterables = [item for row in zip(*(tee(iterable, repeat) for iterable in iterables)) for item in row]
    N = len(iterables)
    saved = [[] for _ in range(N)]  # All the items that we have seen of each iterable.
    exhausted = set()               # The set of indices of iterables that have been exhausted.
    for i in cycle(range(N)):
        if i in exhausted:  # Just to avoid repeatedly hitting that exception.
            continue
        try:
            item = next(iterables[i])
            yield from product(*saved[:i], [item], *saved[i+1:])  # Finite product.
            saved[i].append(item)
        except StopIteration:
            exhausted.add(i)
            if not saved[i] or len(exhausted) == N:  # Product is empty or all iterables exhausted.
                return
    yield ()  # There are no iterables.

def safe_get(d):
    def f(x):
        if d < len(x):
            return x[d]
        else:
            return 0
    return f

def rect(term):
    out = [0 for i in range(1+max(
        # add 0 to handle empty terms
        list(term.totals.keys()) + [0]
    ))]

    for k,c, in term.counts.items():
        out[k] = c
    return tuple(out)


# registers the numba types of both classes; at the end, because it imports this module
import FRLab.Tools.RootCounting.NumbaProfiles  # noqa: F401
