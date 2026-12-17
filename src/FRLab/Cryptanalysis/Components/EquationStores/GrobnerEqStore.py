"""Gröbner basis equation store over GF(2), on graded bitset polynomials.

The store runs Buchberger's algorithm with a priority queue of polynomials,
smallest leading monomial first: each popped polynomial is top-reduced against
the basis, a nonzero remainder joins it, and its S-polynomials with every
basis element whose leading monomial shares a variable with its own are
queued. Variables driven to a constant are propagated by `_simplify`.

Polynomials are held as `GradedANF` polynomials, with the store's variables (state bit
indices) as the bitset indices themselves, and leading monomials as Python
integers holding the same bitset. A monomial $`m`$ divides $`n`$ when
$`m \\wedge n = m`$, and the monomial order, by degree and then by the
variables sorted in decreasing order compared lexicographically, is
`(m.bit_count(), m)` on those integers (`BooleanLogic/GradedANF.py`). The
order of the basis, and so which element reduces a monomial first, is
exactly the order this store kept when it held `BooleanANF` polynomials; the
public `equations` and `lead_terms` still read as `BooleanANF` polynomials
and frozensets.

Every polynomial in the store has the same width, the words that hold the
highest variable seen, and the basis is mirrored in arrays (`_Mirror`: its
polynomials' rows, each polynomial again as the words of a bitmap over the
monomials, where each begins, and the leading monomials), so that a whole
top-reduction runs in one compiled call (`GradedANF.reduce_ranked`): a
reduction takes hundreds of small steps, which cost microseconds each from
Python. A polynomial that joins the basis is appended to the mirror, which is
rebuilt, lazily, only when the basis is rewritten or a new variable is seen.
"""
import copy
import heapq
from collections.abc import Collection
from functools import cmp_to_key

import numpy as np
from numba import njit

from FRLab.Reporting import get_logger

from FRLab.BooleanLogic.BooleanANF import BooleanANF
from FRLab.BooleanLogic.FunctionInputs import CONST
from FRLab.BooleanLogic.GradedANF import (
    GradedANF,
    assign_each_ranked,
    compare_rows,
    distinct_each,
    index_leads,
    pair_candidate,
    place_lead,
    popcount,
    rank_offsets,
    rank_table,
    ranked_words,
    reduce_ranked,
    row_degree,
)

from FRLab.Cryptanalysis.Components.EquationStores.FilteringEqStore import (
    FilteringEqStore,
)

log = get_logger(__name__)


def monomial_compare(term_1,term_2):
    """
    Compare two monomials (frozensets):
    returns:

    - 0  if term1 == term2
    - 1  if term1  > term2
    - (-1) if term1  < term2
    """
    # handle equals case first:
    if term_1 == term_2:
        return 0

    # grading based on degree
    if len(term_1) > len(term_2):
        return 1
    if len(term_1) < len(term_2):
        return -1

    # differentiate based on sorted:
    if (
        sorted(term_1, reverse=True) >=
        sorted(term_2, reverse=True)
    ):
        return 1
    else:
        return -1
monomial_order = cmp_to_key(monomial_compare)


def lead_term(f) -> frozenset[int] | None:
    """
    Get the lead term of a BooleanANF
    """
    if isinstance(f, BooleanANF):
        return f._lead_term()
    if f.terms:
        return max(f.terms, key=monomial_order)
    else:
        return None


# ── monomials as integers ────────────────────────────────────────────────────

def _lead(poly: GradedANF) -> int | None:
    """The leading monomial as an integer bitset; None for the zero polynomial, 0 for a constant."""
    if not poly:
        return None
    return int.from_bytes(poly.terms[-1].tobytes(), "little")


def _bits(
    monomial: int,
    words: int
) -> np.ndarray:
    """An integer bitset as the words of a `GradedANF` monomial."""
    words = max(words, -(-monomial.bit_length() // 64), 1)
    return np.frombuffer(monomial.to_bytes(8 * words, "little"), dtype="<u8").astype(np.uint64)


def _linear(
    variable: int,
    value: int,
    words: int
) -> GradedANF:
    """The polynomial $`x_v + c`$, which says variable $`v`$ is the constant $`c`$."""
    terms = np.zeros((1 + value, words), np.uint64)
    terms[value, variable >> 6] = np.uint64(1) << np.uint64(variable & 63)
    return GradedANF.from_arrays(terms, np.array([0, value, 1 + value], np.int64))


def _variables(monomial: int) -> frozenset[int]:
    """The variables of an integer bitset."""
    variables = []
    while monomial:
        low = monomial & -monomial
        variables.append(low.bit_length() - 1)
        monomial ^= low
    return frozenset(variables)


def _bisect(
    leads: list[int],
    lead: int
) -> int:
    """Where `bisect.bisect` puts `lead` in `leads` when both hold frozensets.

    Frozensets compare by inclusion, `a < b` when `a` is a proper subset of
    `b`, so the search is not one in a sorted list; it is repeated here
    exactly, on bitsets, so that the basis keeps the order it always had.
    """
    low, high = 0, len(leads)
    while low < high:
        middle = (low + high) // 2
        other = leads[middle]
        if lead & other == lead and lead != other:
            high = middle
        else:
            low = middle + 1

    return low


class PQNode:
    """A queued equation.

    The queue orders its entries by rank, then by a monomial, smallest first:
    an equation's leading monomial, or a pair's least common multiple of two
    leading monomials, which bounds its S-polynomial's from above. Among equal
    monomials the entry queued first comes first. Rank 0 is what
    `GroebnerEqStore.prioritize` moves to the front. An entry is the tuple
    `(rank, degree, monomial, number, node, at)`, whose ints compare without
    a call into Python; `at` is 0 for an equation.
    """
    __slots__ = ("lead_term", "mask", "poly")

    def __init__(self,
        lead_monomial: int,
        poly: GradedANF
    ):
        self.poly = poly
        self.lead_term = lead_monomial
        # the variables of the polynomial; None until it is asked for
        self.mask: int | None = None


class _Pairs:
    """The pairs of one basis element with others.

    A pair's S-polynomial is formed only when the pair is popped, and the
    queue holds one entry for the whole list: the pair at `at`, the least one
    not yet popped, which queues the next (`_pair_after`) when it is popped.
    The pairs are in the order of the basis when the list was made, not
    sorted: few of a list's pairs are ever popped. A list never changes, so
    the stores of a fork share it, each with its own place in it.
    """
    __slots__ = ("lcms", "lead", "mask", "poly", "pool", "serials")

    def __init__(self,
        poly: GradedANF,
        lead: int,
        mask: int,
        pool: list[tuple[GradedANF, int, int]],
        serials: np.ndarray,
        lcms: np.ndarray
    ):
        self.poly = poly
        self.lead = lead
        # the variables of `poly`
        self.mask = mask
        # the other element of pair `k` is `pool[serials[k]]`, as the store holds its elements
        self.pool = pool
        self.serials = serials
        # row `k` is the least common multiple of the pair's two leading monomials
        self.lcms = lcms


@njit(inline="always")
def _before(lcms, i, degree_i, j, degree_j):
    """Whether pair `i` comes before pair `j` in the queue's order.

    The order is by the least common multiple of the two leading monomials:
    by its degree, then as an integer, and among equal ones by place in the list.
    """
    if degree_i != degree_j:
        return degree_i < degree_j
    c = compare_rows(lcms, i, lcms, j)
    return c < 0 or (c == 0 and i < j)


@njit(cache=True, nogil=True)
def _pairs_with(leads, order, index):
    """The basis elements to pair with the element at place `index`.

    They are those whose leading monomial shares a variable with its own: the
    S-polynomial of two elements with coprime leading monomials reduces to 0.

    :param leads: Row `i` is the leading monomial of element `i`, as a `_Mirror` holds the elements.
    :param order: The elements in the order of the basis.
    :param index: The place of the element in that order.
    :return: `(chosen, lcms, first)`: the others, in the order of the basis,
        the least common multiple of each one's leading monomial with that of
        the element, and the place in `chosen` of the first pair in the
        queue's order, -1 when there is none.
    """
    count, width = order.shape[0], leads.shape[1]
    own = order[index]
    chosen = np.empty(count, np.int64)
    lcms = np.empty((count, width), np.uint64)
    n = 0
    first, first_degree = -1, 0
    for i in range(count):
        other = order[i]
        meets = False
        for w in range(width):
            if leads[other, w] & leads[own, w]:
                meets = True
        if i == index or not meets:
            continue

        degree = 0
        for w in range(width):
            lcms[n, w] = leads[other, w] | leads[own, w]
            degree += popcount(lcms[n, w])
        if first < 0 or _before(lcms, n, degree, first, first_degree):
            first, first_degree = n, degree
        chosen[n] = other
        n += 1

    return chosen[:n].copy(), lcms[:n].copy(), first


@njit(cache=True, nogil=True)
def _pair_after(lcms, at):
    """The pair that follows pair `at` of a list in the queue's order, -1 after the last.

    :param lcms: The pairs' least common multiples, as a `_Pairs` holds them.
    :param at: A pair, or -1 for the first pair of all.
    :return: The place of the next pair.
    """
    at_degree = row_degree(lcms, at) if at >= 0 else 0
    best, best_degree = -1, 0
    for k in range(lcms.shape[0]):
        degree = row_degree(lcms, k)
        if at >= 0 and (k == at or _before(lcms, k, degree, at, at_degree)):
            continue
        if best < 0 or _before(lcms, k, degree, best, best_degree):
            best, best_degree = k, degree
    return best


@njit(cache=True, nogil=True)
def _pairs_from(lcms, at):
    """Which pairs of a list are pair `at` or come after it in the queue's order: those not yet popped."""
    at_degree = row_degree(lcms, at)
    left = np.empty(lcms.shape[0], np.bool_)
    for k in range(lcms.shape[0]):
        left[k] = k == at or not _before(lcms, k, row_degree(lcms, k), at, at_degree)
    return left


# the most monomials a reduction's remainder is held as a bitmap over
_BITMAP_LIMIT = 1 << 20
# the monomials are numbered in a multiple of this many variables, so that a
# store given its variables a few at a time renumbers them, and rebuilds its
# mirror, once in that many
_SPAN_STEP = 8
# `rank_table` of each width asked for; the tables are only read
_RANK_TABLES: dict[int, np.ndarray] = {}


def _rank_table(words: int) -> np.ndarray:
    """`rank_table` of the variables that `words` words hold, built once."""
    if words not in _RANK_TABLES:
        _RANK_TABLES[words] = rank_table(64 * words)
    return _RANK_TABLES[words]
# the leading monomials a mirror keeps a product for, and the words its products start with and may grow to
_MEMO_LEADS = 1 << 16
_MEMO_WORDS = 1 << 10
_MEMO_WORDS_LIMIT = 1 << 22


class _Mirror:
    """The basis as `reduce_ranked` takes it.

    The basis elements are held in the order they joined, not the order of
    the basis, so that a new one is appended and nothing moves: element `i`
    here is element `i` of the store's `_pool`, and the store's `_serials`
    lists them in the order of the basis. Their rows lie one after another
    in `rows`, and their bitmap words (`ranked_words`, over the monomials in
    `span` variables) in `spots` and `masks`. Row `i` of `layout` says where
    element `i` is in those, row `i` of `leads` is its leading monomial, and
    `places[i]` its place in the order of the basis; `buckets` finds an
    element by its leading monomial (`index_leads`). Every array has spare
    room, after the `count` elements, the `used` rows and the `words` words.

    `memo`, `memo_spots`, `memo_masks` and `memo_used` are the products
    `reduce_ranked` keeps between the reductions against this basis.
    """
    __slots__ = (
        "buckets", "count", "layout", "leads", "longest", "masks", "memo", "memo_masks", "memo_spots",
        "memo_used", "offsets", "places", "rows", "span", "spots", "used", "words",
    )

    def __init__(self,
        polys: list[GradedANF],
        order: np.ndarray,
        width: int,
        table: np.ndarray,
        span: int,
        offsets: np.ndarray,
        memo_leads: int
    ):
        count = len(polys)
        room = max(2 * count, 64)
        ends = np.cumsum([len(poly) for poly in polys], dtype=np.int64)
        self.count = count
        self.layout = np.zeros((room, 4), np.int64)
        self.layout[1:count, 0] = ends[:-1]
        self.layout[:count, 1] = ends - self.layout[:count, 0]
        self.used = int(ends[-1]) if polys else 0
        self.longest = int(self.layout[:count, 1].max()) if polys else 0

        # a polynomial's last row is its leading monomial
        self.rows = np.empty((max(2 * self.used, 1024), width), np.uint64)
        self.leads = np.zeros((room, width), np.uint64)
        if polys:
            np.concatenate([poly.terms for poly in polys], out=self.rows[:self.used])
            self.leads[:count] = self.rows[ends - 1]

        self.places = np.zeros(room, np.int64)
        self.places[order] = np.arange(count)
        self.buckets = np.empty(1 << (4 * room - 1).bit_length(), np.int64)
        index_leads(self.buckets, self.leads, self.places, count)

        self.span = span
        self.offsets = offsets
        spots, masks, extents = ranked_words(self.rows, self.layout[:count], table, self.offsets, _BITMAP_LIMIT)
        self.layout[:count, 2:] = extents
        self.words = spots.shape[0]
        self.spots = np.empty(max(2 * self.words, 1024), np.int64)
        self.masks = np.empty(self.spots.shape[0], np.uint64)
        self.spots[:self.words], self.masks[:self.words] = spots, masks
        self.memo = np.empty((min(memo_leads, _MEMO_LEADS), 3), np.int64)
        self.forget()

    def forget(self) -> None:
        """Start the memo of products empty, for as many leading monomials as it had."""
        self.memo = np.full(self.memo.shape, -1, np.int64)
        self.memo_spots = np.empty(_MEMO_WORDS, np.int64)
        self.memo_masks = np.empty(_MEMO_WORDS, np.uint64)
        self.memo_used = np.zeros(1, np.int64)

    def remember(self, leads: int) -> None:
        """Give the memo room for `leads` leading monomials, keeping the products it holds."""
        memo = np.full((min(leads, _MEMO_LEADS), 3), -1, np.int64)
        memo[:self.memo.shape[0]] = self.memo
        self.memo = memo

    def copy(self) -> "_Mirror":
        """A mirror that can be appended to without changing this one, its memo empty."""
        other = copy.copy(self)
        for name in ("buckets", "layout", "leads", "masks", "places", "rows", "spots"):
            setattr(other, name, getattr(self, name).copy())
        other.forget()
        return other

    def reduce(self,
        poly: GradedANF,
        order: np.ndarray,
        table: np.ndarray,
        unranked: np.ndarray,
        unranked_count: np.ndarray
    ) -> GradedANF:
        """Top-reduce a polynomial of the mirror's width, in its variables, against the basis in `order`."""
        remainder = GradedANF.from_arrays(*reduce_ranked(
            poly.terms, poly.starts, self.span, table, self.offsets, unranked, unranked_count,
            self.rows, self.layout, self.spots, self.masks, self.leads,
            order, self.places, self.buckets, self.longest, _BITMAP_LIMIT,
            self.memo, self.memo_spots, self.memo_masks, self.memo_used
        ))

        # the memo's words double while they fill, and at the limit it starts again
        used, room = int(self.memo_used[0]), self.memo_spots.shape[0]
        if 2 * used > room:
            if room < _MEMO_WORDS_LIMIT:
                spots, masks = np.empty(2 * room, np.int64), np.empty(2 * room, np.uint64)
                spots[:used], masks[:used] = self.memo_spots[:used], self.memo_masks[:used]
                self.memo_spots, self.memo_masks = spots, masks
            elif 4 * used > 3 * room:
                self.forget()

        return remainder

    def insert(self,
        index: int,
        poly: GradedANF,
        order: np.ndarray,
        table: np.ndarray
    ) -> None:
        """Take a polynomial as the next element, at place `index` of the basis.

        :param index: Its place in the order of the basis.
        :type index: int
        :param poly: The polynomial.
        :type poly: GradedANF
        :param order: The elements in the order of the basis, with the new one.
        :type order: np.ndarray
        :param table: `rank_table` of the mirror's width.
        :type table: np.ndarray
        """
        count, used, words, new = len(poly), self.used, self.words, self.count
        if used + count > self.rows.shape[0]:
            rows = np.empty((2 * (used + count), self.rows.shape[1]), np.uint64)
            rows[:used] = self.rows[:used]
            self.rows = rows
        self.rows[used:used + count] = poly.terms
        self.used = used + count
        self.longest = max(self.longest, count)

        spots, masks, _ = ranked_words(
            poly.terms, np.array([[0, count, 0, 0]], np.int64), table, self.offsets, _BITMAP_LIMIT
        )
        added = spots.shape[0]
        if words + added > self.spots.shape[0]:
            grown = np.empty(2 * (words + added), np.int64)
            grown_masks = np.empty(grown.shape[0], np.uint64)
            grown[:words], grown_masks[:words] = self.spots[:words], self.masks[:words]
            self.spots, self.masks = grown, grown_masks
        self.spots[words:words + added], self.masks[words:words + added] = spots, masks
        self.words = words + added

        # the arrays read by element double when they fill, and the hash table is filled again
        doubled = new == self.layout.shape[0]
        if doubled:
            layout = np.zeros((2 * new, 4), np.int64)
            leads = np.zeros((2 * new, self.leads.shape[1]), np.uint64)
            layout[:new], leads[:new] = self.layout, self.leads
            self.layout, self.leads = layout, leads
            self.places = np.zeros(2 * new, np.int64)
            self.buckets = np.empty(1 << (8 * new - 1).bit_length(), np.int64)

        self.layout[new] = (used, count, words, added)
        self.leads[new] = poly.terms[-1]
        self.count = new + 1
        if doubled:
            self.places[order] = np.arange(new + 1)
            index_leads(self.buckets, self.leads, self.places, new + 1)
        else:
            place_lead(self.buckets, self.leads, self.places, order, index)


def _ints(rows: np.ndarray) -> list[int]:
    """Each row of bitset words as the integer that holds the same bitset."""
    if rows.shape[1] == 1:
        return rows[:, 0].tolist()
    return [int.from_bytes(row.tobytes(), "little") for row in rows]


def _mask(poly: GradedANF) -> int:
    """The variables of a polynomial, as an integer bitset."""
    if not poly:
        return 0
    return int.from_bytes(np.bitwise_or.reduce(poly.terms, axis=0).tobytes(), "little")


class GroebnerEqStore(FilteringEqStore):

    def __init__(self, simplify_mode):
        super().__init__(consistent=False)
        self.eager = False

        # TODO: Make impl. optional
        # simplify = substitution
        # simplify = backreduce
        # simplify = None
        self._simplify_mode = simplify_mode

        self.num_vars = 0
        self.num_eqs = 0

        self.seen: set[GradedANF] = set()
        self.queue: list[tuple[int, int, int, int, PQNode | _Pairs, int]] = []
        # the number the next queued node gets
        self._queued = 0
        self._polys: list[GradedANF] = []
        self._leads: list[int] = []
        # every element the basis has held since it was last rewritten, as
        # (polynomial, leading monomial, variables as `_mask` gives them), and
        # for each basis element its place in that list
        self._pool: list[tuple[GradedANF, int, int]] = []
        self._serials = np.zeros(0, np.int64)
        # the solved variables as `GradedANF.assign` takes them; None while there are none
        self._assigned: tuple[np.ndarray, np.ndarray] | None = None
        # how many entries of the queue are lists of pairs
        self._queued_pairs = 0
        self._width = 1
        # a bound above every variable seen, a multiple of `_SPAN_STEP`, and
        # the table that ranks monomials of this width
        self._span = 0
        self._table = _rank_table(1)
        self._number()
        self._nothing = np.zeros(1, np.uint64)
        self._basis: _Mirror | None = None
        self._solved_polys: dict[int, GradedANF] = {}

        self.unknown_vars = set()
        self.solved_vars = {}

    def __deepcopy__(self, memo: dict) -> "GroebnerEqStore":
        """A store with containers of its own that shares this one's polynomials and queue nodes, which never change."""
        fork = copy.copy(self)
        fork.seen = set(self.seen)
        fork.queue = list(self.queue)
        fork._polys = list(self._polys)
        fork._leads = list(self._leads)
        fork._pool = list(self._pool)
        # the kernels write these, and a fork runs on a thread of its own
        fork._unranked = self._unranked.copy()
        fork._unranked_count = self._unranked_count.copy()
        if self._basis is not None:
            fork._basis = self._basis.copy()
        fork._solved_polys = dict(self._solved_polys)
        fork.unknown_vars = set(self.unknown_vars)
        fork.solved_vars = dict(self.solved_vars)
        return fork

    def prioritize(self, variables: Collection[int]) -> None:
        """Move what involves any of some variables to the front of the queue.

        A queued equation or pair that has one of the variables is where a
        new value for it shows first; the rest of the queue reads the same as
        before the value was known. What an earlier call moved to the front
        and has none of these variables goes back.

        :param variables: The variables, usually ones about to be given a value.
        :type variables: Collection[int]
        """
        wanted = 0
        for variable in variables:
            wanted |= 1 << variable
        queue = []
        for entry in self.queue:
            node, at = entry[4], entry[5]
            if type(node) is PQNode:
                mask = node.mask
                if mask is None:
                    mask = node.mask = _mask(node.poly)
                rank = 0 if mask & wanted else 1
                if rank != entry[0]:
                    entry = (rank, entry[1], entry[2], entry[3], node, 0)
                queue.append(entry)
                continue

            # a list of pairs: all of it if its own element has one of the variables,
            # otherwise the pairs left whose other element has one
            front = back = None
            if not node.mask & wanted:
                left = np.flatnonzero(_pairs_from(node.lcms, at))
                pool = node.pool
                has = np.array([pool[serial][2] & wanted != 0 for serial in node.serials[left].tolist()], np.bool_)
                front, back = left[has], left[~has]

            if front is None or front.shape[0] == 0 or back.shape[0] == 0:
                rank = 0 if front is None or front.shape[0] else 1
                if rank != entry[0]:
                    entry = (rank, entry[1], entry[2], entry[3], node, at)
                queue.append(entry)
                continue

            for rank, chosen in ((0, front), (1, back)):
                part = _Pairs(node.poly, node.lead, node.mask, pool, node.serials[chosen], node.lcms[chosen])
                first = int(_pair_after(part.lcms, -1))
                lcm = _ints(part.lcms[first:first + 1])[0]
                queue.append((rank, lcm.bit_count(), lcm, self._queued, part, first))
                self._queued += 1
            self._queued_pairs += 1

        heapq.heapify(queue)
        self.queue = queue

    @property
    def equations(self) -> list[BooleanANF]:
        """The basis, as `BooleanANF` polynomials."""
        return [poly.to_anf() for poly in self._polys]

    @property
    def lead_terms(self) -> list[frozenset[int]]:
        """The basis' leading monomials, as sets of variables."""
        return [_variables(lead) for lead in self._leads]

    def _mirror(self) -> _Mirror:
        """The basis as `reduce_ranked` takes it, built when first needed."""
        if self._basis is None:
            self._basis = _Mirror(
                [member[0] for member in self._pool], self._serials,
                self._width, self._table, self._span, self._offsets, self._unranked.shape[0]
            )
        return self._basis

    def _widen_to(self, words: int) -> None:
        """Give every polynomial in the store `words` words, if it has fewer."""
        if words <= self._width:
            return
        self._width = words
        self._table = _rank_table(words)
        self._number()
        self._nothing = np.zeros(words, np.uint64)
        # lists of pairs keep the pool they were made from, and its polynomials
        self._pool = [(poly.widened(words), lead, mask) for poly, lead, mask in self._pool]
        self._polys = [self._pool[serial][0] for serial in self._serials.tolist()]
        self._solved_polys = {v: poly.widened(words) for v, poly in self._solved_polys.items()}
        self._basis = None
        if self._assigned is not None:
            zero_mask = sum(1 << v for v, val in self.solved_vars.items() if val == 0)
            ones_mask = sum(1 << v for v, val in self.solved_vars.items() if val == 1)
            self._assigned = (_bits(zero_mask, words), _bits(ones_mask, words))

    def _insert(self,
        index: int,
        poly: GradedANF,
        lead: int
    ) -> None:
        self._leads.insert(index, lead)
        self._polys.insert(index, poly)
        self._pool.append((poly, lead, _mask(poly)))
        self._serials = np.concatenate((self._serials[:index], (len(self._pool) - 1,), self._serials[index:]))
        self.num_eqs += 1

        if self._basis is not None:
            self._basis.insert(index, poly, self._serials, self._table)

    def _number(self) -> None:
        """Number the monomials in the variables seen, for the kernels that hold polynomials as bitmaps.

        `_offsets` is where each degree begins (`rank_offsets`), and
        `_unranked` the monomial at each number, of which those kernels have
        filled in the first `_unranked_count[0]`: they add the numbers they
        need. It has a row for each monomial of at most the degree `_covered`
        (`_cover`), and a kernel holds a polynomial as a bitmap only when
        every monomial up to its degree has a row.
        """
        self._offsets = rank_offsets(self._table, self._span)
        self._covered = -1
        self._unranked = np.zeros((0, self._width), np.uint64)
        self._unranked_count = np.zeros(1, np.int64)

    def _cover(self, degree: int) -> None:
        """Give `_unranked` a row for every monomial of at most `degree`, if a bitmap may hold that many."""
        if degree <= self._covered:
            return
        self._covered = degree
        if degree > 16:
            return

        need = int(self._offsets[degree + 1])
        if self._unranked.shape[0] < need <= _BITMAP_LIMIT:
            filled = int(self._unranked_count[0])
            unranked = np.zeros((need, self._width), np.uint64)
            unranked[:filled] = self._unranked[:filled]
            self._unranked = unranked

    def _see(self, span: int) -> None:
        """Count the variables below `span` as seen: the mirror numbers the monomials in those."""
        if span > self._span:
            span = -(-span // _SPAN_STEP) * _SPAN_STEP
            self._span = span
            self._widen_to(max(1, -(-span // 64)))
            self._number()
            self._basis = None

    def _reduce(self, poly: GradedANF) -> GradedANF:
        self._cover(poly.starts.shape[0] - 2)
        mirror = self._mirror()
        if mirror.memo.shape[0] < min(self._unranked.shape[0], _MEMO_LEADS):
            mirror.remember(self._unranked.shape[0])
        return mirror.reduce(
            poly.widened(self._width), self._serials, self._table, self._unranked, self._unranked_count
        )

    def reduce(self, poly):
        """Top-reduce a polynomial against the basis.

        :param poly: The polynomial.
        :type poly: BooleanANF | GradedANF
        :return: The remainder, of the type given.
        :rtype: BooleanANF | GradedANF
        """
        graded = poly if isinstance(poly, GradedANF) else GradedANF.from_anf(poly)

        # a polynomial may have variables the store has not seen
        self._widen_to(graded.words)
        self._see(_mask(graded).bit_length())

        remainder = self._reduce(graded)
        return remainder if isinstance(poly, GradedANF) else remainder.to_anf()

    def _syzygy(self,
        i: int,
        j: int
    ) -> GradedANF:
        lead_i, lead_j = self._leads[i], self._leads[j]
        words = max(self._polys[i].words, self._polys[j].words)
        return (
            self._polys[i].times_monomial(_bits(lead_j & ~lead_i, words))
            + self._polys[j].times_monomial(_bits(lead_i & ~lead_j, words))
        )

    def syzygy(self, i, j):
        """The S-polynomial of basis elements `i` and `j`, as a `BooleanANF`."""
        return self._syzygy(i, j).to_anf()

    def insert_equation(self, equation, identifier=None, translate_ANF = True):
        self.enqueue_equation(equation)
        self.process_pending()

    def queue_equation(self, equation, identifier=None, translate_ANF=True):
        self.enqueue_equation(equation)

    @property
    def num_determined(self) -> int:
        """The number of variables reduction has driven to a constant.

        Unlike an LU store's rank, these are known *values*: each entry of
        ``solved_vars`` maps a variable to the constant it was pinned to.

        :return: The number of solved variables.
        :rtype: int
        """
        return len(self.solved_vars)

    @property
    def is_determined(self):
        return not (self.unknown_vars - set(self.solved_vars.keys()))

    def enqueue_equation(self, equation):
        if isinstance(equation, BooleanANF):
            # each solved variable is the constant polynomial it was pinned to
            if self.solved_vars:
                equation = equation.compose({
                    var: BooleanANF([True]) if val else BooleanANF() for var, val in self.solved_vars.items()
                })

            anf = equation
            variables = {var for monomial in anf.monomials() for var in monomial}
        else:
            equation = equation.compose({
                var: CONST(val) for var,val in self.solved_vars.items()
            })
            anf = BooleanANF.from_BooleanFunction(equation)
            variables = set(equation.idxs_used())

        # num_vars counts the variables this store has ever seen: solved
        # variables were composed out above, so they cannot reappear in
        # `variables` and the growth of unknown_vars is exactly the number of
        # new ones (this is the only place the set grows; every other site
        # moves a variable to solved_vars, which leaves the total alone)
        prev_unknown = len(self.unknown_vars)
        self.unknown_vars |= variables
        self.num_vars += len(self.unknown_vars) - prev_unknown
        self._see(max(variables, default=-1) + 1)

        equation = GradedANF.from_anf(anf).widened(self._width)

        if equation and equation not in self.seen:
            lead = _lead(equation)
            heapq.heappush(self.queue, (1, lead.bit_count(), lead, self._queued, PQNode(lead, equation), 0))
            self._queued += 1
            self.seen.add(equation)

    def _queue_pairs(self,
        pairs: _Pairs,
        at: int,
        rank: int
    ) -> None:
        """Queue a list of pairs at its pair `at`, under that pair's least common multiple."""
        lcm = _ints(pairs.lcms[at:at + 1])[0]
        heapq.heappush(self.queue, (rank, lcm.bit_count(), lcm, self._queued, pairs, at))
        self._queued += 1
        self._queued_pairs += 1

    def process_pending(self, *, batch_size=None):
        return self._consume_queue(num=batch_size)

    def _status(self):
        return f"Basis: {self.num_eqs} -- Queue: {len(self.queue)} -- Solved: {len(self.solved_vars)}"

    def _consume_queue(self, num=None):
        # a full reduction (no num) reports its own progress; a batch is a
        # slice of a loop its caller is running -- SplitGrob calls this
        # hundreds of times per solve -- so reporting is left to that caller
        progress = log.progress("Groebner reduction: processed") if num is None and self.queue else None

        # if no num provided, consume the whole queue
        # (-1) will decrement but never reach 0
        if num == None:
            num = -1

        # main loop
        consumed = 0
        while self.queue and num:
            if self._queued_pairs and not self.unknown_vars:
                # every variable has a value, and the values satisfy the basis,
                # so they satisfy every S-polynomial: only the queued equations
                # can still contradict them
                self.queue = [entry for entry in self.queue if type(entry[4]) is PQNode]
                heapq.heapify(self.queue)
                self._queued_pairs = 0
                continue

            entry = heapq.heappop(self.queue)
            node, at = entry[4], entry[5]
            paired = type(node) is _Pairs
            if paired:
                # the list's next pair takes its place in the queue
                self._queued_pairs -= 1
                following = int(_pair_after(node.lcms, at))
                if following >= 0:
                    self._queue_pairs(node, following, entry[0])

                # the pair's S-polynomial is formed only now
                first, lead_first = node.poly, node.lead
                second, lead_second, _ = node.pool[node.serials[at]]
                candidate = None
                if first.words == self._width and second.words == self._width:
                    # with the values found since it was queued, in one call
                    self._cover((lead_first | lead_second).bit_count())
                    zeros, ones = self._assigned or (self._nothing, self._nothing)
                    terms, starts = pair_candidate(
                        first.terms, second.terms, zeros, ones,
                        self._span, self._table, self._offsets,
                        self._unranked, self._unranked_count, _BITMAP_LIMIT
                    )
                    if starts[0] >= 0:
                        candidate = GradedANF.from_arrays(terms, starts)

                if candidate is None:
                    words = max(first.words, second.words)
                    candidate = (
                        first.times_monomial(_bits(lead_second & ~lead_first, words))
                        + second.times_monomial(_bits(lead_first & ~lead_second, words))
                    )
                    if self._assigned is not None and candidate:
                        candidate = candidate.widened(self._width).assign(*self._assigned)
            else:
                # the values found since it was queued
                candidate = node.poly
                if self._assigned is not None and candidate:
                    candidate = candidate.widened(self._width).assign(*self._assigned)

            if paired:
                if not candidate or candidate in self.seen:
                    continue
                self.seen.add(candidate)

            num -= 1
            consumed += 1

            # reduce candidate:
            reduced = self._reduce(candidate)
            reduced_lead = _lead(reduced)

            # don't process 0 equations
            if reduced_lead is None:
                if progress is not None and progress.shown:
                    progress.update_to(consumed)
                    progress.set_status(self._status())
                continue

            # raise error for contradictions:
            if reduced.is_one():
                if progress is not None:
                    progress.close(quiet=True)
                log.debug("Contradiction found after %d processed (%s)", consumed, self._status())
                raise ValueError("Inconsistent")

            # add in new eq:
            insert_idx = _bisect(self._leads, reduced_lead)
            self._insert(insert_idx, reduced, reduced_lead)

            # unit-propagate solved variables:
            if reduced_lead.bit_count() <= 1:
                finished = False
                while not finished:
                    # a variable reduces only by a basis element whose leading
                    # monomial is that variable alone; any other stays as it is
                    linear = set(self._leads)
                    new_vars = []
                    for v in self.unknown_vars:
                        if 1 << v not in linear:
                            continue
                        reduced = self._reduce(GradedANF.monomial(_bits(1 << v, self._width)))

                        if reduced.is_one():
                            self.solved_vars[v] = 1
                            new_vars.append(v)
                        elif not reduced:
                            self.solved_vars[v] = 0
                            new_vars.append(v)

                    # update unknown vars:
                    for v in new_vars:
                        self.unknown_vars.remove(v)

                    if new_vars:
                        try:
                            self._simplify()
                        except ValueError:
                            if progress is not None:
                                progress.close(quiet=True)
                            log.debug(
                                "Contradiction found during simplification after %d processed (%s)",
                                consumed, self._status(),
                            )
                            raise

                        # _simplify rebuilds the equation/lead_term lists:
                        # relocate insert_idx in the newly filtered basis
                        try:
                            insert_idx = self._leads.index(reduced_lead)
                        except ValueError:
                            insert_idx = None
                    else:
                        finished = True

            # compute/add syzygies:
            if insert_idx is not None:
                chosen, lcms, first = _pairs_with(self._mirror().leads, self._serials, insert_idx)
                if chosen.shape[0]:
                    pool = self._pool
                    pairs = _Pairs(*pool[self._serials[insert_idx]], pool, chosen, lcms)
                    self._queue_pairs(pairs, int(first), 1)

            if progress is not None and progress.shown:
                progress.update_to(consumed)
                progress.set_status(self._status())

        if progress is not None:
            progress.close(summary=(
                f"Groebner reduction: {consumed:,} processed ({self._status()})"
            ))

        return consumed

    def _simplify(self):
        zero_mask = sum(1 << v for v, val in self.solved_vars.items() if val == 0)
        ones_mask = sum(1 << v for v, val in self.solved_vars.items() if val == 1)

        # REDUCE EQUATIONS: substitute the solved variables' values, in every
        # polynomial of the basis at once
        zeros, ones = _bits(zero_mask, self._width), _bits(ones_mask, self._width)
        self._assigned = (zeros, ones)
        basis_offsets = np.zeros(len(self._polys) + 1, np.int64)
        np.cumsum([len(poly) for poly in self._polys], out=basis_offsets[1:])
        empty = np.empty((0, self._width), np.uint64)
        basis_rows = np.concatenate([poly.terms for poly in self._polys] or [empty])
        rows, offsets, starts, start_offsets = assign_each_ranked(
            basis_rows, basis_offsets, zeros, ones, self._span, self._table, self._offsets,
            self._unranked, self._unranked_count, _BITMAP_LIMIT
        )

        # a polynomial that is now the constant 1 contradicts the values
        lengths = np.diff(offsets)
        units = offsets[:-1][lengths == 1]
        if units.shape[0] and not rows[units].any(axis=1).all():
            raise ValueError("Inconsistent")

        # the nonzero ones, each once, in the order they had
        kept = np.flatnonzero(distinct_each(rows, offsets))
        bounds, start_bounds = offsets.tolist(), start_offsets.tolist()
        new_eqs = [
            GradedANF.from_arrays(rows[bounds[i]:bounds[i + 1]], starts[start_bounds[i]:start_bounds[i + 1]])
            for i in kept.tolist()
        ]

        # their leading monomials, and their variables: the union of each one's rows
        new_leads = _ints(rows[offsets[kept + 1] - 1])
        nonzero = np.flatnonzero(lengths)
        if nonzero.shape[0]:
            unions = np.bitwise_or.reduceat(rows, offsets[nonzero], axis=0)
            new_masks = _ints(unions[np.searchsorted(nonzero, kept)])
        else:
            new_masks = []

        # May need to add in a way to filter old eqs!!
        # ADD IN LINEAR EQs:
        for v, val in self.solved_vars.items():
            if v not in self._solved_polys:
                self._solved_polys[v] = _linear(v, val, self._width)

        # each solved variable's polynomial comes first: its leading monomial is the variable
        self._pool = [(self._solved_polys[v], 1 << v, 1 << v) for v in self.solved_vars]
        self._pool.extend(zip(new_eqs, new_leads, new_masks))
        self._serials = np.arange(len(self._pool), dtype=np.int64)
        self._polys = [member[0] for member in self._pool]
        self._leads = [member[1] for member in self._pool]
        self.num_eqs = len(self._polys)

        # the mirror is rebuilt when next needed
        self._basis = None


# class GroebnerEquation():
#     def __init__(self, terms = []):
#         self.terms = terms

#     def __mul__(self, scale):
#         termset = set()
#         for term in self.terms:
#             new_term = term | scale
#             if new_term in termset:
#                 termset.remove(new_term)
#             else:
#                 termset.add(new_term)
#         return GroebnerEquation(sorted(termset), key=monomial_order)

#     def __add__(self, other):
#         output = []
#         merged = heapq.merge(self.terms, other.terms, key=monomial_order)
#         for i in range(len(merged)):
#             term = merged[i]

#             j = 0
#             while (i+j < len(merged)) and merged[j] == term:
#                 j += 1

#             if (j+1) % 2:
#                 output.append(term)
#         return GroebnerEquation(output)


#     def __lt__(self,other):
#         if len(self.lead_term) < len(other.lead_term):
#             return True
#         if len(self.lead_term) > len(other.lead_term):
#             return False
#         return (
#             sorted(self.lead_term, reverse=True) <=
#             sorted(other.lead_term, reverse=True)
#         )





# # All
# class GroebnerEqStore:
#     def __init__(self):
#         self.num_vars = 0
#         self.num_eqs = 0

#         self.queues = [[], []]
#         self.equations = []

#         self.known_vars = set()
#         self.solved_vars = {}

#     # TODO: variable naming + readability
#     # TODO: needs a general cleanup pass

#     def syzygy(self,i,j):
#         f = self.equations[i]
#         g = self.equations[j]
#         return (
#             f.poly * BooleanANF([g.lead_term-f.lead_term]) +
#             g.poly * BooleanANF([f.lead_term-g.lead_term])
#         )

#     # full-reduce
#     # TODO: This needs attention (prob correct but NOT good)
#     def reduce(self, poly):
#         curr_term = lead_term(poly)
#         output = BooleanANF()

#         while curr_term:
#             selected = next(
#                 (eq for eq in self.equations if eq.lead_term <= curr_term),
#                 None # default to value to return for empty polynomials
#             )

#             if selected == None:
#                 output.terms ^= frozenset([curr_term])
#                 selected = PQNode(curr_term,BooleanANF([curr_term]))

#             poly += (
#                 BooleanANF([curr_term - selected.lead_term]) *
#                 selected.poly
#             )

#             curr_term = lead_term(poly)
#         return output + poly



#     def enqueue_equation(self, equation, extra_const = 0, identifier=None, translate_ANF = True):
#         poly = XOR(equation,CONST(extra_const)).compose(self.solved_vars)
#         new_equation = BooleanANF.from_BooleanFunction(poly)
#         self.known_vars |= set(poly.idxs_used())

#         if new_equation.terms:# and (new_equation not in self.seen):
#             heapq.heappush(self.queues[1], PQNode(lead_term(new_equation), new_equation))
#             #self.seen.add(new_equation)

#     def _consume_queue(self, num=None, verbose = False):
#         # if no num provided, consume the whole queue
#         # (-1) will decrement but never reach 0
#         if num == None:
#             num = -1

#         # main loop
#         reorder = 0
#         while self.queues[0] or (self.queues[1] and num):
#             # pop from the highest priority queue w/ items:
#             for queue_idx in range(len(self.queues)):
#                 if self.queues[queue_idx]:
#                     candidate = heapq.heappop(self.queues[queue_idx]).poly

#                     # count only when pulling from main queue
#                     if queue_idx == 0:
#                         reorder += 1
#                     if queue_idx == 1:
#                         print("REORDER COST: ", reorder)
#                         reorder = 0
#                         num -= 1

#                     break

#             # check equation validity:
#             if candidate.terms == set([frozenset()]):
#                 return False
#                 # raise ValueError("Inconsistent equations")

#             #print("C: ", candidate)
#             # reduce candidate:
#             reduced = self.reduce(candidate)
#             reduced_lead = lead_term(reduced)
#             #print("R: ", reduced)

#             if not reduced.terms:
#                 continue

#             # mark known vars:
#             if len(reduced_lead) == 1:
#                 if reduced.terms == {reduced_lead}:
#                     self.solved_vars[tuple(reduced_lead)[0]] = 0
#                 if reduced.terms == {reduced_lead,frozenset()}:
#                     self.solved_vars[tuple(reduced_lead)[0]] = 1


#             # split and reinsert equations (queue 0)
#             node = PQNode(reduced_lead,reduced)
#             insertion_idx = bisect.bisect(self.equations, node)

#             for idx in range(insertion_idx, len(self.equations)):
#                 heapq.heappush(self.queues[0], self.equations[idx])

#             self.equations = self.equations[:insertion_idx]
#             self.equations.append(node)

#             # compute/add syzygies:
#             if queue_idx == 1: #VALIDATE THIS LINE
#                 count = 0
#                 for eq_idx in range(len(self.equations) - 1):
#                     # coprime lead terms won't lead to good sysygies
#                     if not (
#                         self.equations[-1].lead_term &
#                         self.equations[eq_idx].lead_term
#                     ):
#                         continue

#                     s_poly = self.syzygy(-1, eq_idx)
#                     if s_poly.terms: # and s_poly not in self.seen:
#                         heapq.heappush(self.queues[1], PQNode(lead_term(s_poly), s_poly))
#                         #self.seen.add(s_poly)
#                         count += 1

#                 if verbose: print(f"added {count} to queue. Queue length: {len(self.queue)}")

#         self.num_eqs = len(self.equations)
#         return True

#     def solved_vars2(self):
#         new_vars = {}
#         for v in self.known_vars:
#             reduced = self.reduce(BooleanANF([[v]]))

#             if reduced == BooleanANF([True]):
#                 #self.solved_vars[v] = CONST(1)
#                 new_vars[v] = CONST(1)
#             elif reduced == BooleanANF([]):
#                 #self.solved_vars[v] = CONST(0)
#                 new_vars[v] = CONST(0)
#         return new_vars

