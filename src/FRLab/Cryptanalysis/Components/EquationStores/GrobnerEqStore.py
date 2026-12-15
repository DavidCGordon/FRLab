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
highest variable seen, and the basis is mirrored in three arrays (its
polynomials' rows one after another, where each begins, and the leading
monomials), so that a whole top-reduction runs in one compiled call
(`GradedANF.reduce_by`): a reduction takes hundreds of small steps, which cost
microseconds each from Python. The mirror is rebuilt, lazily, when the basis
changes.
"""
import heapq
from functools import cmp_to_key

import numpy as np

from FRLab.Reporting import get_logger

from FRLab.BooleanLogic.BooleanANF import BooleanANF
from FRLab.BooleanLogic.FunctionInputs import CONST
from FRLab.BooleanLogic.GradedANF import GradedANF, assign_each, reduce_by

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
    """A queued polynomial, ordered by its leading monomial, smallest first.

    Equal leading monomials compare as less, as the store's queue always has.
    """
    __slots__ = ("lead_term", "poly")

    def __init__(self,
        lead_monomial: int,
        poly: GradedANF
    ):
        self.poly = poly
        self.lead_term = lead_monomial

    def __lt__(self, other: "PQNode") -> bool:
        mine, theirs = self.lead_term.bit_count(), other.lead_term.bit_count()
        if mine != theirs:
            return mine < theirs
        return self.lead_term <= other.lead_term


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
        self.queue: list[PQNode] = []
        self._polys: list[GradedANF] = []
        self._leads: list[int] = []
        self._width = 1
        self._basis = None
        self._solved_polys: dict[int, GradedANF] = {}

        self.unknown_vars = set()
        self.solved_vars = {}

    @property
    def equations(self) -> list[BooleanANF]:
        """The basis, as `BooleanANF` polynomials."""
        return [poly.to_anf() for poly in self._polys]

    @property
    def lead_terms(self) -> list[frozenset[int]]:
        """The basis' leading monomials, as sets of variables."""
        return [_variables(lead) for lead in self._leads]

    def _mirror(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The basis as `reduce_by` takes it: rows, offsets and leading monomials, built when first needed."""
        if self._basis is None:
            empty = np.empty((0, self._width), np.uint64)
            rows = np.concatenate([poly.terms for poly in self._polys] or [empty])

            offsets = np.zeros(len(self._polys) + 1, np.int64)
            np.cumsum([len(poly) for poly in self._polys], out=offsets[1:])

            leads = np.array([poly.terms[-1] for poly in self._polys], np.uint64).reshape(-1, self._width)
            self._basis = (rows, offsets, leads)

        return self._basis

    def _widen_to(self, words: int) -> None:
        """Give every polynomial in the store `words` words, if it has fewer."""
        if words <= self._width:
            return
        self._width = words
        self._polys = [poly.widened(words) for poly in self._polys]
        self._solved_polys = {v: poly.widened(words) for v, poly in self._solved_polys.items()}
        self._basis = None

    def _insert(self,
        index: int,
        poly: GradedANF,
        lead: int
    ) -> None:
        self._leads.insert(index, lead)
        self._polys.insert(index, poly)
        self.num_eqs += 1

        if self._basis is not None:
            # splice the polynomial into the mirror rather than rebuilding it
            rows, offsets, leads = self._basis
            at = offsets[index]

            rows = np.concatenate((rows[:at], poly.terms, rows[at:]))
            offsets = np.concatenate((offsets[:index + 1], offsets[index:] + len(poly)))
            leads = np.concatenate((leads[:index], poly.terms[-1:], leads[index:]))
            self._basis = (rows, offsets, leads)

    def _words(self) -> int:
        """The words a bitset needs to hold every variable the store has seen, solved or not."""
        highest = max(max(self.unknown_vars, default=0), max(self.solved_vars, default=0))
        return max(1, -(-(highest + 1) // 64))

    def _reduce(self, poly: GradedANF) -> GradedANF:
        poly = poly.widened(self._width)
        return GradedANF.from_arrays(*reduce_by(poly.terms, poly.starts, *self._mirror()))

    def reduce(self, poly):
        """Top-reduce a polynomial against the basis.

        :param poly: The polynomial.
        :type poly: BooleanANF | GradedANF
        :return: The remainder, of the type given.
        :rtype: BooleanANF | GradedANF
        """
        if isinstance(poly, GradedANF):
            return self._reduce(poly)
        return self._reduce(GradedANF.from_anf(poly)).to_anf()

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
        self._widen_to(self._words())

        equation = GradedANF.from_anf(anf).widened(self._width)

        if equation and equation not in self.seen:
            heapq.heappush(self.queue, PQNode(_lead(equation), equation))
            self.seen.add(equation)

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
            candidate = heapq.heappop(self.queue).poly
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
                count = 0
                for eq_idx in range(self.num_eqs):
                    if eq_idx == insert_idx:
                        continue

                    # coprime lead terms won't lead to good sysygies
                    if not (self._leads[insert_idx] & self._leads[eq_idx]):
                        continue

                    s_poly = self._syzygy(insert_idx, eq_idx)
                    if s_poly and s_poly not in self.seen:
                        heapq.heappush(self.queue, PQNode(_lead(s_poly), s_poly))
                        self.seen.add(s_poly)
                        count += 1

            if progress is not None and progress.shown:
                progress.update_to(consumed)
                progress.set_status(self._status())

        if progress is not None:
            progress.close(summary=(
                f"Groebner reduction: {consumed:,} processed ({self._status()})"
            ))

        return consumed

    def _simplify(self):
        seen_set = set()
        new_eqs = []

        zero_mask = sum(1 << v for v, val in self.solved_vars.items() if val == 0)
        ones_mask = sum(1 << v for v, val in self.solved_vars.items() if val == 1)

        # REDUCE EQUATIONS: substitute the solved variables' values, in every
        # polynomial of the basis at once
        zeros, ones = _bits(zero_mask, self._width), _bits(ones_mask, self._width)
        mirror_rows, mirror_offsets, _ = self._mirror()
        rows, offsets, starts, start_offsets = assign_each(mirror_rows, mirror_offsets, zeros, ones)
        for i in range(len(self._polys)):
            new_equation = GradedANF.from_arrays(
                rows[offsets[i]:offsets[i + 1]],
                starts[start_offsets[i]:start_offsets[i + 1]]
            )
            if new_equation.is_one():
                raise ValueError("Inconsistent")

            if new_equation and new_equation not in seen_set:
                seen_set.add(new_equation)
                new_eqs.append(new_equation)

        # May need to add in a way to filter old eqs!!
        # ADD IN LINEAR EQs:
        for v, val in self.solved_vars.items():
            if v not in self._solved_polys:
                self._solved_polys[v] = _linear(v, val, self._width)

        prefix = [self._solved_polys[v] for v in self.solved_vars]
        self._polys = prefix + new_eqs
        self.num_eqs = len(self._polys)

        # the leading monomials, and a mirror to be rebuilt when next needed
        self._leads = []
        for eq in self._polys:
            lt = _lead(eq)
            if lt:
                self._leads.append(lt)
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

