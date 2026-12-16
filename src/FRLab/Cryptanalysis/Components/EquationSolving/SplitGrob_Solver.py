"""Split Groebner solver -- branch-and-prune over GF(2) polynomials.

Picks an unsolved variable and guesses both of its values, each guess in a
Groebner store of its own, and processes the branches in alternating
batches. The wrong guess should hit an algebraic inconsistency quickly (the
correct branch tends to churn through many non-informative syzygies). When
a branch detects a contradiction, the variable's value is confirmed and the
surviving branch's store is carried forward to split on the next variable.

The branches form a tree of guesses with a store at each leaf
(`_GuessTree`). With two leaves, the default, one variable is guessed at a
time. With more, the leaves guess several variables deep at once, and a
refuted leaf confirms its sibling's guess under the guesses above the two:
a system in which no single guess leads to a contradiction may be refuted
quickly under several.

Occasionally no guess ever contradicts -- being algebraically consistent
doesn't prove a guess matches the real keystream, just that it doesn't
violate the (possibly incomplete) equations gathered so far. So whenever a
branch fully determines the system, it's checked directly against the real
keystream. If it matches, that's the answer. If not, the guess was wrong
despite being consistent, and the branch is refuted like one that reached
a contradiction.

At INFO the loop is one progress bar: variables confirmed for the system
itself, out of those unsolved at the start. At DEBUG it also counts the
rounds, with the tree's leaves and refutations as its status, and logs a
line for each refuted branch.
"""
import copy
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from FRLab import Threads
from FRLab.Reporting import get_logger

from FRLab.BooleanLogic.FunctionInputs import CONST, VAR
from FRLab.BooleanLogic.Gates import XOR

from FRLab.Cryptanalysis.Components.Adapters.store_repr import to_anf_list
from FRLab.Cryptanalysis.Components.EquationStores.GrobnerEqStore import (
    GroebnerEqStore,
    PQNode,
)

log = get_logger(__name__)

_BRANCH_BATCH_SIZE = 50

# The threads the leaves of the guess tree run their batches on, when the
# solver is allowed more than one, and how many they are. A pool of the
# solver's own: a batch runs FRLab operations, and those may wait on
# `Threads.pool()`.
_branch_pool: ThreadPoolExecutor | None = None
_branch_pool_size = 0

# The automatic choice of the number of leaves (`leaves="auto"`) starts from
# the depth that leaves this many variables unguessed (`_choose_depth`), and
# from no deeper than `_PROBE_DEEPEST`: every leaf is a store held at once.
_PROBE_LEFT = 4
_PROBE_DEEPEST = 12

# ── the compiled search ──────────────────────────────────────────────────────
#
# The same branch-and-prune, with linear algebra in place of a Groebner basis:
# a node substitutes its guesses into every equation, eliminates over the
# monomials that remain (each a column, the highest degree first), and reads
# off what the reduced rows force: 1 = 0 (the guesses contradict), a monomial
# equal to 1 (each of its variables is 1), a variable equal to 0. It repeats
# until nothing more is forced, then guesses the variable in the most
# monomials. A node keeps nothing but its two bitmasks, so the subtrees are
# independent, and the kernels release the GIL: they run at once on threads.
# The search returns at the first solution that passes verification.

# a monomial's key is (degree << 58) | bitmask, so the variables are 0..57
_DEGREE_SHIFT = 58
_MAX_VARIABLE = _DEGREE_SHIFT - 1

# the most solution families the search checks before it gives the system to
# the Groebner loop
_FAMILY_LIMIT = 4096


@njit(cache=True, nogil=True, inline="always")
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True, nogil=True)
def _propagate(monos, offsets, zeros, ones, work, keys):
    """Substitute, eliminate, and assign what is forced, to a fixed point.

    :return: `(status, zeros, ones, rows_left, branch)`: status 0 for a contradiction, 1 otherwise;
        `branch` is the variable in the most remaining monomials (-1 if no equation remains).
    """
    one = np.uint64(1)
    m = offsets.shape[0] - 1
    row_start = np.empty(m + 1, np.int64)

    while True:
        # substitute into every equation, cancelling equal monomials
        total = 0
        rows = 0
        row_start[0] = 0
        for e in range(m):
            begin = total
            for k in range(offsets[e], offsets[e + 1]):
                mono = monos[k]
                if mono & zeros:
                    continue
                mono &= ~ones
                work[total] = (_popcount(mono) << np.uint64(_DEGREE_SHIFT)) | mono
                total += 1
            if total == begin:
                continue
            part = work[begin:total]
            part.sort()
            kept = begin
            k = begin
            while k < total:
                if k + 1 < total and work[k] == work[k + 1]:
                    k += 2
                    continue
                work[kept] = work[k]
                kept += 1
                k += 1
            total = kept
            if total == begin:
                continue
            if total == begin + 1 and work[begin] == 0:
                return 0, zeros, ones, 0, -1
            rows += 1
            row_start[rows] = total

        if rows == 0:
            return 1, zeros, ones, 0, -1

        # the columns: the distinct monomials, by degree then value; the constant is column 0 if present
        keys[:total] = work[:total]
        cols_sorted = keys[:total]
        cols_sorted.sort()
        ncols = 0
        for k in range(total):
            if k == 0 or cols_sorted[k] != cols_sorted[k - 1]:
                cols_sorted[ncols] = cols_sorted[k]
                ncols += 1
        columns = cols_sorted[:ncols]
        has_const = columns[0] == 0

        words = (ncols + 63) >> 6
        matrix = np.zeros((rows, words), np.uint64)
        for r in range(rows):
            for k in range(row_start[r], row_start[r + 1]):
                c = np.searchsorted(columns, work[k])
                matrix[r, c >> 6] |= one << np.uint64(c & 63)

        # reduced row echelon form, from the highest monomial down
        rank = 0
        lead = np.empty(rows, np.int64)
        for c in range(ncols - 1, -1, -1):
            w, b = c >> 6, np.uint64(c & 63)
            pivot = -1
            for r in range(rank, rows):
                if (matrix[r, w] >> b) & one:
                    pivot = r
                    break
            if pivot < 0:
                continue
            if pivot != rank:
                for x in range(words):
                    t = matrix[rank, x]
                    matrix[rank, x] = matrix[pivot, x]
                    matrix[pivot, x] = t
            for r in range(rows):
                if r != rank and (matrix[r, w] >> b) & one:
                    for x in range(w + 1):
                        matrix[r, x] ^= matrix[rank, x]
            lead[rank] = c
            rank += 1
            if rank == rows:
                break

        # read off what is forced: 1 = 0, a monomial equal to 1, a variable equal to 0
        new_zeros = np.uint64(0)
        new_ones = np.uint64(0)
        for r in range(rank):
            c = lead[r]
            if c == 0 and has_const:
                return 0, zeros, ones, 0, -1
            rest_empty = True
            rest_const = False
            for x in range(words):
                word = matrix[r, x]
                if x == c >> 6:
                    word &= ~(one << np.uint64(c & 63))
                if x == 0 and has_const and word & one:
                    rest_const = True
                    word &= ~one
                if word:
                    rest_empty = False
                    break
            if not rest_empty:
                continue
            mono = columns[c] & ((one << np.uint64(_DEGREE_SHIFT)) - one)
            if rest_const:
                new_ones |= mono
            elif _popcount(mono) == 1:
                new_zeros |= mono

        if new_zeros & new_ones:
            return 0, zeros, ones, 0, -1
        if new_zeros == 0 and new_ones == 0:
            # the variable in the most monomials of what remains
            counts = np.zeros(64, np.int64)
            for k in range(total):
                mono = work[k] & ((one << np.uint64(_DEGREE_SHIFT)) - one)
                while mono:
                    low = mono & (~mono + one)
                    counts[_popcount(low - one)] += 1
                    mono ^= low
            return 1, zeros, ones, rows, np.argmax(counts)

        zeros |= new_zeros
        ones |= new_ones


@njit(cache=True, nogil=True)
def _search(monos, offsets, open_nodes, stop):
    """Search depth first from the open nodes until a family of solutions is found, they run out, or `stop[0]` is set.

    :param open_nodes: The nodes to search below, one `(zeros, ones)` a row, the last searched first.
    :param stop: Set `stop[0]` from another thread to end the search at its next node.
    :return: `(status, zeros, ones, nodes, open_nodes)`: status 0 when every
        node is exhausted, 1 with a family (the variables of the system in
        neither `zeros` nor `ones` are free), 2 when stopped; then the nodes
        visited, and the nodes still open, to search on from.
    """
    one = np.uint64(1)
    none = np.uint64(0)
    work = np.empty(monos.shape[0], np.uint64)
    keys = np.empty(monos.shape[0], np.uint64)

    # a node opens two and closes one, and a path guesses each variable once
    stack = np.empty((open_nodes.shape[0] + 2 * _DEGREE_SHIFT + 2, 2), np.uint64)
    top = open_nodes.shape[0]
    stack[:top] = open_nodes
    nodes = 0

    while top:
        if stop[0]:
            return 2, none, none, nodes, stack[:top].copy()

        top -= 1
        z, o = stack[top, 0], stack[top, 1]
        nodes += 1
        status, z, o, rows, branch = _propagate(monos, offsets, z, o, work, keys)
        if status == 0:
            continue
        if rows == 0:
            return 1, z, o, nodes, stack[:top].copy()

        bit = one << np.uint64(branch)
        stack[top, 0], stack[top, 1] = z | bit, o
        stack[top + 1, 0], stack[top + 1, 1] = z, o | bit
        top += 2

    return 0, none, none, nodes, stack[:0].copy()


@njit(cache=True, nogil=True)
def _expand(monos, offsets, zeros, ones):
    """One node: what `_propagate` forces below `(zeros, ones)`, and the variable to branch on."""
    work = np.empty(monos.shape[0], np.uint64)
    keys = np.empty(monos.shape[0], np.uint64)
    return _propagate(monos, offsets, zeros, ones, work, keys)


def _system(grob_store):
    """The store's equations as the compiled search takes them, or None if it does not take them.

    :return: `(monos, offsets, zeros, ones)`: every monomial as a bitmask of
        its variables, equation `e` being `monos[offsets[e]:offsets[e + 1]]`,
        and the variables the store has solved to 0 and to 1.
    :rtype: tuple[np.ndarray, np.ndarray, int, int] | None
    """
    variables = grob_store.unknown_vars | set(grob_store.solved_vars)
    if grob_store._width != 1 or any(v > _MAX_VARIABLE for v in variables):
        return None

    # a queued pair is a consequence of the basis, which is listed below
    rows = [entry[4].poly.terms[:, 0] for entry in grob_store.queue if type(entry[4]) is PQNode]
    rows += [poly.terms[:, 0] for poly in grob_store._polys]
    offsets = np.zeros(len(rows) + 1, np.int64)
    if rows:
        np.cumsum([row.shape[0] for row in rows], out=offsets[1:])
        monos = np.ascontiguousarray(np.concatenate(rows), np.uint64)
    else:
        monos = np.empty(0, np.uint64)

    zeros = sum(1 << int(v) for v, value in grob_store.solved_vars.items() if value == 0)
    ones = sum(1 << int(v) for v, value in grob_store.solved_vars.items() if value == 1)
    return monos, offsets, zeros, ones


def _search_first(monos, offsets, zeros, ones, threads, check):
    """Search below `(zeros, ones)` and return at the first family of solutions that `check` accepts.

    The subtrees under a shallow frontier are searched on `threads` threads.
    Each family is checked as soon as it is found, one at a time, and the
    first one accepted stops every thread at its next node.

    :param check: Called with a family, the bitmasks of the variables it sets
        to 0 and to 1 (a variable in neither is free); returns a `SolveResult`
        whose state is None if the family holds no solution.
    :return: `(result, nodes, families, complete)`: the accepted result, or
        None; the nodes visited; the families checked; and whether the search
        ran to its end, which it does not past `_FAMILY_LIMIT` families.
    :rtype: tuple[SolveResult | None, int, int, bool]
    """
    stop = np.zeros(1, np.uint8)
    lock = threading.Lock()
    accepted = None
    families = 0
    complete = True

    def consider(z, o):
        # True when the search is over
        nonlocal accepted, families, complete
        with lock:
            if stop[0]:
                return True

            families += 1
            result = check(int(z), int(o))
            if result.state is not None:
                accepted = result
                stop[0] = 1
                return True

            if families >= _FAMILY_LIMIT:
                complete = False
                stop[0] = 1
                return True
        return False

    # breadth first until there is a subtree for every thread a few times over
    nodes = 0
    frontier = [(np.uint64(zeros), np.uint64(ones))]
    while frontier and threads > 1 and len(frontier) < 4 * threads:
        grown = []
        for z, o in frontier:
            status, z, o, rows, branch = _expand(monos, offsets, z, o)
            nodes += 1
            if status == 0:
                continue
            if rows == 0:
                if consider(z, o):
                    return accepted, nodes, families, complete
                continue
            bit = np.uint64(1 << int(branch))
            grown.append((z | bit, o))
            grown.append((z, o | bit))
        frontier = grown

    def subtree(node):
        visited = 0
        open_nodes = np.array([node], np.uint64)
        while open_nodes.shape[0]:
            status, z, o, count, open_nodes = _search(monos, offsets, open_nodes, stop)
            visited += int(count)
            if status != 1 or consider(z, o):
                break
        return visited

    if threads > 1 and len(frontier) > 1:
        with ThreadPoolExecutor(threads) as pool:
            nodes += sum(pool.map(subtree, frontier))
    else:
        nodes += sum(subtree(node) for node in frontier)

    return accepted, nodes, families, complete


def _split(grob_store, queued=frozenset()):
    """Pick the next unsolved variable in `grob_store` and fork it: the
    store becomes the var=0 branch in place (no copy), and a single
    deepcopy becomes the var=1 branch.

    :param queued: Variables the store was already split on whose guess is
        still in its queue: unsolved, but not to be guessed again.
    :type queued: Collection[int]
    :return: ``(var, store_0, store_1)``, or ``None`` if every variable
        in `grob_store` is already solved or guessed.
    :rtype: tuple[int, GroebnerEqStore, GroebnerEqStore] | None
    """
    unsolved = sorted(grob_store.unknown_vars - set(grob_store.solved_vars.keys()) - set(queued))
    if not unsolved:
        return None
    var = unsolved[-1] # works better for CMPRs
    store_1 = copy.deepcopy(grob_store)
    grob_store.enqueue_equation(VAR(var))
    store_1.enqueue_equation(XOR(VAR(var), CONST(1)))

    # what the guesses change is looked at first: this one's, and those still queued
    front = {var, *queued}
    grob_store.prioritize(front)
    store_1.prioritize(front)
    return var, grob_store, store_1


def _batch(store: GroebnerEqStore) -> bool:
    """Run one batch of a store's queue.

    :param store: The store.
    :type store: GroebnerEqStore
    :return: False if the store reached a contradiction.
    :rtype: bool
    """
    try:
        store.process_pending(batch_size=_BRANCH_BATCH_SIZE)
    except ValueError:
        return False
    return True


def _leaf_pool(threads: int) -> ThreadPoolExecutor | None:
    """The solver's own pool of `threads` threads, started when first asked for.

    :param threads: The number of threads.
    :type threads: int
    :return: The pool; None for fewer than two threads.
    :rtype: ThreadPoolExecutor | None
    """
    global _branch_pool, _branch_pool_size
    if threads < 2:
        return None
    if _branch_pool is None or _branch_pool_size != threads:
        _branch_pool = ThreadPoolExecutor(threads, thread_name_prefix="FRLab-split")
        _branch_pool_size = threads
    return _branch_pool


def _refutation_seconds(
    store: GroebnerEqStore,
    guesses: dict[int, int],
    limit: float
) -> float | None:
    """Time a copy of a store until it contradicts some guesses.

    :param store: The system; it is left as it is.
    :type store: GroebnerEqStore
    :param guesses: The value guessed for each of some variables.
    :type guesses: dict[int, int]
    :param limit: The seconds after which to stop.
    :type limit: float
    :return: The seconds, making the copy included; None if the copy reached
        no contradiction within `limit`, or emptied its queue without one.
    :rtype: float | None
    """
    started = time.perf_counter()
    trial = copy.deepcopy(store)
    for var, value in guesses.items():
        trial.enqueue_equation(XOR(VAR(var), CONST(1)) if value else VAR(var))
    trial.prioritize(guesses)

    while trial.queue and time.perf_counter() - started < limit:
        if not _batch(trial):
            return time.perf_counter() - started
    return None


def _choose_depth(store: GroebnerEqStore) -> int:
    """Choose how many variables to guess at once, by timing refutations.

    The variables are guessed in the order `_split` takes them. Guessing $`d`$
    of them leaves $`2^d`$ assignments to refute or confirm, so a depth is
    priced at $`2^d`$ times the seconds a copy of the store takes to
    contradict one assignment, the faster of two drawn at random. Depths are
    priced from the one that leaves `_PROBE_LEFT` variables unguessed, or
    `_PROBE_DEEPEST` if that is less deep, downward. Each has a time limit of
    twice the seconds at which it would cost as much as the cheapest so far,
    and the search ends at the second depth in a row that is not cheaper.

    :param store: The system; it is left as it is.
    :type store: GroebnerEqStore
    :return: The cheapest depth, at least 1; 1 if no assignment was refuted.
    :rtype: int
    """
    unsolved = sorted(store.unknown_vars - set(store.solved_vars.keys()), reverse=True)
    rng = random.Random(0)
    chosen, least = 1, float("inf")

    depth = max(1, min(len(unsolved) - _PROBE_LEFT, _PROBE_DEEPEST))
    dearer = 0
    while depth >= 1 and len(unsolved) >= 2 and dearer < 2:
        guessed = unsolved[:depth]
        cubes = set()
        while len(cubes) < 2:
            cubes.add(tuple(rng.randint(0, 1) for _ in guessed))

        # a shallow depth is also held to a quarter of the cheapest cost
        limit = min(2 * least / 2 ** depth, least / 4)
        fastest = None
        for cube in sorted(cubes):
            seconds = _refutation_seconds(store, dict(zip(guessed, cube)), limit)
            if seconds is not None and (fastest is None or seconds < fastest):
                fastest = seconds

        if fastest is not None and 2 ** depth * fastest < least:
            chosen, least = depth, 2 ** depth * fastest
            dearer = 0
        else:
            dearer += 1
        depth -= 1

    return chosen


class _Node:
    """A node of the guess tree.

    A leaf holds the system under the guesses on the path to it. An inner
    node holds the variable its two children guess: 0 in the first, 1 in the
    second.
    """
    __slots__ = ("age", "children", "depth", "parent", "store", "var")

    def __init__(self,
        store: GroebnerEqStore,
        parent: "_Node | None",
        depth: int
    ):
        self.store = store
        self.parent = parent
        self.depth = depth
        # an inner node's variable and children; a leaf has none
        self.var = None
        self.children = None
        # the rounds a leaf has run since it was made or took its parent's place
        self.age = 0


class _GuessTree:
    """The split over several variables at once: a tree of guesses with a store at each leaf.

    The two children of a node assume its variable is 0 and 1, and a leaf
    holds the system under the guesses on the path to it, so every
    assignment of the variables agrees with the guesses of exactly one leaf.
    A round runs one batch of every leaf.

    A leaf is refuted when it reaches a contradiction, or determines the
    system to a state the keystream rejects: the system has no solution
    under its guesses. A solution under the guesses above the leaf then
    gives the variable its parent guesses the value of the leaf's sibling,
    so the sibling's subtree takes the parent's place; a sibling that is a
    leaf keeps the basis it has computed. When the parent is the root, the
    variable has that value in the system itself, and it is kept in `facts`.
    After a round, leaves are split on their highest unsolved variable
    (`_split`), the shallowest first and of those the one that has run
    longest, until the tree has `leaves` leaves again.

    With two leaves, one variable is guessed at a time, and each refutation
    hands the surviving branch to the next variable.

    :param store: The system; it becomes one of the leaves.
    :type store: GroebnerEqStore
    :param leaves: The number of leaves to keep, at least 2.
    :type leaves: int
    :param size: The number of state bits.
    :type size: int
    :param matches: Decides whether a candidate state is the right one.
    :type matches: Callable[[np.ndarray[np.uint8]], bool]
    :param pool: The threads the leaves' batches run on; None for the caller's.
    :type pool: ThreadPoolExecutor | None
    """

    def __init__(self,
        store: GroebnerEqStore,
        leaves: int,
        size: int,
        matches,
        pool: ThreadPoolExecutor | None
    ):
        self.leaves = leaves
        self.size = size
        self.matches = matches
        self.pool = pool
        self.root = _Node(store, None, 0)
        self.live = [self.root]
        # the variables confirmed at the root and not yet read: (variable, value)
        self.facts: list[tuple[int, int]] = []
        self.rounds = 0
        self.forks = 0
        self.refuted = 0
        self._refill()

    @property
    def settled(self) -> bool:
        """Whether nothing is left to guess: the tree is one leaf, and every variable it has seen is solved."""
        return self.root.children is None and self.root.store.is_determined

    def _refill(self) -> None:
        """Split leaves until the tree has `leaves` of them, or none of them has an unsolved variable."""
        while len(self.live) < self.leaves:
            # the shallowest leaf that splits, and of those the one that has run longest
            split = None
            for leaf in sorted(self.live, key=lambda leaf: (leaf.depth, -leaf.age)):
                # the guesses above it that its store has not taken in yet
                queued = set()
                node = leaf
                while node.parent is not None:
                    node = node.parent
                    if node.var not in leaf.store.solved_vars:
                        queued.add(node.var)

                split = _split(leaf.store, queued)
                if split is not None:
                    break
            if split is None:
                return

            leaf.var, store_0, store_1 = split
            leaf.children = [_Node(store_0, leaf, leaf.depth + 1), _Node(store_1, leaf, leaf.depth + 1)]
            leaf.store = None
            self.live.remove(leaf)
            self.live.extend(leaf.children)
            self.forks += 1

    def _refute(self, leaf: _Node) -> None:
        """Remove a leaf under whose guesses the system has no solution.

        :param leaf: The leaf.
        :type leaf: _Node
        :raises ValueError: If the leaf is the root: the system has no solution.
        """
        self.live.remove(leaf)
        self.refuted += 1
        parent = leaf.parent
        if parent is None:
            raise ValueError("Inconsistent")

        # the sibling's subtree takes the parent's place
        value = 1 if parent.children[0] is leaf else 0
        sibling = parent.children[value]
        var = parent.var
        above = parent.parent
        sibling.parent = above
        if above is None:
            self.root = sibling
            self.facts.append((var, value))
        elif above.children[0] is parent:
            above.children[0] = sibling
        else:
            above.children[1] = sibling
        log.debug(
            "x_%d = %d) refuted under %d other guesses => x_%d = %d) confirmed there",
            var, 1 - value, parent.depth, var, value,
        )

        # each of its nodes is one guess shallower
        below = [sibling]
        while below:
            node = below.pop()
            node.depth -= 1
            if node.children is not None:
                below.extend(node.children)

        if sibling.children is None:
            # a leaf holds the variable's value from here on
            sibling.age = 0
            store = sibling.store
            if store.solved_vars.get(var) != value:
                store.solved_vars[var] = value
                store.unknown_vars.discard(var)
                try:
                    store._simplify()
                except ValueError:
                    self._refute(sibling)

    def round(self) -> np.ndarray | None:
        """Run one batch of every leaf, remove the refuted leaves, and split leaves in their place.

        A leaf that has determined the system is checked against the
        keystream, except the root: once the tree is one leaf with nothing
        left to guess (`settled`), the caller checks its state, with the
        variables no equation mentions still free.

        :return: The state a leaf determined, if it is the right one; otherwise None.
        :rtype: np.ndarray[np.uint8] | None
        :raises ValueError: If every leaf is refuted: the system has no solution.
        """
        self.rounds += 1

        # one after the other, or at once (the reduction a batch spends its
        # time in releases the GIL)
        leaves = list(self.live)
        if self.pool is None or len(leaves) == 1:
            consistent = [_batch(leaf.store) for leaf in leaves]
        else:
            consistent = list(self.pool.map(_batch, [leaf.store for leaf in leaves]))

        # the contradictions first: a leaf whose sibling goes takes its
        # parent's place before it is looked at
        for leaf, fine in zip(leaves, consistent):
            leaf.age += 1
            # an earlier refutation may have taken it out already
            if not fine and leaf in self.live:
                self._refute(leaf)

        for leaf, fine in zip(leaves, consistent):
            # the root with nothing left to guess is the caller's to check
            if not fine or leaf not in self.live or leaf is self.root or not leaf.store.is_determined:
                continue

            # Being algebraically consistent only proves a leaf doesn't
            # violate the equations gathered so far -- it doesn't prove its
            # guesses are correct. Check directly against the real keystream
            # before trusting it.
            candidate = np.zeros(self.size, dtype=np.uint8)
            for i, val in leaf.store.solved_vars.items():
                candidate[i] = val
            if self.matches(candidate):
                return candidate
            log.debug("A branch is consistent, but its state has the wrong keystream")
            self._refute(leaf)

        self._refill()
        return None


@log.stage("Split-Groebner solve")
def solve(
    equation_store,
    feedback_fn, output_fn, keystream,
    test_length=1000, verify=None, simplify_mode=None,
    engine="groebner", threads=None, leaves=2,
):
    """Solve a GF(2) system via batch branch-and-prune over Groebner bases.

    Loads equations into a GroebnerEqStore without initial reduction,
    then picks unsolved variables one at a time, guessing both values
    (0 and 1) and processing alternating batches. The wrong guess
    should hit an algebraic inconsistency quickly; when it does,
    the variable's value is confirmed and the surviving branch's store
    is carried forward to split on the next unsolved variable. This
    repeats until a branch fully determines the system.

    With more than two `leaves` the branches guess several variables deep
    at once (`_GuessTree`): each leaf of a tree of guesses is a store, a
    refuted leaf confirms its sibling's guess under the guesses above the
    two, and a leaf is split on a further variable in its place.

    Full determination is checked directly against the real keystream
    before being trusted -- it only proves consistency with the equations
    gathered so far, not that the guess is actually correct. A mismatch
    means the guess was wrong despite being consistent; the branch is
    refuted and splitting continues.

    Any variables left unresolved (not referenced by any equation) are
    delegated to :func:`GuessSolver.guess_and_solve` for keystream
    verification.

    :param equation_store: Any equation store (converted to
        GroebnerEqStore if needed).
    :param feedback_fn: The register's feedback function.
    :type feedback_fn: FeedbackFunction
    :param output_fn: The output function for keystream generation.
    :type output_fn: BooleanFunction
    :param keystream: The observed keystream to verify against.
    :type keystream: np.ndarray[np.uint8]
    :param test_length: Number of keystream bits to use for verification.
    :type test_length: int
    :param verify: Decides whether a candidate initial state is correct, in
        place of comparing its keystream with `keystream` (which may then be
        None). Forwarded to :func:`GuessSolver.guess_and_solve`.
    :type verify: Callable[[np.ndarray[np.uint8]], bool] | None
    :param simplify_mode: Simplification strategy for the GroebnerEqStore.
    :type simplify_mode: str | None
    :param engine: `"groebner"`, the default, runs the split over Groebner
        bases described above. `"linearized"` runs a compiled search in its
        place when the system has at most 58 variables: it substitutes
        guesses, eliminates over the monomials, reads off what is forced, and
        guesses again below a guess that does not conflict, so it is not the
        split and its cost grows with every guess it nests.
    :type engine: str
    :param threads: The threads the solver may use, `FRLab.get_num_threads()`
        when None: with two or more, the branches run their batches at once,
        on at most that many threads, and the compiled search runs its
        subtrees on all of them.
    :type threads: int | None
    :param leaves: The number of branches kept at once, at least 2. With 2,
        the default, one variable is guessed at a time; `2**d` branches guess
        `d` variables deep, which costs that many stores and pays when no
        shallower guess leads to a contradiction. `"auto"` chooses the depth
        before the loop starts (`_choose_depth`): it times how long a copy of
        the system takes to contradict a random guess of `d` variables, for
        decreasing `d`, and takes the `d` at which $`2^d`$ such refutations
        cost least. The choice follows those times, so it can differ between
        runs.
    :type leaves: int | str
    :return: The recovered state (or None), the number of guesses tried, and
        the number of independent guess dimensions after pruning.
    :rtype: SolveResult
    """
    from FRLab.Cryptanalysis.Components.EquationSolving.GuessSolver import (
        SolveResult,
        guess_and_solve,
        keystream_verifier,
    )

    # --- Load equations into GroebnerEqStore (no initial reduction) ---
    if isinstance(equation_store, GroebnerEqStore):
        grob_store = equation_store
    else:
        grob_store = GroebnerEqStore(simplify_mode=simplify_mode)
        for eq in to_anf_list(equation_store):
            grob_store.enqueue_equation(eq)

    n = feedback_fn.size
    unsolved = sorted(grob_store.unknown_vars - set(grob_store.solved_vars.keys()))
    if unsolved:
        log.info("%d variables unsolved", len(unsolved))
    else:
        log.info("All variables already solved -- no splits needed")

    # a branch that determines the system is checked against the keystream
    # before it is trusted; this is the same check guess_and_solve applies
    matches = verify if verify is not None else keystream_verifier(
        feedback_fn, output_fn, keystream, test_length
    )

    if engine not in ("linearized", "groebner"):
        raise ValueError(f'engine must be "linearized" or "groebner", not {engine!r}')
    if leaves != "auto" and (type(leaves) is not int or leaves < 2):
        raise ValueError(f'leaves must be an int of at least 2 or "auto", not {leaves!r}')

    # --- The compiled search, when it takes the system ---
    system = _system(grob_store) if engine == "linearized" else None
    if system is not None:
        log.step("Searching")
        if threads is None:
            threads = Threads.get_num_threads()

        def check(zeros, ones):
            base_solution = np.zeros(n, dtype=np.uint8)
            effect_vectors = []
            for i in range(n):
                if (ones >> i) & 1:
                    base_solution[i] = 1
                elif not (zeros >> i) & 1:
                    effect = np.zeros(n, dtype=np.uint8)
                    effect[i] = 1
                    effect_vectors.append(effect)

            return guess_and_solve(
                feedback_fn, output_fn, base_solution, effect_vectors,
                keystream, test_length=test_length, verify=verify,
            )

        result, nodes, families, complete = _search_first(*system, threads, check)
        log.info("%d nodes searched on %d thread(s), %d solution families checked", nodes, threads, families)
        if result is not None:
            return result
        if complete:
            return SolveResult(None, 0, 0)
        log.info("Too many solution families to check -- continuing with the Groebner loop")

    # --- Split-and-prune loop ---
    log.step("Splitting")
    if threads is None:
        threads = Threads.get_num_threads()

    if leaves == "auto":
        leaves = 2 ** _choose_depth(grob_store)
        log.info("Guessing %d variables deep, in %d branches", leaves.bit_length() - 1, leaves)
    pool = _leaf_pool(min(threads, leaves))

    confirmations = log.progress("Variables confirmed", total=len(unsolved))
    rounds = log.progress("Rounds", level=logging.DEBUG)
    tree = _GuessTree(grob_store, leaves, n, matches, pool)

    # the variables confirmed for the system itself
    known = 0
    found = None

    # `tree.settled` is the loop's termination check: nothing is left to
    # guess once the tree is back to one store with every variable solved
    while found is None and not tree.settled:
        found = tree.round()
        if found is not None:
            break

        while tree.facts:
            tree.facts.pop()
            known += 1
            confirmations.update()

        rounds.update()
        rounds.set_status(f"Branches: {len(tree.live)} -- Refuted: {tree.refuted} -- Confirmed: {known}")

    confirmations.close()
    rounds.close(quiet=True)
    guesses_made = tree.forks
    confirmed = tree.refuted

    if found is not None:
        log.info(
            "A branch matches the keystream -- done (guesses made: %d, branches refuted: %d)",
            guesses_made, confirmed,
        )
        return SolveResult(list(found), 0, 0)

    grob_store = tree.root.store

    # --- Build base solution and effect vectors ---
    base_solution = np.zeros(n, dtype=np.uint8)
    effect_vectors = []

    for i in range(n):
        if i in grob_store.solved_vars:
            base_solution[i] = grob_store.solved_vars[i]
        else:
            effect = np.zeros(n, dtype=np.uint8)
            effect[i] = 1
            effect_vectors.append(effect)

    log.info(
        "Variables solved: %d/%d, free: %d, guesses made: %d (%d branches refuted)",
        n - len(effect_vectors), n, len(effect_vectors), guesses_made, confirmed,
    )

    log.step("Guessing")
    return guess_and_solve(
        feedback_fn, output_fn, base_solution, effect_vectors,
        keystream, test_length=test_length, verify=verify,
    )


class SplitGrobnerSolver:
    """Batch branch-and-prune Groebner solver.

    After initial Groebner reduction, guesses unsolved variables by
    forking the store into two branches (var=0, var=1) and processing
    them in alternating batches. When one branch detects an algebraic
    inconsistency, the variable's value is confirmed and the surviving
    branch is carried forward. With more than two `leaves`, the branches
    guess several variables deep at once; see :func:`solve`.

    :param simplify_mode: Simplification strategy for the underlying
        GroebnerEqStore. Defaults to ``None``.
    :type simplify_mode: str | None
    :param engine: `"groebner"` for the split, `"linearized"` for the compiled
        search that nests its guesses; see :func:`solve`.
    :type engine: str
    :param threads: The threads the solver may use, `FRLab.get_num_threads()`
        when None; with two or more the branches run at once.
    :type threads: int | None
    :param leaves: The number of branches kept at once, at least 2, or
        `"auto"` to choose it by timing refutations; see :func:`solve`.
    :type leaves: int | str
    """

    def __init__(self, *, simplify_mode=None, engine="groebner", threads=None, leaves=2):
        self.simplify_mode = simplify_mode
        self.engine = engine
        self.threads = threads
        self.leaves = leaves

    def solve(
        self, equation_store, feedback_fn, output_fn, keystream, *,
        test_length=1000, verify=None,
    ):
        return solve(
            equation_store, feedback_fn, output_fn, keystream,
            test_length=test_length, verify=verify, simplify_mode=self.simplify_mode,
            engine=self.engine, threads=self.threads, leaves=self.leaves,
        )
