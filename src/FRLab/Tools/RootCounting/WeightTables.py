"""Tables of capped weights: the arrays behind `MonomialProfile` and `RootExpression`.

A term of a monomial profile and a term of a root expression are the same
kind of object: a product of classes <e . w>, one for each of the keys the
term involves, where a key is a block of the register (monomial profiles) or
the degree of a field (root expressions), `e` is the cap of the key (the
block's size, the field's degree) and `w` is the weight, from 1 to `e`. A
profile or an expression is a set of such terms, and its arithmetic is
Propositions 2 to 5 of `docs/theory/linear-complexity/Monomial Profile
Theory.md` and of `root-expressions-and-lc-estimation/The Five
Root-Expression Propositions.md`:

* a product of two terms adds the weights key by key, up to the cap;
* a sum is a union, in which a term is redundant when another term over the
  same keys has every weight at least as large.

Here a set of terms is one two-dimensional `int64` array, a *table*, with one
column per key, in increasing order of the keys.

* A monomial profile's table has the blocks in row 0, their sizes in row 1,
  and one row per term below: the term's weight on each block, `ABSENT`
  where the term does not involve it.
* A root expression's table has the field degrees in row 0 and one row per
  term below. Its last columns are not keys: they hold each term's set of
  Jordan lengths (`docs/theory/linear-complexity/Root Multiplicities and
  Jordan Decomposition.md`) as bits, 64 to a column, bit `m` set when the term
  records length `m`, and `LENGTHS` in row 0. The cap of a field is its
  degree, so there is no row of caps.

The keys a term involves are its *support*. Two terms are compared only when
their supports are equal, and then weight by weight. Every table these
functions return is in one form:

* a profile's terms are pairwise incomparable; in an expression, for each
  Jordan length, the terms recording it are pairwise incomparable, and no
  term records no length;
* the rows are in a fixed order (`_order`);
* every key is used by some term, and an expression has as few columns of
  lengths as hold its largest length, at least one.

So two tables hold the same terms exactly when the arrays are equal.

One array, not one per part, because a table crosses from Python into a
kernel and back on every `+` and `*` of the classes, and for the small
tables of most registers that crossing is most of the cost: about 0.3 µs for
two arrays in and one out, against 1.4 µs for six in and three out.

The functions are numba kernels that release the GIL. They are what the
classes call from Python and what a user's `numba.njit` function runs when it
adds or multiplies profiles and expressions (`NumbaProfiles.py`).
"""
import numpy as np
from numba import njit

from FRLab.Tools.RootCounting.JordanPartition import update

# The weight of a key a term does not involve. A weight of 0 is different: the
# term involves the key and allows none of its elements.
ABSENT = -1

# Row 0 of a column of Jordan lengths in an expression's table. Field degrees
# are at least 1, so it is told from a key.
LENGTHS = -1


@njit(inline="always")
def _join_keys(a, a_width, b, b_width, keys, a_at, b_at):
    """Merge the keys of two tables into `keys`; return how many there are.

    `a_at[c]` and `b_at[c]` become the column in the union of column `c` of
    each table.
    """
    i = 0
    j = 0
    k = 0

    # a merge of two sorted rows; a key in both takes one column
    while i < a_width or j < b_width:
        if j == b_width or (i < a_width and a[0, i] < b[0, j]):
            keys[k] = a[0, i]
            a_at[i] = k
            i += 1
        elif i == a_width or b[0, j] < a[0, i]:
            keys[k] = b[0, j]
            b_at[j] = k
            j += 1
        else:
            keys[k] = a[0, i]
            a_at[i] = k
            b_at[j] = k
            i += 1
            j += 1
        k += 1

    return k


@njit(inline="always")
def _order(weights, i, j):
    """-1, 0 or 1 as row `i` comes before, with or after row `j` in the order of a table.

    Rows are ordered by support first, so that the rows of one support are
    adjacent, and within a support by weight from the largest down, the first
    column deciding first. A row that another row of its support dominates
    therefore comes after it.
    """
    width = weights.shape[1]

    # support first:
    for c in range(width):
        here = weights[i, c] >= 0
        there = weights[j, c] >= 0
        if here != there:
            return -1 if here else 1

    # then weight, from the largest down:
    for c in range(width):
        x = weights[i, c]
        y = weights[j, c]
        if x != y:
            return -1 if x > y else 1

    return 0


@njit(cache=True, nogil=True)
def sorted_order(weights, count):
    """The first `count` rows of an array of weights in the order of a table, as indices.

    :param weights: The weights, one row per term.
    :type weights: numpy.ndarray
    :param count: How many rows to order.
    :type count: int
    :return: The indices of the rows, in order; equal rows keep their order.
        Up to 16 rows are sorted by insertion, more by a merge sort.
    :rtype: numpy.ndarray
    """
    order = np.arange(count)

    # few rows: insertion sort
    if count <= 16:
        for at in range(1, count):
            row = order[at]
            slot = at
            while slot > 0 and _order(weights, row, order[slot - 1]) < 0:
                order[slot] = order[slot - 1]
                slot -= 1
            order[slot] = row
        return order

    # more: a bottom-up merge sort, runs of 1, 2, 4, ... merged into the spare array
    spare = np.empty(count, np.int64)
    run = 1
    while run < count:
        for low in range(0, count, 2 * run):
            middle = min(low + run, count)
            high = min(low + 2 * run, count)
            i = low
            j = middle
            k = low

            while i < middle and j < high:
                if _order(weights, order[j], order[i]) < 0:
                    spare[k] = order[j]
                    j += 1
                else:
                    spare[k] = order[i]
                    i += 1
                k += 1

            # what is left of either run
            while i < middle:
                spare[k] = order[i]
                i += 1
                k += 1
            while j < high:
                spare[k] = order[j]
                j += 1
                k += 1

        order, spare = spare, order
        run *= 2

    return order


@njit(inline="always")
def _same_support(weights, i, j):
    for c in range(weights.shape[1]):
        if (weights[i, c] >= 0) != (weights[j, c] >= 0):
            return False
    return True


@njit(cache=True, nogil=True)
def maximal_rows(weights):
    """The maximal terms among rows of weights: the rows no other row of the same support dominates.

    Row `a` is dominated by row `b` when they have the same support and every
    weight of `a` is at most that of `b`; the terms of `a` are then among
    those of `b` (Proposition 5: the intersection of two products over the
    same keys takes the smaller weight on each). Equal rows are kept once.

    In the order of `sorted_order` a row's dominators come before it and in
    its own run of equal supports, so each row is compared only with the rows
    already kept from its run.

    :param weights: The weights, one row per term.
    :type weights: numpy.ndarray
    :return: The indices of the maximal rows, in the order of a table.
    :rtype: numpy.ndarray
    """
    n, width = weights.shape
    order = sorted_order(weights, n)
    kept = 0
    first = 0

    for at in range(n):
        row = order[at]
        # a new run of equal supports starts at the next kept row
        if at == 0 or not _same_support(weights, row, order[at - 1]):
            first = kept

        # the rows kept so far are order[:kept], and kept <= at,
        # so the list is filled in place
        dominated = False
        for other in range(first, kept):
            below = True
            top = order[other]
            for c in range(width):
                if weights[row, c] > weights[top, c]:
                    below = False
                    break
            if below:
                dominated = True
                break

        if not dominated:
            order[kept] = row
            kept += 1

    return order[:kept]


# ── monomial profiles ────────────────────────────────────────────────────────

@njit(inline="always")
def _profile_table(keys, width, a, a_at, b, b_at, weights, rows):
    """The profile's table: the keys, the caps both tables give them, and the chosen rows of weights."""
    out = np.empty((2 + rows.shape[0], width), np.int64)
    for c in range(width):
        out[0, c] = keys[c]
        out[1, c] = -1

    # the caps: those of a, then those of b, which must agree where both have one
    for c in range(a_at.shape[0]):
        out[1, a_at[c]] = a[1, c]
    for c in range(b_at.shape[0]):
        at = b_at[c]
        if out[1, at] >= 0 and out[1, at] != b[1, c]:
            raise ValueError("the two profiles give one block two different sizes")
        out[1, at] = b[1, c]

    for i in range(rows.shape[0]):
        for c in range(width):
            out[2 + i, c] = weights[rows[i], c]

    return out


@njit(cache=True, nogil=True)
def profile_of(table):
    """A profile's table from terms in any order, comparable or not.

    :param table: The blocks, their sizes and one row per term; every block
        must be used by a term.
    :type table: numpy.ndarray
    :return: The table of the profile with those terms.
    :rtype: numpy.ndarray
    """
    weights = table[2:]
    rows = maximal_rows(weights)

    out = np.empty((2 + rows.shape[0], table.shape[1]), np.int64)
    for c in range(table.shape[1]):
        out[0, c] = table[0, c]
        out[1, c] = table[1, c]
        for i in range(rows.shape[0]):
            out[2 + i, c] = weights[rows[i], c]
    return out


@njit(cache=True, nogil=True)
def profile_add(a, b):
    """The sum of two monomial profiles: the maximal terms of their union.

    :param a: One profile's table.
    :type a: numpy.ndarray
    :param b: The other's.
    :type b: numpy.ndarray
    :return: The table of the sum.
    :rtype: numpy.ndarray
    :raises ValueError: If a block has two different sizes.
    """
    na = a.shape[0] - 2
    nb = b.shape[0] - 2
    keys = np.empty(a.shape[1] + b.shape[1], np.int64)
    a_at = np.empty(a.shape[1], np.int64)
    b_at = np.empty(b.shape[1], np.int64)
    width = _join_keys(a, a.shape[1], b, b.shape[1], keys, a_at, b_at)

    # the terms of both, over the union of the blocks
    both = np.full((na + nb, width), ABSENT, np.int64)
    for i in range(na):
        for c in range(a_at.shape[0]):
            both[i, a_at[c]] = a[2 + i, c]
    for j in range(nb):
        for c in range(b_at.shape[0]):
            both[na + j, b_at[c]] = b[2 + j, c]

    return _profile_table(keys, width, a, a_at, b, b_at, both, maximal_rows(both))


@njit(cache=True, nogil=True)
def profile_multiply(a, b):
    """The product of two monomial profiles: the maximal products of a term of each.

    A product of two terms adds their weights block by block and stops at the
    block's size (Proposition 2); a block only one term involves keeps that
    term's weight.

    :param a: One profile's table.
    :type a: numpy.ndarray
    :param b: The other's.
    :type b: numpy.ndarray
    :return: The table of the product.
    :rtype: numpy.ndarray
    :raises ValueError: If a block has two different sizes.
    """
    na = a.shape[0] - 2
    nb = b.shape[0] - 2
    if na * nb == 0:
        # no term, so no block: the zero profile
        return np.empty((2, 0), np.int64)

    keys = np.empty(a.shape[1] + b.shape[1], np.int64)
    a_at = np.empty(a.shape[1], np.int64)
    b_at = np.empty(b.shape[1], np.int64)
    width = _join_keys(a, a.shape[1], b, b.shape[1], keys, a_at, b_at)

    # the caps of the union, before any weight is capped by them
    header = _profile_table(keys, width, a, a_at, b, b_at, a, np.empty(0, np.int64))

    products = np.empty((na * nb, width), np.int64)
    for i in range(na):
        for j in range(nb):
            row = i * nb + j
            for c in range(width):
                products[row, c] = ABSENT
            for c in range(a_at.shape[0]):
                products[row, a_at[c]] = a[2 + i, c]

            # add b's weights, up to the block's size
            for c in range(b_at.shape[0]):
                y = b[2 + j, c]
                if y >= 0:
                    at = b_at[c]
                    x = products[row, at]
                    if x >= 0:
                        y += x
                    products[row, at] = min(y, header[1, at])

    rows = maximal_rows(products)
    out = np.empty((2 + rows.shape[0], width), np.int64)
    for c in range(width):
        out[0, c] = header[0, c]
        out[1, c] = header[1, c]
        for i in range(rows.shape[0]):
            out[2 + i, c] = products[rows[i], c]
    return out


# ── root expressions: weights with Jordan lengths ────────────────────────────

@njit(inline="always")
def fields_of(table):
    """How many of an expression's columns are field degrees; the rest hold Jordan lengths."""
    width = table.shape[1]
    while width > 0 and table[0, width - 1] == LENGTHS:
        width -= 1
    return width


@njit(inline="always")
def _relation(weights, row, term):
    """How row `row` stands to a term: 0 unrelated, 1 equal, 2 above it, 3 below it.

    Unrelated covers a different support and incomparable weights.
    """
    below = True
    above = True
    for c in range(weights.shape[1]):
        x = weights[row, c]
        y = term[c]
        if (x < 0) != (y < 0):
            return 0
        if x < y:
            above = False
        elif x > y:
            below = False

    if below and above:
        return 1
    if above:
        return 2
    if below:
        return 3
    return 0


@njit(cache=True, nogil=True)
def _file(weights, lengths, count, term, term_lengths, relations):
    """File one term into the first `count` rows of an expression; return the new number of rows.

    The expression keeps, for each Jordan length, the terms that record it
    pairwise incomparable. So the new term gives up every length that a term
    above it records, and the terms below it give up every length it still
    records; what is left of it joins the row with its weights, or becomes a
    new row. A row left with no length stays in place, empty, until
    `_finished` drops it.

    :param term_lengths: The term's lengths; overwritten.
    :param relations: Scratch, one entry per row.
    """
    words = lengths.shape[1]
    equal = -1

    # the term gives up every length a row above it records
    for row in range(count):
        relation = _relation(weights, row, term)
        relations[row] = relation
        if relation == 2:
            for w in range(words):
                term_lengths[w] &= ~lengths[row, w]
        elif relation == 1:
            equal = row

    left = False
    for w in range(words):
        if term_lengths[w] != 0:
            left = True
    if not left:
        return count

    # the rows below it give up every length it still records
    for row in range(count):
        if relations[row] == 3:
            for w in range(words):
                lengths[row, w] &= ~term_lengths[w]

    # what is left joins the row with its weights, or becomes a new row
    if equal >= 0:
        for w in range(words):
            lengths[equal, w] |= term_lengths[w]
        return count

    for c in range(weights.shape[1]):
        weights[count, c] = term[c]
    for w in range(words):
        lengths[count, w] = term_lengths[w]
    return count + 1


@njit(cache=True, nogil=True)
def _finished(keys, weights, lengths, count):
    """The expression's table: empty rows dropped, rows in order, lengths in as few columns as hold them."""
    width = weights.shape[1]
    words = lengths.shape[1]
    n = 0
    top = 1

    for row in range(count):
        # the columns of lengths the row uses
        used = 0
        for w in range(words):
            if lengths[row, w] != 0:
                used = w + 1

        if used:
            # move the row up over the empty ones before it
            if n != row:
                for c in range(width):
                    weights[n, c] = weights[row, c]
                for w in range(words):
                    lengths[n, w] = lengths[row, w]
            n += 1
            top = max(top, used)

    if n == 0:
        # no term, so no field
        out = np.empty((1, 1), np.int64)
        out[0, 0] = LENGTHS
        return out

    order = sorted_order(weights, n)
    out = np.empty((1 + n, width + top), np.int64)
    for c in range(width):
        out[0, c] = keys[c]
    for w in range(top):
        out[0, width + w] = LENGTHS

    for i in range(n):
        row = order[i]
        for c in range(width):
            out[1 + i, c] = weights[row, c]
        for w in range(top):
            out[1 + i, width + w] = np.int64(lengths[row, w])
    return out


@njit(cache=True, nogil=True)
def expression_of(table):
    """A root expression's table from terms in any order, comparable or not.

    :param table: The field degrees and one row per term, in the layout of an
        expression's table; every field must be used by a term that records a length.
    :type table: numpy.ndarray
    :return: The table of the expression with those terms.
    :rtype: numpy.ndarray
    """
    n = table.shape[0] - 1
    width = fields_of(table)
    words = table.shape[1] - width

    weights = np.empty((n, width), np.int64)
    lengths = np.empty((n, words), np.uint64)
    relations = np.empty(n, np.uint8)
    term = np.empty(width, np.int64)
    term_lengths = np.empty(words, np.uint64)

    count = 0
    for row in range(n):
        for c in range(width):
            term[c] = table[1 + row, c]
        for w in range(words):
            term_lengths[w] = np.uint64(table[1 + row, width + w])
        count = _file(weights, lengths, count, term, term_lengths, relations)

    return _finished(table[0], weights, lengths, count)


@njit(cache=True, nogil=True)
def expression_add(a, b):
    """The sum of two root expressions: every term of both, filed length by length.

    :param a: One expression's table.
    :type a: numpy.ndarray
    :param b: The other's.
    :type b: numpy.ndarray
    :return: The table of the sum.
    :rtype: numpy.ndarray
    """
    na = a.shape[0] - 1
    nb = b.shape[0] - 1
    a_width = fields_of(a)
    b_width = fields_of(b)
    a_words = a.shape[1] - a_width
    b_words = b.shape[1] - b_width
    keys = np.empty(a_width + b_width, np.int64)
    a_at = np.empty(a_width, np.int64)
    b_at = np.empty(b_width, np.int64)
    width = _join_keys(a, a_width, b, b_width, keys, a_at, b_at)

    words = max(a_words, b_words)
    weights = np.full((na + nb, width), ABSENT, np.int64)
    lengths = np.zeros((na + nb, words), np.uint64)

    # the first expression is already a table, so its rows go in as they are
    for i in range(na):
        for c in range(a_width):
            weights[i, a_at[c]] = a[1 + i, c]
        for w in range(a_words):
            lengths[i, w] = np.uint64(a[1 + i, a_width + w])

    relations = np.empty(na + nb, np.uint8)
    term = np.empty(width, np.int64)
    term_lengths = np.empty(words, np.uint64)

    # the second's are filed one at a time
    count = na
    for j in range(nb):
        for c in range(width):
            term[c] = ABSENT
        for c in range(b_width):
            term[b_at[c]] = b[1 + j, c]
        for w in range(words):
            if w < b_words:
                term_lengths[w] = np.uint64(b[1 + j, b_width + w])
            else:
                term_lengths[w] = 0
        count = _file(weights, lengths, count, term, term_lengths, relations)

    return _finished(keys, weights, lengths, count)


@njit(inline="always")
def _top_bit(word):
    """The position of the highest set bit of a nonzero word."""
    bit = 63
    while (word >> np.uint64(bit)) & np.uint64(1) == 0:
        bit -= 1
    return bit


@njit(inline="always")
def _top_length(table, width):
    """The largest Jordan length any term of an expression records, 0 if it has no term."""
    top = 0
    for row in range(1, table.shape[0]):
        for w in range(table.shape[1] - width - 1, -1, -1):
            word = np.uint64(table[row, width + w])
            if word != 0:
                top = max(top, 64 * w + _top_bit(word))
                break

    return top


@njit(cache=True, nogil=True)
def jordan_lengths(s, t, out):
    """Set in `out` the bit of every Jordan length of the tensor product of blocks of sizes `s` and `t`.

    The lengths are those of `JP_solve(s, t, 2)`: the sizes of the Jordan
    blocks of J_s tensor J_t over a field of characteristic 2, which a product
    of two sequences with Jordan lengths `s` and `t` can have (Root
    Multiplicities and Jordan Decomposition, "Jordan Decomposition and
    Products").

    :param s: One Jordan length.
    :type s: int
    :param t: The other.
    :type t: int
    :param out: The bits to set; it must hold bit `s + t - 1`.
    :type out: numpy.ndarray
    """
    if s > t:
        s, t = t, s
    at = 0
    while at < s:
        length, _, at = update(at, s, t, 2)
        out[length >> 6] |= np.uint64(1) << np.uint64(length & 63)


@njit(cache=True, nogil=True)
def expression_multiply(a, b):
    """The product of two root expressions: every product of a term of each, filed length by length.

    A product of two terms adds their weights field by field, up to the
    field's degree (Proposition 2), and records every Jordan length that the
    tensor product of a length of one and a length of the other has.

    :param a: One expression's table.
    :type a: numpy.ndarray
    :param b: The other's.
    :type b: numpy.ndarray
    :return: The table of the product.
    :rtype: numpy.ndarray
    """
    na = a.shape[0] - 1
    nb = b.shape[0] - 1
    a_width = fields_of(a)
    b_width = fields_of(b)
    a_words = a.shape[1] - a_width
    b_words = b.shape[1] - b_width
    keys = np.empty(a_width + b_width, np.int64)
    a_at = np.empty(a_width, np.int64)
    b_at = np.empty(b_width, np.int64)
    width = _join_keys(a, a_width, b, b_width, keys, a_at, b_at)

    # a product of lengths s and t has lengths up to s + t - 1
    words = (_top_length(a, a_width) + _top_length(b, b_width)) // 64 + 1
    weights = np.empty((na * nb, width), np.int64)
    lengths = np.empty((na * nb, words), np.uint64)
    relations = np.empty(na * nb, np.uint8)
    term = np.empty(width, np.int64)
    term_lengths = np.empty(words, np.uint64)
    one = np.uint64(1)

    count = 0
    for i in range(na):
        for j in range(nb):
            # the weights of the product term:
            for c in range(width):
                term[c] = ABSENT
            for c in range(a_width):
                term[a_at[c]] = a[1 + i, c]
            for c in range(b_width):
                y = b[1 + j, c]
                if y >= 0:
                    at = b_at[c]
                    x = term[at]
                    if x >= 0:
                        y += x
                    # the cap of a field is its degree
                    term[at] = min(y, keys[at])

            # its lengths: those of every pair of a length of each term
            for w in range(words):
                term_lengths[w] = 0
            for u in range(a_words):
                word = np.uint64(a[1 + i, a_width + u])
                for x in range(64):
                    if (word >> np.uint64(x)) & one:
                        for v in range(b_words):
                            other = np.uint64(b[1 + j, b_width + v])
                            for y in range(64):
                                if (other >> np.uint64(y)) & one:
                                    jordan_lengths(64 * u + x, 64 * v + y, term_lengths)

            count = _file(weights, lengths, count, term, term_lengths, relations)

    return _finished(keys, weights, lengths, count)


@njit(cache=True, nogil=True)
def covering_length(table, term):
    """The largest Jordan length of a term of an expression that contains every root of a given term, 0 if none does.

    A term of the expression contains the given term's roots when it involves
    every field of the given term with at least its weight, and its class is
    full, weight equal to degree, on every other field it involves: a full
    class holds the root 1, so the roots with 1 in those fields are a product
    over the given term's fields alone (Proposition 5).

    :param table: The expression's table.
    :type table: numpy.ndarray
    :param term: The given term's weights on the expression's fields, `ABSENT` elsewhere.
    :type term: numpy.ndarray
    :return: The largest length recorded by such a term.
    :rtype: int
    """
    width = fields_of(table)
    best = 0

    for row in range(1, table.shape[0]):
        # at least the term's weight on its fields, full on every other
        covers = True
        for c in range(width):
            x = table[row, c]
            y = term[c]
            if y >= 0:
                if x < y:
                    covers = False
                    break
            elif x >= 0 and x != table[0, c]:
                covers = False
                break

        # the row's largest length
        if covers:
            for w in range(table.shape[1] - width - 1, -1, -1):
                word = np.uint64(table[row, width + w])
                if word != 0:
                    best = max(best, 64 * w + _top_bit(word))
                    break

    return best


@njit(cache=True, nogil=True)
def expression_extend(a, own):
    """An expression with one more term, recorded one Jordan length above any term that contains its roots.

    This is `RootExpression.extend`: a block's own class joins the expression
    of its chaining input with length one more than `covering_length` finds
    for it.

    :param a: The expression's table.
    :type a: numpy.ndarray
    :param own: The table of the one term to add; its Jordan lengths are not read.
    :type own: numpy.ndarray
    :return: The table of the extended expression.
    :rtype: numpy.ndarray
    """
    a_width = fields_of(a)
    own_width = fields_of(own)
    term = np.full(a_width, ABSENT, np.int64)

    # a term can contain the roots only if it involves every one of their fields
    inside = True
    i = 0
    for c in range(own_width):
        while i < a_width and a[0, i] < own[0, c]:
            i += 1
        if i < a_width and a[0, i] == own[0, c]:
            term[i] = own[1, c]
        else:
            inside = False

    length = 1
    if inside:
        length += covering_length(a, term)

    # the one-term expression to add, recording that length
    words = length // 64 + 1
    b = np.zeros((2, own_width + words), np.int64)
    for c in range(own_width):
        b[0, c] = own[0, c]
        b[1, c] = own[1, c]
    for w in range(words):
        b[0, own_width + w] = LENGTHS
    b[1, own_width + (length >> 6)] = np.int64(np.uint64(1) << np.uint64(length & 63))

    return expression_add(a, b)
