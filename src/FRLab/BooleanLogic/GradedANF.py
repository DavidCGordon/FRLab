"""Polynomials over GF(2) in algebraic normal form, held as graded arrays of bitsets.

This is the representation behind `BooleanANF` once a polynomial has more
than a few dozen monomials (`BooleanLogic/BooleanANF.py`), and the one the
Gröbner store works in. It is built for the operations of Gröbner bases and
linearization:

- **Variables are contiguous indices.** A `Variables` map gives the variables
  of a system the indices 0, 1, 2, ..., whatever they are (ints that are not
  contiguous, strings, tuples), so a monomial is a **bitset** of `words` 64-bit
  words, variable `i` at bit `i mod 64` of word `i // 64`. In the Boolean ring
  $`x^2 = x`$, so a monomial is exactly its set of variables, the product of two
  monomials is the OR of their bitsets, and $`m`$ divides $`n`$ exactly when
  $`m \\wedge \\lnot n = 0`$.
- **Monomials are sorted, by degree and then by value.** The monomials sit in
  one array, `terms`, of shape `(count, words)`, ascending in the order
  $`m < n`$ when $`\\deg m < \\deg n`$, or the degrees are equal and $`m`$'s
  bitset is the smaller integer (word `words - 1` most significant). The
  monomials of degree $`d`$ are the rows `starts[d]` to `starts[d + 1] - 1`:
  the graded arrays, laid out one after another as one allocation. For sets of
  one size, comparing bitsets as integers is comparing the variables sorted in
  decreasing order lexicographically (the first variable where they differ is
  the highest in their symmetric difference), which is the order the Gröbner
  stores use (`GrobnerEqStore.monomial_compare`); so the leading monomial is
  the last row, found in no time.
- **No hashing.** A sum is a merge of two sorted arrays in which equal
  monomials cancel; a product forms the pairwise ORs and cancels repeats in
  pairs, by sorting them or, when the operands use few variables, in a vector
  of one bit per monomial over those variables; a membership test is a
  binary search inside one degree.

The arithmetic runs in compiled numba functions on the two arrays, and those
functions are also callable from a user's own `numba.njit` code.
"""
import platform
from collections.abc import Hashable, Iterable, Iterator
from importlib import import_module
from typing import TYPE_CHECKING, Self

import numpy as np
from llvmlite import binding, ir
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic

if TYPE_CHECKING:
    from concurrent.futures import Executor

    from FRLab.BooleanLogic.BooleanANF import BooleanANF

u64 = types.uint64


@intrinsic
def popcount(typingctx, word):
    """The number of 1 bits of a 64-bit word: one `POPCNT` instruction."""
    signature = u64(u64)

    def codegen(context, builder, sig, args):
        return builder.ctpop(args[0])

    return signature, codegen


@intrinsic
def trailing_zeros(typingctx, word):
    """The index of the lowest 1 bit of a 64-bit word, 64 for the word 0: one `TZCNT` instruction."""
    signature = u64(u64)

    def codegen(context, builder, sig, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return signature, codegen


def _bmi2_instruction(name):
    """A numba intrinsic for the BMI2 instruction `name`, of two 64-bit words."""

    @intrinsic
    def instruction(typingctx, word, mask):
        signature = u64(u64, u64)

        def codegen(context, builder, sig, args):
            i64 = ir.IntType(64)
            function = builder.module.declare_intrinsic(name, fnty=ir.FunctionType(i64, [i64, i64]))
            return builder.call(function, args)

        return signature, codegen

    return instruction


@njit(cache=True, nogil=True)
def pext_portable(word, mask):
    """The bits of `word` where `mask` has a 1, packed into the low bits in order: `pext`, one bit at a time."""
    out = np.uint64(0)
    bit = np.uint64(1)

    while mask:
        # the lowest 1 bit left in the mask
        low = mask & (~mask + np.uint64(1))
        if word & low:
            out |= bit
        bit <<= np.uint64(1)
        mask ^= low

    return out


@njit(cache=True, nogil=True)
def pdep_portable(word, mask):
    """The low bits of `word`, in order, placed where `mask` has a 1: `pdep`, one bit at a time."""
    out = np.uint64(0)
    bit = np.uint64(1)

    while mask:
        # the lowest 1 bit left in the mask
        low = mask & (~mask + np.uint64(1))
        if word & bit:
            out |= low
        bit <<= np.uint64(1)
        mask ^= low

    return out


def _has_bmi2() -> bool:
    """Whether this machine runs the BMI2 instructions `pext` and `pdep`."""
    if platform.machine().lower() not in ("amd64", "x86_64"):
        return False
    try:
        return bool(binding.get_host_cpu_features().get("bmi2", False))
    except RuntimeError:
        return False


# `pext(m, mask)` packs the bits of m that lie in mask into the low bits, and
# `pdep` puts them back: one instruction each where BMI2 runs, a loop over the
# mask's bits elsewhere. The dense products call them once per monomial in and
# out, never per pair.
if _has_bmi2():
    pext = _bmi2_instruction("llvm.x86.bmi.pext.64")
    pdep = _bmi2_instruction("llvm.x86.bmi.pdep.64")
else:
    pext = pext_portable
    pdep = pdep_portable


def _byte_pointer(builder, data, index, size):
    """The address of item `index` of `size` bytes from `data`, as an i8*."""
    base = builder.ptrtoint(data, ir.IntType(64))
    return builder.inttoptr(builder.add(base, builder.mul(index, size)), ir.IntType(8).as_pointer())


def _memmove(builder, to, frm, nbytes):
    i8p = ir.IntType(8).as_pointer()
    move = builder.module.declare_intrinsic("llvm.memmove", [i8p, i8p, ir.IntType(64)])
    builder.call(move, [to, frm, nbytes, ir.Constant(ir.IntType(1), 0)])


@intrinsic
def move_rows(typingctx, array, to, frm, count):
    """Move rows `frm` to `frm + count - 1` of a C-contiguous 2-D array to start at row `to`: one `llvm.memmove`."""
    signature = types.void(array, types.int64, types.int64, types.int64)

    def codegen(context, builder, sig, args):
        ary = context.make_array(sig.args[0])(context, builder, args[0])
        row = cgutils.unpack_tuple(builder, ary.strides, 2)[0]
        _memmove(
            builder,
            _byte_pointer(builder, ary.data, args[1], row),
            _byte_pointer(builder, ary.data, args[2], row),
            builder.mul(args[3], row)
        )
        return context.get_dummy_value()

    return signature, codegen


@intrinsic
def move_items(typingctx, array, to, frm, count):
    """Move items `frm` to `frm + count - 1` of a contiguous 1-D array to start at `to`: one `llvm.memmove`."""
    signature = types.void(array, types.int64, types.int64, types.int64)

    def codegen(context, builder, sig, args):
        ary = context.make_array(sig.args[0])(context, builder, args[0])
        item = cgutils.unpack_tuple(builder, ary.strides, 1)[0]
        _memmove(
            builder,
            _byte_pointer(builder, ary.data, args[1], item),
            _byte_pointer(builder, ary.data, args[2], item),
            builder.mul(args[3], item)
        )
        return context.get_dummy_value()

    return signature, codegen


# ── Kernels on the arrays ────────────────────────────────────────────────────
#
# Each takes and returns `terms` and `starts` as described in the module
# docstring; `starts` has one entry per degree up to the highest plus one, so
# the zero polynomial is `starts == [0]` and the degree of any other is
# `len(starts) - 2`.


@njit(inline="always")
def row_degree(terms, i):
    """The degree of monomial `i`: the number of variables in it."""
    total = 0
    for w in range(terms.shape[1]):
        total += popcount(terms[i, w])
    return total


@njit(inline="always")
def copy_row(dst, k, src, i):
    """Row `i` of `src` into row `k` of `dst`, word by word.

    A loop over the words compiles to plain loads and stores; assigning the
    row as a slice (`dst[k] = src[i]`) builds array views, and measured 1.5 to
    2.7 times slower in `add`.
    """
    for w in range(src.shape[1]):
        dst[k, w] = src[i, w]


@njit(inline="always")
def compare_rows(a, i, b, j):
    """-1, 0 or 1 as row `i` of `a` is below, equal to or above row `j` of `b`, as integers."""
    for w in range(a.shape[1] - 1, -1, -1):
        x = a[i, w]
        y = b[j, w]
        if x != y:
            return -1 if x < y else 1
    return 0


@njit(cache=True, nogil=True)
def _starts_of(degrees, count):
    """The `starts` of `count` rows sorted by degree, whose degrees are `degrees`."""
    highest = -1
    for i in range(count):
        highest = max(highest, degrees[i])

    # count the rows of each degree, then sum the counts into the starts
    starts = np.zeros(highest + 2, np.int64)
    for i in range(count):
        starts[degrees[i] + 1] += 1
    for d in range(highest + 1):
        starts[d + 1] += starts[d]
    return starts


# From this many one-word rows, `normalize` moves the rows into their degrees
# and sorts each degree's words with `np.sort`; below it, it merge-sorts an
# index of the rows (docs/architecture/boolean-logic/Graded ANF.md §2).
SORT_WORDS_FROM = 512

# From this many wider rows of one degree, `normalize` sorts them as one word
# each, the positions of the row's variables packed side by side, when those
# fit in 64 bits; fewer rows, or rows of too high a degree, are merge-sorted.
PACK_ROWS_FROM = 128


@njit(inline="always")
def _packed(rows, i, bits):
    """The positions of row `i`'s variables, `bits` bits each, the highest the most significant.

    Two rows of one degree compare as these words do: the words first differ,
    from the top, at the highest variable that only one of the rows has, and
    the row that has it is the larger there and in the graded order.
    """
    key = np.uint64(0)
    shift = np.uint64(0)
    one = np.uint64(1)

    for w in range(rows.shape[1]):
        word = rows[i, w]
        while word:
            low = word & (~word + one)
            key |= np.uint64(64 * w + popcount(low - one)) << shift
            shift += np.uint64(bits)
            word ^= low
    return key


@njit(cache=True, nogil=True)
def _cancel_pairs(rows):
    """Rows sorted into the graded order, with each run of equal rows kept once if its length is odd."""
    count = rows.shape[0]
    terms = np.empty_like(rows)
    degrees = np.empty(count, np.int64)
    k = 0
    i = 0
    while i < count:
        # the run of rows equal to row i
        j = i + 1
        while j < count and compare_rows(rows, i, rows, j) == 0:
            j += 1

        if (j - i) % 2 == 1:
            copy_row(terms, k, rows, i)
            degrees[k] = row_degree(rows, i)
            k += 1
        i = j

    return terms[:k].copy(), _starts_of(degrees, k)


@njit(cache=True, nogil=True)
def normalize(rows):
    """Sort monomials into the graded order, cancelling repeats in pairs.

    Every way sorts by degree first, with a counting sort. Within a degree,
    one-word rows, once there are `SORT_WORDS_FROM` of them, are moved into
    place and their words sorted directly. Wider rows of a degree, once there
    are `PACK_ROWS_FROM` of them, are sorted as one word each (`_packed`) when
    the positions of that many variables fit in a word. Otherwise an index of
    the rows is merge-sorted, which moves no row until the end.

    :param rows: Monomials in any order, each possibly repeated.
    :return: `(terms, starts)`: the polynomial they sum to.
    """
    count, width = rows.shape
    if count == 1:
        # one monomial is its own polynomial
        starts = np.zeros(row_degree(rows, 0) + 2, np.int64)
        starts[-1] = 1
        return rows.copy(), starts

    degrees = np.empty(count, np.int64)
    for i in range(count):
        degrees[i] = row_degree(rows, i)
    starts = _starts_of(degrees, count)

    # one-word rows: move them into their degrees and sort each degree's words
    if width == 1 and count >= SORT_WORDS_FROM:
        words = np.empty(count, np.uint64)
        fill = starts[:-1].copy()
        for i in range(count):
            words[fill[degrees[i]]] = rows[i, 0]
            fill[degrees[i]] += 1

        for d in range(starts.shape[0] - 1):
            words[starts[d]:starts[d + 1]] = np.sort(words[starts[d]:starts[d + 1]])
        return _cancel_pairs(words.reshape(count, 1))

    # counting sort by degree, then a sort of each degree's rows by value
    order = np.empty(count, np.int64)
    fill = starts[:-1].copy()
    for i in range(count):
        order[fill[degrees[i]]] = i
        fill[degrees[i]] += 1

    # the bits that hold the position of a variable, for `_packed`
    bits = 1
    while (64 * width - 1) >> bits:
        bits += 1

    one = np.uint64(1)
    scratch = np.empty(count, np.int64)
    terms = np.empty((count, width), np.uint64)
    kept_degrees = np.empty(count, np.int64)
    kept = 0
    for d in range(starts.shape[0] - 1):
        low, high = starts[d], starts[d + 1]

        # each row as one word, sorted; a word kept once if it occurs an
        # odd number of times, and unpacked into the row it stands for
        if width > 1 and high - low >= PACK_ROWS_FROM and d * bits <= 64:
            keys = np.empty(high - low, np.uint64)
            for i in range(low, high):
                keys[i - low] = _packed(rows, order[i], bits)
            keys = np.sort(keys)

            i = 0
            while i < keys.shape[0]:
                j = i + 1
                while j < keys.shape[0] and keys[j] == keys[i]:
                    j += 1

                if (j - i) % 2 == 1:
                    for w in range(width):
                        terms[kept, w] = 0
                    for v in range(d):
                        p = (keys[i] >> np.uint64(bits * v)) & ((one << np.uint64(bits)) - one)
                        terms[kept, p >> np.uint64(6)] |= one << (p & np.uint64(63))
                    kept_degrees[kept] = d
                    kept += 1
                i = j
            continue

        # a merge sort of an index of the rows, which moves no row
        size = 1
        while size < high - low:
            for left in range(low, high, 2 * size):
                middle = min(left + size, high)
                right = min(left + 2 * size, high)
                a, b, k = left, middle, left

                while a < middle and b < right:
                    if compare_rows(rows, order[b], rows, order[a]) < 0:
                        scratch[k] = order[b]
                        b += 1
                    else:
                        scratch[k] = order[a]
                        a += 1
                    k += 1

                # what is left of either half
                while a < middle:
                    scratch[k] = order[a]
                    a += 1
                    k += 1
                while b < right:
                    scratch[k] = order[b]
                    b += 1
                    k += 1

            order[low:high] = scratch[low:high]
            size *= 2

        # keep each monomial that occurs an odd number of times
        i = low
        while i < high:
            j = i + 1
            while j < high and compare_rows(rows, order[i], rows, order[j]) == 0:
                j += 1

            if (j - i) % 2 == 1:
                copy_row(terms, kept, rows, order[i])
                kept_degrees[kept] = d
                kept += 1
            i = j

    return terms[:kept].copy(), _starts_of(kept_degrees, kept)


@njit(cache=True, nogil=True)
def add(a_terms, a_starts, b_terms, b_starts):
    """The sum of two polynomials: each degree's rows merged, equal monomials cancelling."""
    width = a_terms.shape[1]
    degrees = max(a_starts.shape[0], b_starts.shape[0]) - 1
    terms = np.empty((a_terms.shape[0] + b_terms.shape[0], width), np.uint64)
    starts = np.zeros(degrees + 1, np.int64)
    k = 0
    for d in range(degrees):
        # the rows of degree d in each, empty past its highest degree
        i = a_starts[d] if d + 1 < a_starts.shape[0] else a_terms.shape[0]
        i_end = a_starts[d + 1] if d + 1 < a_starts.shape[0] else a_terms.shape[0]
        j = b_starts[d] if d + 1 < b_starts.shape[0] else b_terms.shape[0]
        j_end = b_starts[d + 1] if d + 1 < b_starts.shape[0] else b_terms.shape[0]

        while i < i_end and j < j_end:
            order = compare_rows(a_terms, i, b_terms, j)
            if order == 0:
                i += 1
                j += 1
            elif order < 0:
                copy_row(terms, k, a_terms, i)
                i += 1
                k += 1
            else:
                copy_row(terms, k, b_terms, j)
                j += 1
                k += 1

        # what is left of either
        while i < i_end:
            copy_row(terms, k, a_terms, i)
            i += 1
            k += 1
        while j < j_end:
            copy_row(terms, k, b_terms, j)
            j += 1
            k += 1
        starts[d + 1] = k

    # nothing cancelled: the arrays are full, and the highest degree has a row
    if k == terms.shape[0] and k > 0:
        return terms, starts

    # the highest degrees may have cancelled entirely
    top = degrees
    while top > 0 and starts[top] == starts[top - 1]:
        top -= 1
    return terms[:k].copy(), starts[:top + 1].copy()


# A product of up to this many pairs, weighted by the row width plus one, may
# be built by inserting each pair's OR into a sorted array
# (docs/architecture/boolean-logic/Graded ANF.md §2).
INSERT_PAIR_WORDS = 768

# A product whose operands use at most this many variables in all may be built
# in a vector of one bit per monomial over them: 2^24 bits are 2 MB.
DENSE_VARIABLES = 24


@njit(cache=True, nogil=True)
def _multiply_by_insertion(a_terms, b_terms):
    """The product, each pair's OR inserted in order: found by binary search, and
    inserted, or cancelled against an equal monomial, by one `memmove` of the rows after it."""
    width = a_terms.shape[1]
    capacity = a_terms.shape[0] * b_terms.shape[0] + 1
    terms = np.empty((capacity, width), np.uint64)
    degrees = np.empty(capacity, np.int64)
    new = np.empty((1, width), np.uint64)
    size = 0
    for i in range(a_terms.shape[0]):
        for j in range(b_terms.shape[0]):
            degree = 0
            for w in range(width):
                new[0, w] = a_terms[i, w] | b_terms[j, w]
                degree += popcount(new[0, w])

            # the first row not below the new monomial
            low, high = 0, size
            while low < high:
                middle = (low + high) >> 1
                if degrees[middle] < degree or (
                    degrees[middle] == degree and compare_rows(terms, middle, new, 0) < 0
                ):
                    low = middle + 1
                else:
                    high = middle

            # cancel it against an equal row, or insert it there
            if low < size and degrees[low] == degree and compare_rows(terms, low, new, 0) == 0:
                move_rows(terms, low, low + 1, size - low - 1)
                move_items(degrees, low, low + 1, size - low - 1)
                size -= 1
            else:
                move_rows(terms, low + 1, low, size - low)
                move_items(degrees, low + 1, low, size - low)
                copy_row(terms, low, new, 0)
                degrees[low] = degree
                size += 1

    return terms[:size].copy(), _starts_of(degrees, size)


@njit(cache=True, nogil=True)
def _variable_masks(a_terms, b_terms):
    """The variables two polynomials use, as one mask per word, and the number
    of them in the words below each word (`offsets`, with the total last).

    Over these `v` variables a monomial $`m`$ has the index
    $`\\sum_w \\mathrm{pext}(m_w, \\mu_w) \\cdot 2^{o_w}`$, a number below $`2^v`$
    whose bits are its variables in order; the map keeps the graded order's
    comparison within a degree, and the degree of $`m`$ is the popcount of
    its index.
    """
    width = a_terms.shape[1]
    masks = np.zeros(width, np.uint64)
    for i in range(a_terms.shape[0]):
        for w in range(width):
            masks[w] |= a_terms[i, w]
    for i in range(b_terms.shape[0]):
        for w in range(width):
            masks[w] |= b_terms[i, w]

    offsets = np.zeros(width + 1, np.int64)
    for w in range(width):
        offsets[w + 1] = offsets[w] + popcount(masks[w])
    return masks, offsets


@njit(cache=True, nogil=True)
def _indices(terms, masks, offsets):
    """Each monomial's index over the variables of `masks` (see `_variable_masks`)."""
    out = np.empty(terms.shape[0], np.uint64)
    for i in range(terms.shape[0]):
        k = np.uint64(0)
        for w in range(terms.shape[1]):
            k |= pext(terms[i, w], masks[w]) << np.uint64(offsets[w])
        out[i] = k

    return out


@njit(cache=True, nogil=True)
def _from_bits(bits, masks, offsets):
    """The graded `(terms, starts)` of the monomials whose index bits are set in `bits`.

    The indices are read in increasing order, and an index's monomial is
    larger exactly when the index is, so each degree comes out sorted.
    """
    width = masks.shape[0]
    variables = offsets[width]

    # the number of monomials of each degree: an index's degree is its popcount
    counts = np.zeros(variables + 1, np.int64)
    for word in range(bits.shape[0]):
        x = bits[word]
        while x:
            low = x & (~x + np.uint64(1))
            counts[popcount(np.uint64(64 * word) | np.uint64(popcount(low - np.uint64(1))))] += 1
            x ^= low

    highest = -1
    for d in range(variables + 1):
        if counts[d]:
            highest = d

    starts = np.zeros(highest + 2, np.int64)
    for d in range(highest + 1):
        starts[d + 1] = starts[d] + counts[d]

    # each monomial into the next row of its degree, the index's bits put back
    # where the variables are
    terms = np.empty((starts[highest + 1], width), np.uint64)
    fill = starts[:highest + 1].copy()
    for word in range(bits.shape[0]):
        x = bits[word]
        while x:
            low = x & (~x + np.uint64(1))
            k = np.uint64(64 * word) | np.uint64(popcount(low - np.uint64(1)))
            d = popcount(k)
            for w in range(width):
                part = (k >> np.uint64(offsets[w])) & (
                    (np.uint64(1) << np.uint64(offsets[w + 1] - offsets[w])) - np.uint64(1)
                )
                terms[fill[d], w] = pdep(part, masks[w])
            fill[d] += 1
            x ^= low

    return terms, starts


# Within a word, the bits whose index has bit i clear, for i = 0, ..., 5.
_LOW_HALVES = np.array([
    0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F,
    0x00FF00FF00FF00FF, 0x0000FFFF0000FFFF, 0x00000000FFFFFFFF
], np.uint64)


@njit(cache=True, nogil=True)
def mobius(bits, variables):
    """In place, the Möbius transform over GF(2) of a vector of $`2^v`$ bits.

    Bit $`k`$ becomes $`\\sum_{j \\preccurlyeq k} b_j`$, the sum over the indices
    whose bits are all set in $`k`$. On the coefficient vector of a polynomial
    over $`v`$ variables this gives its truth table, and on the truth table the
    coefficients, since the transform is its own inverse over GF(2)
    (docs/theory/boolean-functions/Algebraic Normal Form.md). It is one pass
    per variable $`i`$, adding bit $`k`$ into bit $`k + 2^i`$ for each $`k`$
    without bit $`i`$: inside each word for $`i < 6`$, whole words apart above.

    :param bits: The vector, bit $`k`$ at bit $`k \\bmod 64`$ of word $`\\lfloor k / 64 \\rfloor`$.
    :type bits: numpy.ndarray
    :param variables: $`v`$; the vector has $`\\max(1, 2^v / 64)`$ words.
    :type variables: int
    """
    # the passes inside each word
    for i in range(min(variables, 6)):
        shift = np.uint64(1 << i)
        low = _LOW_HALVES[i]
        for w in range(bits.shape[0]):
            x = bits[w]
            bits[w] = x ^ ((x & low) << shift)

    # the passes whole words apart
    stride = 1
    for _ in range(6, variables):
        for base in range(0, bits.shape[0], 2 * stride):
            for w in range(base, base + stride):
                bits[w + stride] ^= bits[w]
        stride *= 2


@njit(cache=True, nogil=True)
def _multiply_dense(a_terms, b_terms, masks, offsets):
    """The product in a vector of one bit per monomial over the operands' variables:
    each pair's OR flips the bit at its index, which is the OR of the two indices."""
    variables = offsets[a_terms.shape[1]]
    a_indices = _indices(a_terms, masks, offsets)
    b_indices = _indices(b_terms, masks, offsets)

    bits = np.zeros(max(1, (1 << variables) >> 6), np.uint64)
    one = np.uint64(1)
    for i in range(a_indices.shape[0]):
        x = a_indices[i]
        for j in range(b_indices.shape[0]):
            k = x | b_indices[j]
            bits[k >> np.uint64(6)] ^= one << (k & np.uint64(63))

    return _from_bits(bits, masks, offsets)


@njit(cache=True, nogil=True)
def _multiply_mobius(a_terms, b_terms, masks, offsets):
    """The product by truth tables: $`c_{fg} = M(M c_f \\wedge M c_g)`$, since a
    product of functions is pointwise and the Möbius transform $`M`$ is its own inverse."""
    variables = offsets[a_terms.shape[1]]
    count = max(1, (1 << variables) >> 6)
    one = np.uint64(1)

    # each operand's coefficient vector
    a_bits = np.zeros(count, np.uint64)
    for k in _indices(a_terms, masks, offsets):
        a_bits[k >> np.uint64(6)] ^= one << (k & np.uint64(63))
    b_bits = np.zeros(count, np.uint64)
    for k in _indices(b_terms, masks, offsets):
        b_bits[k >> np.uint64(6)] ^= one << (k & np.uint64(63))

    # their truth tables, the pointwise product, and its coefficients
    mobius(a_bits, variables)
    mobius(b_bits, variables)
    for w in range(count):
        a_bits[w] &= b_bits[w]
    mobius(a_bits, variables)
    return _from_bits(a_bits, masks, offsets)


# A product of more pairs than this is sorted in blocks of `a`'s rows, each
# block's sum added into the product so far, so that the ORs held at once
# number about this many (8 MB a word) and not all of the pairs.
SORT_BLOCK_PAIRS = 1 << 20


@njit(cache=True, nogil=True)
def _multiply_by_sorting(a_terms, b_terms):
    """The product of two polynomials, by sorting the ORs of each block of pairs and adding the blocks.

    A block holds the pairs of as many rows of `a` as make `SORT_BLOCK_PAIRS`
    pairs, or as many as the product so far has rows if that is more, so
    adding each block costs no more than sorting it; memory then stays within
    a few times the larger of the block and the product, however many pairs
    there are.
    """
    a_count, b_count = a_terms.shape[0], b_terms.shape[0]
    width = a_terms.shape[1]
    terms = np.empty((0, width), np.uint64)
    starts = np.zeros(1, np.int64)
    i = 0
    while True:
        # the ORs of the pairs of rows i to end - 1 of a
        block = max(1, max(SORT_BLOCK_PAIRS, terms.shape[0]) // max(1, b_count))
        end = min(i + block, a_count)
        rows = np.empty(((end - i) * b_count, width), np.uint64)
        k = 0
        for r in range(i, end):
            for j in range(b_count):
                for w in range(width):
                    rows[k, w] = a_terms[r, w] | b_terms[j, w]
                k += 1

        # the block's sum, added into the product so far
        block_terms, block_starts = normalize(rows)
        if i == 0:
            terms, starts = block_terms, block_starts
        else:
            terms, starts = add(terms, starts, block_terms, block_starts)

        i = end
        if i >= a_count:
            return terms, starts


# The cost model `multiply` chooses by, in nanoseconds (Zen 5; fitted to the
# products of docs/architecture/boolean-logic/Graded ANF.md §2): sorting the
# ORs costs about 10 ns a pair while they fit in cache and 35 ns beyond; a
# dense product 400 ns to set up, 1 ns a pair, and 1.5 ns for each word of its
# vector; a Möbius product 500 ns to set up, a quarter of a nanosecond for each
# word of each of its 3v passes, and the same 1.5 ns a word.
SORT_NS_PER_PAIR, SORT_NS_PER_PAIR_BEYOND_CACHE, SORT_CACHED_PAIRS = 10.0, 35.0, 8192
DENSE_SETUP_NS, DENSE_NS_PER_PAIR, DENSE_NS_PER_WORD = 400.0, 1.0, 1.5
MOBIUS_SETUP_NS, MOBIUS_NS_PER_WORD_PASS = 500.0, 0.25


# A product whose operands use more variables than a vector can hold may still
# have many of its pairs among a few of them: the pairs of monomials inside the
# `CORE_VARIABLES` variables in the most monomials are then multiplied in a
# vector, the rest sorted, and the parts added, when that costs less. Below
# `SPLIT_FROM_PAIRS` pairs the split is not considered; adding the parts costs
# about `JOIN_NS_PER_ROW` a row.
CORE_VARIABLES = DENSE_VARIABLES
SPLIT_FROM_PAIRS = 1 << 14
JOIN_NS_PER_ROW = 3.0


@njit(cache=True, nogil=True)
def _sort_ns(pairs):
    """The estimated time to sort the ORs of this many pairs."""
    return pairs * (SORT_NS_PER_PAIR if pairs < SORT_CACHED_PAIRS else SORT_NS_PER_PAIR_BEYOND_CACHE)


@njit(cache=True, nogil=True)
def _vector_ns(pairs, variables):
    """The estimated time of the cheaper of a dense and a Möbius product over this many variables."""
    vector_words = max(1, (1 << variables) >> 6)
    dense_ns = DENSE_SETUP_NS + pairs * DENSE_NS_PER_PAIR + vector_words * DENSE_NS_PER_WORD
    mobius_ns = MOBIUS_SETUP_NS + vector_words * (
        3 * variables * MOBIUS_NS_PER_WORD_PASS + DENSE_NS_PER_WORD
    )
    return min(dense_ns, mobius_ns)


@njit(cache=True, nogil=True)
def _multiply_whole(a_terms, b_terms):
    """The product by whichever of four methods costs least, all the pairs one way (see `multiply`)."""
    width = a_terms.shape[1]
    pairs = a_terms.shape[0] * b_terms.shape[0]
    masks, offsets = _variable_masks(a_terms, b_terms)
    variables = offsets[width]

    # each method's estimated time; where a vector cannot hold the variables,
    # the two vector methods' are set just above sorting's
    sort_ns = _sort_ns(pairs)
    dense_ns = sort_ns + 1.0
    mobius_ns = sort_ns + 1.0
    if variables <= DENSE_VARIABLES:
        vector_words = max(1, (1 << variables) >> 6)
        dense_ns = DENSE_SETUP_NS + pairs * DENSE_NS_PER_PAIR + vector_words * DENSE_NS_PER_WORD
        mobius_ns = MOBIUS_SETUP_NS + vector_words * (
            3 * variables * MOBIUS_NS_PER_WORD_PASS + DENSE_NS_PER_WORD
        )

    if sort_ns <= dense_ns and sort_ns <= mobius_ns:
        if pairs * (width + 1) <= INSERT_PAIR_WORDS:
            return _multiply_by_insertion(a_terms, b_terms)
        return _multiply_by_sorting(a_terms, b_terms)
    if dense_ns <= mobius_ns:
        return _multiply_dense(a_terms, b_terms, masks, offsets)
    return _multiply_mobius(a_terms, b_terms, masks, offsets)


@njit(cache=True, nogil=True)
def _core(a_terms, b_terms):
    """The mask of the `CORE_VARIABLES` variables in the most monomials of the two, one word per word."""
    width = a_terms.shape[1]
    counts = np.zeros(64 * width, np.int64)
    one = np.uint64(1)

    # the number of monomials each variable is in
    for i in range(a_terms.shape[0] + b_terms.shape[0]):
        for w in range(width):
            word = a_terms[i, w] if i < a_terms.shape[0] else b_terms[i - a_terms.shape[0], w]
            while word:
                low = word & (~word + one)
                counts[64 * w + np.int64(popcount(low - one))] += 1
                word ^= low

    # the variable in the most monomials, `CORE_VARIABLES` times over; the
    # lowest of several in equally many. (No `np.argsort`: see `_sorted_distinct`.)
    mask = np.zeros(width, np.uint64)
    for _ in range(CORE_VARIABLES):
        best = -1
        for bit in range(counts.shape[0]):
            if counts[bit] > 0 and (best < 0 or counts[bit] > counts[best]):
                best = bit
        if best < 0:
            break

        mask[best >> 6] |= one << np.uint64(best & 63)
        counts[best] = 0

    return mask


@njit(cache=True, nogil=True)
def _inside(terms, mask):
    """Whether each monomial's variables are all in the mask."""
    inside = np.empty(terms.shape[0], np.bool_)
    for i in range(terms.shape[0]):
        inside[i] = True
        for w in range(terms.shape[1]):
            if terms[i, w] & ~mask[w]:
                inside[i] = False
                break

    return inside


@njit(cache=True, nogil=True)
def _part(terms, inside, wanted):
    """The monomials whose `inside` is `wanted`, still in the graded order."""
    count = 0
    for i in range(terms.shape[0]):
        if inside[i] == wanted:
            count += 1

    part = np.empty((count, terms.shape[1]), np.uint64)
    k = 0
    for i in range(terms.shape[0]):
        if inside[i] == wanted:
            copy_row(part, k, terms, i)
            k += 1

    return part


@njit(cache=True, nogil=True)
def multiply(a_terms, b_terms):
    """The product of two polynomials, by whichever of four methods costs least, or by parts.

    Every method forms the product of each pair of monomials, their OR, and
    cancels repeats in pairs; they differ in how:

    - small products insert each OR into a sorted array as it is formed;
    - others `normalize` the ORs, a block of pairs at a time, and add the blocks;
    - when the operands use few variables, $`v`$ in all, a vector of $`2^v`$
      bits holds the product, one bit per monomial, and each pair flips one;
    - or the product is taken on truth tables, by three Möbius transforms,
      at a cost that depends on $`v`$ and not on the number of pairs.

    When the operands use too many variables for a vector, each may be split
    into the monomials inside a core of few variables and the rest,
    $`f = f_1 + f_2`$ and $`g = g_1 + g_2`$, and then
    $`fg = f_1 g_1 + f_1 g_2 + f_2 g_1 + f_2 g_2`$ by distributivity. Each of
    the four is a product by whichever method costs least for it, which for
    $`f_1 g_1`$, over the core alone, may be a vector; the four are added.

    Every way gives the same result and only the time differs, so the choice
    is made by estimating each way's time (the constants above).
    """
    width = a_terms.shape[1]
    pairs = a_terms.shape[0] * b_terms.shape[0]

    # too many variables for a vector: consider splitting off a core
    if pairs >= SPLIT_FROM_PAIRS and 64 * width > CORE_VARIABLES:
        variables = _variable_masks(a_terms, b_terms)[1][width]
        if variables > DENSE_VARIABLES:
            mask = _core(a_terms, b_terms)
            a_inside, b_inside = _inside(a_terms, mask), _inside(b_terms, mask)
            core_pairs = np.count_nonzero(a_inside) * np.count_nonzero(b_inside)
            core_variables = 0
            for w in range(width):
                core_variables += popcount(mask[w])

            # the split's estimated time: the core's pairs in a vector, the rest
            # sorted, and the parts added
            rest = pairs - core_pairs
            split_ns = (
                _vector_ns(core_pairs, core_variables) + _sort_ns(rest)
                + JOIN_NS_PER_ROW * (rest + min(core_pairs, 1 << core_variables))
            )

            if split_ns < _sort_ns(pairs):
                a_core, a_rest = _part(a_terms, a_inside, True), _part(a_terms, a_inside, False)
                b_core, b_rest = _part(b_terms, b_inside, True), _part(b_terms, b_inside, False)

                terms, starts = _multiply_whole(a_core, b_core)
                for x, y in ((a_core, b_rest), (a_rest, b_core), (a_rest, b_rest)):
                    part_terms, part_starts = _multiply_whole(x, y)
                    terms, starts = add(terms, starts, part_terms, part_starts)
                return terms, starts

    return _multiply_whole(a_terms, b_terms)


# ── Products on threads ──────────────────────────────────────────────────────

# A product on threads is cut into sub-products of about this many pairs at
# least (handing one to a thread costs about what 1,000 pairs do), and into
# about `PIECES_PER_THREAD` of them for each thread, so that a thread that
# finishes early has more to take.
PIECE_PAIRS = 1 << 14
PIECES_PER_THREAD = 4


@njit(inline="always")
def _slot(terms, i):
    """One more than the index of the row's highest variable; 0 for the constant monomial."""
    for w in range(terms.shape[1] - 1, -1, -1):
        word = terms[i, w]
        if word:
            # every bit below the highest set as well: their number is its index plus one
            word |= word >> np.uint64(1)
            word |= word >> np.uint64(2)
            word |= word >> np.uint64(4)
            word |= word >> np.uint64(8)
            word |= word >> np.uint64(16)
            word |= word >> np.uint64(32)
            return 64 * w + np.int64(popcount(word))

    return 0


@njit(cache=True, nogil=True)
def by_highest(terms):
    """The rows grouped by highest variable, the lowest first, each group in the order it had.

    :return: `(rows, offsets)`: `rows[offsets[s]:offsets[s + 1]]` are the
        monomials whose highest variable is variable `s - 1`, and for `s = 0`
        the constant monomial.
    """
    count, width = terms.shape
    slots = 64 * width + 1

    # each row's slot, and the slots' offsets summed from their sizes
    slot = np.empty(count, np.int64)
    offsets = np.zeros(slots + 1, np.int64)
    for i in range(count):
        slot[i] = _slot(terms, i)
        offsets[slot[i] + 1] += 1
    for s in range(slots):
        offsets[s + 1] += offsets[s]

    # each row into the next place in its slot
    at = offsets[:slots].copy()
    rows = np.empty((count, width), np.uint64)
    for i in range(count):
        copy_row(rows, at[slot[i]], terms, i)
        at[slot[i]] += 1

    return rows, offsets


@njit(inline="always")
def _cut(pieces, k, chunk, a_low, a_high, b_low, b_high, pairs_each):
    """Write the sub-products of rows `a_low:a_high` by rows `b_low:b_high`, of about `pairs_each` pairs."""
    a_count, b_count = a_high - a_low, b_high - b_low
    if a_count == 0 or b_count == 0:
        return k

    # the operand with more rows is cut, into slices of equal length
    cut_a = a_count >= b_count
    longer = a_count if cut_a else b_count
    slices = min(longer, (a_count * b_count + pairs_each - 1) // pairs_each)
    for i in range(slices):
        low, high = longer * i // slices, longer * (i + 1) // slices
        pieces[k, 0] = chunk
        if cut_a:
            pieces[k, 1], pieces[k, 2], pieces[k, 3], pieces[k, 4] = a_low + low, a_low + high, b_low, b_high
        else:
            pieces[k, 1], pieces[k, 2], pieces[k, 3], pieces[k, 4] = a_low, a_high, b_low + low, b_low + high
        k += 1

    return k


@njit(cache=True, nogil=True)
def pieces_by_highest(a_offsets, b_offsets, pairs_each):
    """The sub-products a product is cut into, by the highest variable of what they produce.

    The slots (`by_highest`) are taken in runs $`[u, v)`$, each long enough
    to hold `pairs_each` pairs; the pairs of monomials whose product has its
    highest variable in the run are those of two rectangles (see
    `multiply_on_threads`), and each rectangle is cut into slices of about
    `pairs_each` pairs.

    :return: One row `(chunk, a_low, a_high, b_low, b_high)` for each
        sub-product, of rows `a_low:a_high` of one operand's grouped rows by
        rows `b_low:b_high` of the other's; `chunk` numbers the runs that
        have a pair, in increasing order.
    """
    slots = a_offsets.shape[0] - 1
    total = a_offsets[slots] * b_offsets[slots]
    pieces = np.empty((2 * slots + total // pairs_each + 2, 5), np.int64)
    k = 0
    chunk = 0
    u = 0
    while u < slots:
        # the run from u, long enough for its two rectangles to hold `pairs_each` pairs
        v = u + 1
        while v < slots and (
            (a_offsets[v] - a_offsets[u]) * b_offsets[v]
            + a_offsets[u] * (b_offsets[v] - b_offsets[u])
        ) < pairs_each:
            v += 1

        # f_[u,v) g_<v, then f_<u g_[u,v), each cut into slices
        before = k
        k = _cut(pieces, k, chunk, a_offsets[u], a_offsets[v], 0, b_offsets[v], pairs_each)
        k = _cut(pieces, k, chunk, 0, a_offsets[u], b_offsets[u], b_offsets[v], pairs_each)
        if k > before:
            chunk += 1
        u = v

    return pieces[:k].copy()


@njit(cache=True, nogil=True)
def place(terms, part, part_starts, at):
    """Copy each degree's rows of `part` into `terms`, degree $`d`$'s from row `at[d]`.

    :return: The OR of the rows copied: the variables they use.
    """
    width = terms.shape[1]
    used = np.zeros(width, np.uint64)
    for d in range(part_starts.shape[0] - 1):
        k = at[d]
        for i in range(part_starts[d], part_starts[d + 1]):
            for w in range(width):
                terms[k, w] = part[i, w]
                used[w] |= part[i, w]
            k += 1

    return used


def multiply_on_threads(
    a_terms: np.ndarray,
    b_terms: np.ndarray,
    pool: "Executor",
    threads: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The product of two polynomials, cut by distributivity into sub-products that run on threads.

    The slot of a monomial is one more than the index of its highest
    variable, and 0 for the constant monomial (`by_highest`). Write
    $`f_{[u,v)}`$ for the sum of the monomials of $`f`$ whose slot is in
    $`[u, v)`$, and $`f_{<u}`$ for $`f_{[0,u)}`$. The product of two
    monomials is their union, whose slot is the larger of theirs. So the
    pairs of monomials whose product has its slot in $`[u, v)`$ are those
    with one monomial in $`[u, v)`$ and the other below $`v`$, which is two
    rectangles of pairs, and the monomials of $`fg`$ with their slot in
    $`[u, v)`$ are those of

    $`(fg)_{[u,v)} = f_{[u,v)}\\, g_{<v} + f_{<u}\\, g_{[u,v)}.`$

    Equal monomials have the same slot, so nothing cancels
    between two such chunks of the product, and they are never added to each
    other. Within one degree the graded order puts a monomial with a higher
    highest variable later, so each degree of $`fg`$ is the rows of that
    degree of the chunks, one chunk after another: they are copied into
    place, with no comparison.

    Only the sub-products of one chunk are added: its two rectangles, and
    the slices a rectangle of many pairs is cut into (`pieces_by_highest`).
    They are added in pairs, then the sums in pairs, until the chunk has one.
    When most of the monomials share their highest variable, most of the
    pairs are in one chunk, and its last sums are each one thread's work.

    Every sub-product is `multiply` on slices of the rows grouped by highest
    variable; it does not need its operands' rows in the graded order. The
    sub-products, then each round of sums, then the copies run on the pool,
    with the GIL released in each.

    :param a_terms: One polynomial's rows.
    :type a_terms: np.ndarray
    :param b_terms: The other's, of the same width.
    :type b_terms: np.ndarray
    :param pool: The executor whose threads to use.
    :type pool: Executor
    :param threads: The number of its threads, which sets how finely the product is cut.
    :type threads: int
    :return: `(terms, starts, used)`: the arrays `multiply` returns, and the
        OR of the product's rows, the variables it uses.
    :rtype: tuple[np.ndarray, np.ndarray, np.ndarray]
    """
    a, a_offsets = by_highest(a_terms)
    b, b_offsets = by_highest(b_terms)

    # the sub-products, on the pool
    pairs_each = max(PIECE_PAIRS, a.shape[0] * b.shape[0] // (PIECES_PER_THREAD * threads))
    pieces = pieces_by_highest(a_offsets, b_offsets, pairs_each).tolist()
    products = pool.map(lambda piece: multiply(a[piece[1]:piece[2]], b[piece[3]:piece[4]]), pieces)

    # each sub-product with the others of its chunk
    chunks: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for piece, product in zip(pieces, products, strict=True):
        if piece[0] == len(chunks):
            chunks.append([])
        chunks[piece[0]].append(product)

    # each chunk's parts added in pairs, then the sums in pairs, until it has one
    while any(len(parts) > 1 for parts in chunks):
        pairs = [(parts[i], parts[i + 1]) for parts in chunks for i in range(0, len(parts) - 1, 2)]
        added = pool.map(lambda pair: add(*pair[0], *pair[1]), pairs)

        # each chunk's sums in order, then the part an odd number left over
        chunks = [
            [next(added) for _ in range(len(parts) // 2)] + parts[len(parts) - len(parts) % 2:]
            for parts in chunks
        ]
    sums = [parts[0] for parts in chunks]

    # counts[c, d]: the rows of degree d in chunk c; each degree's are placed
    # chunk after chunk
    degrees = max((starts.shape[0] - 1 for _, starts in sums), default=0)
    counts = np.zeros((len(sums), degrees), np.int64)
    for c, (_, part_starts) in enumerate(sums):
        counts[c, :part_starts.shape[0] - 1] = np.diff(part_starts)
    starts = np.zeros(degrees + 1, np.int64)
    np.cumsum(counts.sum(axis=0), out=starts[1:])
    at = starts[:degrees] + np.cumsum(counts, axis=0) - counts

    # the copies into place, on the pool
    terms = np.empty((starts[degrees], a.shape[1]), np.uint64)
    used = np.zeros(a.shape[1], np.uint64)
    for part_used in pool.map(lambda c: place(terms, sums[c][0], sums[c][1], at[c]), range(len(sums))):
        used |= part_used

    return terms, starts, used


@njit(cache=True, nogil=True)
def multiply_monomial(terms, monomial):
    """The product of a polynomial and one monomial $`m`$, a bitset of the same width.

    The rows $`t`$ that share no variable with $`m`$ keep their order: for two
    of them, $`s`$ and $`t`$, the rows $`s \\vee m`$ and $`t \\vee m`$ differ in
    degree by what $`s`$ and $`t`$ do, and in the same variables, so they
    compare as $`s`$ and $`t`$ do (docs/architecture/boolean-logic/Graded ANF.md §2). They are
    already in place, with no search and no sort. Only the rows that meet
    $`m`$ (whose degree drops) are sorted, and the two parts are merged, the
    merge cancelling products that coincide.
    """
    count, width = terms.shape
    degree = 0
    for w in range(width):
        degree += popcount(monomial[w])

    # each row's product with m, kept in place if the row shares no variable
    # with m, and set aside to sort if it does
    kept = np.empty((count, width), np.uint64)
    kept_degrees = np.empty(count, np.int64)
    met = np.empty((count, width), np.uint64)
    n_kept = 0
    n_met = 0
    for i in range(count):
        meets = False
        for w in range(width):
            if terms[i, w] & monomial[w]:
                meets = True
                break

        if meets:
            for w in range(width):
                met[n_met, w] = terms[i, w] | monomial[w]
            n_met += 1
        else:
            for w in range(width):
                kept[n_kept, w] = terms[i, w] | monomial[w]
            kept_degrees[n_kept] = row_degree(terms, i) + degree
            n_kept += 1

    kept_starts = _starts_of(kept_degrees, n_kept)
    if n_met == 0:
        return kept[:n_kept].copy(), kept_starts

    met_terms, met_starts = normalize(met[:n_met].copy())
    return add(kept[:n_kept], kept_starts, met_terms, met_starts)


@njit(cache=True, nogil=True)
def find(terms, starts, monomial):
    """The row holding `monomial`, by binary search within its degree; -1 if it is absent."""
    single = monomial.reshape(1, -1)
    degree = row_degree(single, 0)
    if degree + 1 >= starts.shape[0]:
        return -1

    low, high = starts[degree], starts[degree + 1]
    while low < high:
        middle = (low + high) // 2
        order = compare_rows(terms, middle, single, 0)
        if order == 0:
            return middle
        if order < 0:
            low = middle + 1
        else:
            high = middle

    return -1


@njit(cache=True, nogil=True)
def evaluate(terms, point):
    """The polynomial's value where the variables set in the bitset `point` are 1 and the rest 0.

    A monomial is 1 exactly when every variable in it is 1, that is when it
    has no bit outside `point`.
    """
    value = 0
    for i in range(terms.shape[0]):
        inside = True
        for w in range(terms.shape[1]):
            if terms[i, w] & ~point[w]:
                inside = False
                break
        if inside:
            value ^= 1

    return value


@njit(cache=True, nogil=True)
def assign(terms, zeros, ones):
    """The polynomial with the variables in the bitset `zeros` set to 0 and those in `ones` set to 1.

    A monomial with a variable set to 0 is 0, and a variable set to 1 drops
    out of every monomial it is in; monomials that become equal then cancel
    in pairs.
    """
    rows = np.empty_like(terms)
    k = 0
    for i in range(terms.shape[0]):
        vanishes = False
        for w in range(terms.shape[1]):
            if terms[i, w] & zeros[w]:
                vanishes = True
                break

        if not vanishes:
            for w in range(terms.shape[1]):
                rows[k, w] = terms[i, w] & ~ones[w]
            k += 1

    return normalize(rows[:k])


@njit(cache=True, nogil=True)
def distinct_each(rows, offsets):
    """Which polynomials of a list held as one array are nonzero and equal to none before them.

    :param rows: The polynomials' monomials, as `assign_each` returns them.
    :param offsets: Polynomial `i` is rows `offsets[i]` to `offsets[i + 1] - 1`.
    :return: A Boolean for each polynomial.
    """
    count, width = offsets.shape[0] - 1, rows.shape[1]
    keep = np.zeros(count, np.bool_)

    # a table of the polynomials kept, found by a hash of their rows
    size = 16
    while size < 2 * count:
        size *= 2
    table = np.full(size, -1, np.int64)
    hashes = np.empty(count, np.uint64)

    for i in range(count):
        first, last = offsets[i], offsets[i + 1]
        if first == last:
            continue

        h = np.uint64(last - first)
        for r in range(first, last):
            for w in range(width):
                h = (h ^ rows[r, w]) * np.uint64(0x9E3779B97F4A7C15)
                h ^= h >> np.uint64(29)
        hashes[i] = h

        slot = np.int64(h & np.uint64(size - 1))
        while True:
            j = table[slot]
            if j < 0:
                table[slot] = i
                keep[i] = True
                break

            same = hashes[j] == h and offsets[j + 1] - offsets[j] == last - first
            if same:
                for r in range(last - first):
                    if compare_rows(rows, first + r, rows, offsets[j] + r) != 0:
                        same = False
                        break
            if same:
                break
            slot = (slot + 1) & (size - 1)

    return keep


@njit(cache=True, nogil=True)
def assign_each(rows, offsets, zeros, ones):
    """`assign` applied to each of a list of polynomials held as one array.

    Polynomial `i` is rows `offsets[i]` to `offsets[i + 1] - 1` of `rows`, as
    `reduce_by` takes a basis; the results are returned the same way, with
    their degree starts concatenated likewise.

    :return: `(rows, offsets, starts, start_offsets)`: result `i` has the rows
        `rows[offsets[i]:offsets[i + 1]]` and the degree starts
        `starts[start_offsets[i]:start_offsets[i + 1]]`.
    """
    count = offsets.shape[0] - 1
    out_rows = np.empty_like(rows)
    out_offsets = np.zeros(count + 1, np.int64)
    start_offsets = np.zeros(count + 1, np.int64)
    pieces = []
    for i in range(count):
        terms, starts = assign(rows[offsets[i]:offsets[i + 1]], zeros, ones)
        out_offsets[i + 1] = out_offsets[i] + terms.shape[0]
        out_rows[out_offsets[i]:out_offsets[i + 1]] = terms
        start_offsets[i + 1] = start_offsets[i] + starts.shape[0]
        pieces.append(starts)

    # the degree starts, concatenated
    all_starts = np.empty(start_offsets[count], np.int64)
    for i in range(count):
        all_starts[start_offsets[i]:start_offsets[i + 1]] = pieces[i]
    return out_rows[:out_offsets[count]], out_offsets, all_starts, start_offsets


@njit(inline="always")
def _merge_graded(a, a_degrees, n_a, b, b_degrees, n_b, out, out_degrees):
    """Merge the first `n_a` rows of `a` and the first `n_b` of `b`, each in
    graded order with their degrees beside them, into `out`, equal rows
    cancelling; the number of rows written.

    The degrees are compared here rather than in a helper: an inlined helper
    comparing degree and row made this merge 14 times slower (Graded ANF.md §2).
    """
    i = j = k = 0
    while i < n_a and j < n_b:
        # by degree, then as integers
        if a_degrees[i] != b_degrees[j]:
            c = -1 if a_degrees[i] < b_degrees[j] else 1
        else:
            c = compare_rows(a, i, b, j)

        if c < 0:
            copy_row(out, k, a, i)
            out_degrees[k] = a_degrees[i]
            i += 1
            k += 1
        elif c > 0:
            copy_row(out, k, b, j)
            out_degrees[k] = b_degrees[j]
            j += 1
            k += 1
        else:
            i += 1
            j += 1

    # what is left of either
    while i < n_a:
        copy_row(out, k, a, i)
        out_degrees[k] = a_degrees[i]
        i += 1
        k += 1
    while j < n_b:
        copy_row(out, k, b, j)
        out_degrees[k] = b_degrees[j]
        j += 1
        k += 1

    return k


@njit(cache=True, nogil=True)
def _sort_graded(rows, degrees, count):
    """Put the first `count` rows in graded order in place, each run of equal
    rows kept once if its length is odd; the number of rows left.

    These are the rows of a product with one monomial that meet it, usually a
    few, where an insertion sort, swapping rows word by word, beats any sort
    with setup; more than 32 rows go through `normalize`.
    """
    if count > 32:
        terms, starts = normalize(rows[:count].copy())
        for d in range(starts.shape[0] - 1):
            for i in range(starts[d], starts[d + 1]):
                copy_row(rows, i, terms, i)
                degrees[i] = d
        return terms.shape[0]

    # an insertion sort, swapping rows word by word
    for i in range(1, count):
        j = i
        while j > 0 and (degrees[j] < degrees[j - 1] or (
            degrees[j] == degrees[j - 1] and compare_rows(rows, j, rows, j - 1) < 0
        )):
            for w in range(rows.shape[1]):
                rows[j, w], rows[j - 1, w] = rows[j - 1, w], rows[j, w]
            degrees[j], degrees[j - 1] = degrees[j - 1], degrees[j]
            j -= 1

    # each run of equal rows kept once if its length is odd
    kept = 0
    i = 0
    while i < count:
        run = i + 1
        while run < count and degrees[run] == degrees[i] and compare_rows(rows, run, rows, i) == 0:
            run += 1

        if (run - i) % 2 == 1:
            copy_row(rows, kept, rows, i)
            degrees[kept] = degrees[i]
            kept += 1
        i = run

    return kept


@njit(inline="always")
def divides(a, i, b, j):
    """Whether monomial `i` of `a` divides monomial `j` of `b`: every variable of the first is in the second."""
    for w in range(a.shape[1]):
        if a[i, w] & ~b[j, w]:
            return False
    return True


@njit(cache=True, nogil=True)
def reduce_by(terms, starts, basis_rows, basis_offsets, leads):
    """Top-reduce a polynomial by a list of polynomials, the first whose leading monomial divides first.

    While the leading monomial $`m`$ of the polynomial is not constant and the
    leading monomial $`l_i`$ of some reducer $`g_i`$ divides it, the first
    such $`i`$ is taken and $`(m / l_i) \\cdot g_i`$ is added, which cancels
    $`m`$ and adds only monomials below it. In the Boolean ring $`m / l_i`$ is
    $`m \\wedge \\lnot l_i`$, the variables of $`m`$ not in $`l_i`$.

    The reducers are held as one array, their `terms` one after another, so
    that a basis is three arrays however many polynomials it holds.

    :param terms: The polynomial's monomials; every array has the same width.
    :param starts: The polynomial's degree starts.
    :param basis_rows: The reducers' `terms`, concatenated.
    :param basis_offsets: Reducer `i` is rows `basis_offsets[i]` to `basis_offsets[i + 1] - 1`.
    :param leads: Row `i` is the leading monomial of reducer `i`.
    :return: `(terms, starts)` of the remainder.
    """
    return _reduce_merging(
        terms, starts, basis_rows, basis_offsets[:-1], basis_offsets[1:] - basis_offsets[:-1], leads
    )


@njit(cache=True, nogil=True)
def _reduce_merging(terms, starts, basis_rows, firsts, counts, leads):
    """`reduce_by`, with reducer `i` given as the `counts[i]` rows of `basis_rows` from row `firsts[i]`.

    The remainder lives in one of two buffers, its rows in graded order with
    each row's degree beside them; each step forms its product in scratch
    buffers and merges it with the remainder into the other buffer, so a step
    allocates nothing unless the remainder outgrows the buffers.
    """
    count, width = terms.shape

    # the longest reducer, and the degree of each leading monomial
    longest = 0
    for i in range(counts.shape[0]):
        longest = max(longest, counts[i])
    lead_degrees = np.empty(leads.shape[0], np.int64)
    for i in range(leads.shape[0]):
        lead_degrees[i] = row_degree(leads, i)

    # the remainder's two buffers, the first holding the polynomial
    capacity = 2 * (count + longest) + 16
    rows, degrees = np.empty((capacity, width), np.uint64), np.empty(capacity, np.int64)
    spare, spare_degrees = np.empty((capacity, width), np.uint64), np.empty(capacity, np.int64)
    for d in range(starts.shape[0] - 1):
        for i in range(starts[d], starts[d + 1]):
            copy_row(rows, i, terms, i)
            degrees[i] = d

    # scratch for each step's product
    kept, kept_degrees = np.empty((longest, width), np.uint64), np.empty(longest, np.int64)
    met, met_degrees = np.empty((longest, width), np.uint64), np.empty(longest, np.int64)
    product, product_degrees = np.empty((longest, width), np.uint64), np.empty(longest, np.int64)
    quotient = np.empty((1, width), np.uint64)

    while count > 0 and degrees[count - 1] > 0:
        # the first reducer whose leading monomial divides the remainder's
        top = count - 1
        selected = -1
        for i in range(leads.shape[0]):
            if lead_degrees[i] <= degrees[top] and divides(leads, i, rows, top):
                selected = i
                break
        if selected < 0:
            break

        quotient_degree = degrees[top] - lead_degrees[selected]
        for w in range(width):
            quotient[0, w] = rows[top, w] & ~leads[selected, w]

        # the product q g: the rows of g disjoint from q keep their order when
        # ORed with q (see multiply_monomial); the rest are sorted, then merged in
        n_kept = n_met = 0
        for r in range(firsts[selected], firsts[selected] + counts[selected]):
            meets = False
            for w in range(width):
                if basis_rows[r, w] & quotient[0, w]:
                    meets = True

            if meets:
                degree = 0
                for w in range(width):
                    met[n_met, w] = basis_rows[r, w] | quotient[0, w]
                    degree += popcount(met[n_met, w])
                met_degrees[n_met] = degree
                n_met += 1
            else:
                for w in range(width):
                    kept[n_kept, w] = basis_rows[r, w] | quotient[0, w]
                kept_degrees[n_kept] = row_degree(basis_rows, r) + quotient_degree
                n_kept += 1

        n_met = _sort_graded(met, met_degrees, n_met)
        n_product = _merge_graded(
            kept, kept_degrees, n_kept, met, met_degrees, n_met, product, product_degrees
        )

        # the remainder outgrows the buffers: both grow
        if count + n_product > rows.shape[0]:
            capacity = 2 * (count + n_product)
            grown, grown_degrees = np.empty((capacity, width), np.uint64), np.empty(capacity, np.int64)
            for i in range(count):
                copy_row(grown, i, rows, i)
                grown_degrees[i] = degrees[i]
            rows, degrees = grown, grown_degrees
            spare, spare_degrees = np.empty((capacity, width), np.uint64), np.empty(capacity, np.int64)

        # the remainder plus the product, into the other buffer
        count = _merge_graded(
            rows, degrees, count, product, product_degrees, n_product, spare, spare_degrees
        )
        rows, spare = spare, rows
        degrees, spare_degrees = spare_degrees, degrees

    return rows[:count].copy(), _starts_of(degrees, count)


# a monomial's rank is tabulated up to this degree, and below this value
_RANKED_DEGREE = 16
_RANK_SATURATED = 1 << 56
_ONE = np.uint64(1)


def rank_table(variables: int) -> np.ndarray:
    """The binomial coefficients that rank monomials in up to `variables` variables.

    Entry `[c, i]` is $`\\binom{c}{i}`$ for $`0 \\le c \\le`$ `variables` and
    $`0 \\le i \\le 17`$, with every value of $`2^{56}`$ or more held as $`2^{56}`$.

    :param variables: The number of variables.
    :type variables: int
    :return: The table, as `ranked_words` and `reduce_ranked` take it.
    :rtype: np.ndarray
    """
    table = np.zeros((variables + 1, _RANKED_DEGREE + 2), np.int64)
    table[:, 0] = 1
    for c in range(1, variables + 1):
        table[c, 1:] = np.minimum(table[c - 1, :-1] + table[c - 1, 1:], _RANK_SATURATED)
    return table


def rank_offsets(
    table: np.ndarray,
    variables: int
) -> np.ndarray:
    """Where each degree's monomials begin when those in `variables` variables are numbered.

    The monomials are numbered in the graded order: by degree, and within a
    degree by rank (`ranked_words`). Entry `d` is the number of monomials of
    degree below `d`, $`\\sum_{k < d} \\binom{n}{k}`$ for $`n`$ variables,
    held as $`2^{56}`$ from that value on.

    :param table: `rank_table` of at least `variables` variables.
    :type table: np.ndarray
    :param variables: The number of variables.
    :type variables: int
    :return: The 18 offsets, of degrees 0 to 17.
    :rtype: np.ndarray
    """
    # 17 terms of at most 2 ** 56 each: the sums fit 64 bits
    offsets = np.zeros(_RANKED_DEGREE + 2, np.int64)
    offsets[1:] = np.minimum(np.cumsum(table[variables, :-1]), _RANK_SATURATED)
    return offsets


@njit(inline="always")
def _ranked_position(rows, r, quotient, table, offsets):
    """The number of row `r` of `rows` times the monomial `quotient[0]`, of degree at most 16.

    The monomial $`x_{c_1} \\cdots x_{c_d}`$ with $`c_1 < \\dots < c_d`$ has
    $`\\sum_{i=1}^{d} \\binom{c_i}{i}`$ monomials of its degree below it as
    integers: for each $`i`$, those that agree with it above $`c_i`$ and have
    their $`i`$ lowest variables below $`c_i`$. That count is its rank, and
    its number is the rank added to where its degree begins.
    """
    degree = 0
    rank = 0
    for w in range(rows.shape[1]):
        x = rows[r, w] | quotient[0, w]
        while x:
            # the lowest variable left, and the place it has among the monomial's
            degree += 1
            rank += table[np.int64(trailing_zeros(x)) + 64 * w, degree]
            x &= x - _ONE
    return offsets[degree] + rank


@njit(cache=True, nogil=True)
def ranked_words(rows, layout, table, offsets, limit):
    """Each polynomial of a list as a bitmap over the numbered monomials, its nonzero words only.

    A polynomial is the set of its monomials' numbers (`rank_offsets`), so a
    bitmap with one bit a monomial; adding the polynomial to another held the
    same way is an exclusive or of the words. Only the words with a 1 bit are
    kept, each with its index in the bitmap.

    :param rows: The polynomials' monomials.
    :param layout: Row `i` begins `(first, count)`: polynomial `i` is the
        `count` rows from row `first`, in graded order.
    :param table: `rank_table` of at least as many variables as the rows have bits.
    :param offsets: `rank_offsets` of the variables the monomials are numbered in.
    :param limit: The number of monomials the bitmap covers.
    :return: `(spots, masks, extents)`: polynomial `i` is the `extents[i, 1]`
        words from entry `extents[i, 0]`, the word `masks[k]` at index
        `spots[k]` of the bitmap. A polynomial with a monomial of degree
        above 16, or numbered `limit` or more, has no words.
    """
    total = 0
    for i in range(layout.shape[0]):
        total += layout[i, 1]
    spots, masks = np.empty(total, np.int64), np.empty(total, np.uint64)
    extents = np.empty((layout.shape[0], 2), np.int64)
    nothing = np.zeros((1, rows.shape[1]), np.uint64)

    k = 0
    for i in range(layout.shape[0]):
        extents[i, 0] = k
        at = -1
        for r in range(layout[i, 0], layout[i, 0] + layout[i, 1]):
            if row_degree(rows, r) > _RANKED_DEGREE:
                k = -1
                break
            position = _ranked_position(rows, r, nothing, table, offsets)
            if position >= limit:
                k = -1
                break

            # the monomials are in order, so those of one word are together
            if position >> 6 != at:
                at = position >> 6
                spots[k] = at
                masks[k] = 0
                k += 1
            masks[k - 1] |= _ONE << np.uint64(position & 63)

        if k < 0:
            k = extents[i, 0]
        extents[i, 1] = k - extents[i, 0]

    return spots[:k].copy(), masks[:k].copy(), extents


@njit(inline="always")
def _unrank(position, offsets, table, variables, out, k):
    """Write the monomial numbered `position` into row `k` of `out`; its degree.

    The highest variable $`c_d`$ of the monomial of rank $`r`$ and degree
    $`d`$ is the largest $`c`$ with $`\\binom{c}{d} \\le r`$, and the rest is
    the monomial of rank $`r - \\binom{c_d}{d}`$ and degree $`d - 1`$.
    """
    degree = 0
    while offsets[degree + 1] <= position:
        degree += 1
    rank = position - offsets[degree]

    for w in range(out.shape[1]):
        out[k, w] = 0
    c = variables - 1
    for i in range(degree, 0, -1):
        while table[c, i] > rank:
            c -= 1
        out[k, c >> 6] |= _ONE << np.uint64(c & 63)
        rank -= table[c, i]
        c -= 1
    return degree


@njit(inline="always")
def _take_word(bitmap, w, unranked, rows, degrees, k):
    """Move the monomials of word `w` of a ranked bitmap to rows `k` on, lowest first; the row after them.

    Row `p` of `unranked` is the monomial numbered `p`. The table is only
    read here: a helper that also filled it in, by a call under a branch,
    measured 40 ns a monomial where this measures under 1.
    """
    x = bitmap[w]
    bitmap[w] = 0
    while x:
        position = w * 64 + np.int64(trailing_zeros(x))
        degree = 0
        for v in range(rows.shape[1]):
            rows[k, v] = unranked[position, v]
            degree += popcount(rows[k, v])
        degrees[k] = degree
        x &= x - _ONE
        k += 1
    return k


@njit(cache=True, nogil=True)
def pair_candidate(a, b, zeros, ones, variables, table, offsets, unranked, unranked_count, limit):
    """The S-polynomial of two polynomials, with variables then set to constants.

    With leading monomials $`l_a`$ and $`l_b`$ the S-polynomial is
    $`(l_b / l_a) \\, a + (l_a / l_b) \\, b`$, where $`l_b / l_a`$ is the
    variables of $`l_b`$ not in $`l_a`$: the two products have the leading
    monomial $`l_a \\vee l_b`$, which cancels. Each product's monomials are
    assigned as `assign` does and gathered in a bitmap over the numbered
    monomials (`rank_offsets`), where equal ones cancel.

    :param a: The monomials of the first polynomial, nonzero, in graded order.
    :param b: Those of the second, of the same width.
    :param zeros: The bitset of the variables set to 0.
    :param ones: The bitset of the variables set to 1.
    :param variables: A bound above every variable of the two polynomials.
    :param table: `rank_table` of at least `variables` variables.
    :param offsets: `rank_offsets` of `variables` variables.
    :param unranked: Row `p` is the monomial numbered `p` in `variables`
        variables, for the first `unranked_count[0]` numbers; of the
        polynomials' width, and the bitmap has at most as many bits as it has
        rows. Written here: the numbers this call needs are added.
    :param unranked_count: One entry, the number of rows of `unranked` filled
        in, 0 to begin with. Written here.
    :param limit: The most bits the bitmap may have.
    :return: `(terms, starts)` of the result; `starts` is `[-1]`, and nothing
        was computed, when the monomials up to the degree of
        $`l_a \\vee l_b`$ number more than `limit` or that degree is above 16.
    """
    width = a.shape[1]
    top_degree = 0
    for w in range(width):
        top_degree += popcount(a[a.shape[0] - 1, w] | b[b.shape[0] - 1, w])
    limit = min(limit, unranked.shape[0])
    if top_degree > _RANKED_DEGREE or offsets[top_degree + 1] > limit:
        return a[:0].copy(), np.full(1, -1, np.int64)

    # the monomial at each number the bitmap has
    for p in range(unranked_count[0], offsets[top_degree + 1]):
        _unrank(p, offsets, table, variables, unranked, p)
    unranked_count[0] = max(unranked_count[0], offsets[top_degree + 1])

    bitmap = np.zeros((offsets[top_degree + 1] + 63) >> 6, np.uint64)
    nothing = np.zeros((1, width), np.uint64)
    quotient = np.empty((1, width), np.uint64)
    product = np.empty((1, width), np.uint64)
    for side in range(2):
        poly, other = (a, b) if side == 0 else (b, a)
        for w in range(width):
            quotient[0, w] = other[other.shape[0] - 1, w] & ~poly[poly.shape[0] - 1, w]

        for r in range(poly.shape[0]):
            vanishes = False
            for w in range(width):
                product[0, w] = poly[r, w] | quotient[0, w]
                if product[0, w] & zeros[w]:
                    vanishes = True
                product[0, w] &= ~ones[w]
            if not vanishes:
                at = _ranked_position(product, 0, nothing, table, offsets)
                bitmap[at >> 6] ^= _ONE << np.uint64(at & 63)

    left = 0
    for w in range(bitmap.shape[0]):
        left += popcount(bitmap[w])
    rows, degrees = np.empty((left, width), np.uint64), np.empty(left, np.int64)
    k = 0
    for w in range(bitmap.shape[0]):
        k = _take_word(bitmap, w, unranked, rows, degrees, k)

    return rows, _starts_of(degrees, left)


@njit(cache=True, nogil=True)
def assign_each_ranked(
    rows, offsets, zeros, ones, variables, table, rank_starts, unranked, unranked_count, limit
):
    """`assign_each`, each polynomial gathered in a bitmap over the numbered monomials.

    An assigned monomial flips the bit at its number (`rank_offsets`), so
    equal ones cancel, and the polynomial is read back from the words it
    reached, in order: nothing is sorted but the indices of a few words, and
    when it reached many, the words between the lowest and the highest are
    read instead. When the
    monomials up to the highest degree of the polynomials number more than
    `limit`, or that degree is above 16, `assign_each` does it.

    :param rows: The polynomials' monomials, as `assign_each` takes them.
    :param offsets: Polynomial `i` is rows `offsets[i]` to `offsets[i + 1] - 1`.
    :param zeros: The bitset of the variables set to 0.
    :param ones: The bitset of the variables set to 1.
    :param variables: A bound above every variable of the polynomials.
    :param table: `rank_table` of at least `variables` variables.
    :param rank_starts: `rank_offsets` of `variables` variables.
    :param unranked: The monomial at each number, as `pair_candidate` takes it.
    :param unranked_count: How many of them are filled in, as `pair_candidate` takes it.
    :param limit: The most bits the bitmap may have.
    :return: `(rows, offsets, starts, start_offsets)`, as `assign_each` returns them.
    """
    count, width = offsets.shape[0] - 1, rows.shape[1]

    # a polynomial's last row is its leading monomial
    top_degree = 0
    longest = 0
    for i in range(count):
        if offsets[i + 1] > offsets[i]:
            top_degree = max(top_degree, row_degree(rows, offsets[i + 1] - 1))
            longest = max(longest, offsets[i + 1] - offsets[i])
    limit = min(limit, unranked.shape[0])
    if top_degree > _RANKED_DEGREE or rank_starts[top_degree + 1] > limit:
        return assign_each(rows, offsets, zeros, ones)

    # the monomial at each number the bitmap has
    for p in range(unranked_count[0], rank_starts[top_degree + 1]):
        _unrank(p, rank_starts, table, variables, unranked, p)
    unranked_count[0] = max(unranked_count[0], rank_starts[top_degree + 1])

    bitmap = np.zeros((rank_starts[top_degree + 1] + 63) >> 6, np.uint64)
    reached = np.empty(longest, np.int64)
    nothing = np.zeros((1, width), np.uint64)
    assigned = np.empty((1, width), np.uint64)

    out_rows, out_degrees = np.empty_like(rows), np.empty(rows.shape[0], np.int64)
    out_offsets = np.zeros(count + 1, np.int64)
    all_starts = np.zeros(count * (top_degree + 2), np.int64)
    start_offsets = np.zeros(count + 1, np.int64)

    k = 0
    for i in range(count):
        n_reached = 0
        for r in range(offsets[i], offsets[i + 1]):
            vanishes = False
            for w in range(width):
                if rows[r, w] & zeros[w]:
                    vanishes = True
                assigned[0, w] = rows[r, w] & ~ones[w]
            if vanishes:
                continue

            at = _ranked_position(assigned, 0, nothing, table, rank_starts)
            if bitmap[at >> 6] == 0:
                reached[n_reached] = at >> 6
                n_reached += 1
            bitmap[at >> 6] ^= _ONE << np.uint64(at & 63)

        if n_reached > 32:
            # every word from the lowest reached to the highest
            lowest = highest_word = reached[0]
            for a in range(1, n_reached):
                lowest = min(lowest, reached[a])
                highest_word = max(highest_word, reached[a])
            for w in range(lowest, highest_word + 1):
                k = _take_word(bitmap, w, unranked, out_rows, out_degrees, k)
        else:
            # the words in order; one reached twice is emptied the first time it is taken
            for a in range(1, n_reached):
                moved = reached[a]
                b = a - 1
                while b >= 0 and reached[b] > moved:
                    reached[b + 1] = reached[b]
                    b -= 1
                reached[b + 1] = moved
            for a in range(n_reached):
                k = _take_word(bitmap, reached[a], unranked, out_rows, out_degrees, k)
        out_offsets[i + 1] = k

        # the degree starts: one for each degree up to the highest, and the end
        first = out_offsets[i]
        highest = out_degrees[k - 1] if k > first else -1
        at = start_offsets[i]
        for r in range(first, k):
            all_starts[at + out_degrees[r] + 1] += 1
        for d in range(highest + 1):
            all_starts[at + d + 1] += all_starts[at + d]
        start_offsets[i + 1] = at + highest + 2

    return out_rows[:k], out_offsets, all_starts[:start_offsets[count]], start_offsets


@njit(inline="always")
def _row_hash(rows, r):
    """A hash of row `r` of `rows`."""
    h = np.uint64(0x243F6A8885A308D3)
    for w in range(rows.shape[1]):
        h = (h ^ rows[r, w]) * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(29)
    return h


@njit(cache=True, nogil=True)
def index_leads(buckets, leads, places, count):
    """Fill a hash table of leading monomials, each with the first reducer that has it.

    The table is open-addressed: `buckets` holds reducers, or -1, and a
    leading monomial is found from the bucket of its hash on, up to an empty
    one. Of the reducers with one leading monomial, the table holds the one
    earliest in the order of the basis, by `places`.

    :param buckets: The table, of a power of two entries, more than `count`. Written here.
    :param leads: Row `i` is the leading monomial of reducer `i`.
    :param places: The place of each reducer in the order of the basis.
    :param count: The number of reducers.
    """
    last = buckets.shape[0] - 1
    for b in range(buckets.shape[0]):
        buckets[b] = -1

    for i in range(count):
        b = np.int64(_row_hash(leads, i) & np.uint64(last))
        while True:
            held = buckets[b]
            if held < 0:
                buckets[b] = i
                break
            if compare_rows(leads, held, leads, i) == 0:
                if places[i] < places[held]:
                    buckets[b] = i
                break
            b = (b + 1) & last


@njit(cache=True, nogil=True)
def place_lead(buckets, leads, places, order, index):
    """Enter the reducer that has just taken place `index` of the basis in the tables of its leading monomials.

    :param buckets: The hash table `index_leads` fills. Written here.
    :param leads: Row `i` is the leading monomial of reducer `i`.
    :param places: The place of each reducer in the order of the basis.
        Written here: the reducers from `index` on have moved up by one.
    :param order: The reducers in the order of the basis, the new one at `index`.
    :param index: The new reducer's place.
    """
    for i in range(index, order.shape[0]):
        places[order[i]] = i

    new = order[index]
    last = buckets.shape[0] - 1
    b = np.int64(_row_hash(leads, new) & np.uint64(last))
    while True:
        held = buckets[b]
        if held < 0:
            buckets[b] = new
            break
        if compare_rows(leads, held, leads, new) == 0:
            if places[new] < places[held]:
                buckets[b] = new
            break
        b = (b + 1) & last


@njit(cache=True, nogil=True)
def reduce_ranked(
    terms, starts, variables, table, offsets, unranked, unranked_count,
    basis_rows, layout, spots, masks, leads, order, places, buckets, longest, limit,
    memo, memo_spots, memo_masks, memo_used
):
    """`reduce_by` with the remainder held as a bitmap over the monomials, one bit a monomial.

    Every monomial of a remainder is at most the polynomial's leading
    monomial, so of at most its degree $`D`$. Those in `variables` variables
    are numbered in the graded order (`rank_offsets`), and the remainder is
    the set of numbers whose bit is 1. The leading monomial is then the
    highest 1 bit, and adding a multiple $`q g`$ of a reducer is an
    exclusive or: of the reducer's own words (`ranked_words`) when $`q = 1`$,
    and otherwise of one bit for each monomial of $`g`$, at the number of its
    product with $`q`$, two equal products cancelling. A step costs the words
    or the monomials of the reducer, not the monomials of the remainder. The
    remainder is the same as `reduce_by`'s, the first reducer whose leading
    monomial divides being taken at each step.

    That reducer is found without reading every leading monomial: one that
    divides a monomial of degree $`d`$ is one of its $`2^d`$ divisors, so
    each divisor is looked up in a hash table of the leading monomials
    (`index_leads`), and of those found the earliest in the order of the
    basis is taken. When $`2^d`$ is large against the number of reducers,
    the leading monomials are read in order instead.

    The leading monomial and the reducer determine the product $`q g`$, so a
    product is kept, as words, under its leading monomial's number, and a
    later step with the same leading monomial and reducer adds those words.
    The memo belongs to one list of reducers, whose rows never change: a
    reducer is known in it by its first row.

    When the monomials of degree at most $`D`$ number more than `limit`, or
    $`D`$ is above 16, the reduction is done by merging, as `reduce_by` does it.

    :param terms: The polynomial's monomials; every array has the same width.
    :param starts: The polynomial's degree starts.
    :param variables: A bound above every variable of the polynomial and the reducers.
    :param table: `rank_table` of at least `variables` variables.
    :param offsets: `rank_offsets` of `variables` variables.
    :param unranked: The monomial at each number, as `pair_candidate` takes it.
    :param unranked_count: How many of them are filled in, as `pair_candidate` takes it.
    :param basis_rows: The reducers' monomials.
    :param layout: Row `i` is `(first, count, first word, words)`: reducer `i`
        is the `count` rows of `basis_rows` from row `first`, in graded order,
        and the `words` entries of `spots` and `masks` from entry `first word`.
        The reducers are numbered as they are held, which need not be the
        order of the basis; arrays read by reducer may have spare rows.
    :param spots: `ranked_words` of the reducers, with this `limit`: the index of each word.
    :param masks: The words.
    :param leads: Row `i` is the leading monomial of reducer `i`.
    :param order: The reducers in the order of the basis: the first that divides is taken.
    :param places: The place of each reducer in `order`.
    :param buckets: `index_leads` of the leading monomials.
    :param longest: The most monomials a reducer has.
    :param limit: The most bits the bitmap may have.
    :param memo: Row `p` is `(first row, first word, words)` of the product kept
        for the leading monomial numbered `p`: of the reducer at that first
        row, the `words` entries of `memo_spots` and `memo_masks` from entry
        `first word`; a first row of -1 for none. Written here.
    :param memo_spots: The index of each word of the products kept; written here.
    :param memo_masks: The words; written here.
    :param memo_used: One entry, the number of words kept so far; written here.
        No product is added once the two arrays are full.
    :return: `(terms, starts)` of the remainder.
    """
    count, width = terms.shape
    top_degree = starts.shape[0] - 2
    limit = min(limit, unranked.shape[0])
    if top_degree > _RANKED_DEGREE or offsets[top_degree + 1] > limit:
        # by merging, on the reducers in the order of the basis
        firsts, counts = np.empty(order.shape[0], np.int64), np.empty(order.shape[0], np.int64)
        ordered = np.empty((order.shape[0], width), np.uint64)
        for i in range(order.shape[0]):
            firsts[i], counts[i] = layout[order[i], 0], layout[order[i], 1]
            copy_row(ordered, i, leads, order[i])
        return _reduce_merging(terms, starts, basis_rows, firsts, counts, ordered)

    # the monomial at each number the bitmap has
    for p in range(unranked_count[0], offsets[top_degree + 1]):
        _unrank(p, offsets, table, variables, unranked, p)
    unranked_count[0] = max(unranked_count[0], offsets[top_degree + 1])

    bitmap = np.zeros((offsets[top_degree + 1] + 63) >> 6, np.uint64)
    nothing = np.zeros((1, width), np.uint64)
    for i in range(count):
        position = _ranked_position(terms, i, nothing, table, offsets)
        bitmap[position >> 6] ^= _ONE << np.uint64(position & 63)

    # a product is formed here, with the words it has reached, before it is added
    scratch = np.zeros(bitmap.shape[0], np.uint64)
    reached = np.empty(longest, np.int64)

    # a divisor of the leading monomial, and where each of its variables is
    divisor = np.empty((1, width), np.uint64)
    in_word, as_bit = np.empty(_RANKED_DEGREE, np.int64), np.empty(_RANKED_DEGREE, np.uint64)
    last_bucket = buckets.shape[0] - 1

    top = np.empty((1, width), np.uint64)
    quotient = np.empty((1, width), np.uint64)
    word = bitmap.shape[0] - 1
    while True:
        # the leading monomial: the highest bit left, at or below the last one
        while word >= 0 and bitmap[word] == 0:
            word -= 1
        if word < 0:
            break
        x = bitmap[word]
        x |= x >> np.uint64(1)
        x |= x >> np.uint64(2)
        x |= x >> np.uint64(4)
        x |= x >> np.uint64(8)
        x |= x >> np.uint64(16)
        x |= x >> np.uint64(32)
        position = word * 64 + np.int64(popcount(x)) - 1
        if position == 0:
            break
        degree = 0
        for w in range(width):
            top[0, w] = unranked[position, w]
            degree += popcount(top[0, w])

        # the first reducer, in the order of the basis, whose leading monomial divides it
        selected = -1
        if (1 << degree) * 8 <= order.shape[0]:
            n_variables = 0
            for w in range(width):
                divisor[0, w] = 0
                x = top[0, w]
                while x:
                    in_word[n_variables] = w
                    as_bit[n_variables] = x & (~x + _ONE)
                    x &= x - _ONE
                    n_variables += 1

            # every divisor, each one variable from the last: the divisor 1
            # first, then step `g` changes the variable that is the lowest 1
            # bit of `g` (a Gray code)
            for g in range(1 << degree):
                if g:
                    changed = np.int64(trailing_zeros(np.uint64(g)))
                    divisor[0, in_word[changed]] ^= as_bit[changed]

                b = np.int64(_row_hash(divisor, 0) & np.uint64(last_bucket))
                while True:
                    held = buckets[b]
                    if held < 0:
                        break
                    if compare_rows(leads, held, divisor, 0) == 0:
                        if selected < 0 or places[held] < places[selected]:
                            selected = held
                        break
                    b = (b + 1) & last_bucket
        else:
            for i in range(order.shape[0]):
                if divides(leads, order[i], top, 0):
                    selected = order[i]
                    break
        if selected < 0:
            break

        whole = True
        for w in range(width):
            quotient[0, w] = top[0, w] & ~leads[selected, w]
            if quotient[0, w]:
                whole = False

        if whole:
            # the reducer itself, a word at a time
            for k in range(layout[selected, 2], layout[selected, 2] + layout[selected, 3]):
                bitmap[spots[k]] ^= masks[k]
        elif position < memo.shape[0] and memo[position, 0] == layout[selected, 0]:
            # a product formed before
            for k in range(memo[position, 1], memo[position, 1] + memo[position, 2]):
                bitmap[memo_spots[k]] ^= memo_masks[k]
        else:
            n_reached = 0
            for r in range(layout[selected, 0], layout[selected, 0] + layout[selected, 1]):
                at = _ranked_position(basis_rows, r, quotient, table, offsets)
                if scratch[at >> 6] == 0:
                    reached[n_reached] = at >> 6
                    n_reached += 1
                scratch[at >> 6] ^= _ONE << np.uint64(at & 63)

            # a word reached twice was emptied the first time
            used = memo_used[0]
            keep = position < memo.shape[0] and used + n_reached <= memo_spots.shape[0]
            for k in range(n_reached):
                flips = scratch[reached[k]]
                if flips:
                    bitmap[reached[k]] ^= flips
                    scratch[reached[k]] = 0
                    if keep:
                        memo_spots[used] = reached[k]
                        memo_masks[used] = flips
                        used += 1
            if keep:
                memo[position, 0] = layout[selected, 0]
                memo[position, 1] = memo_used[0]
                memo[position, 2] = used - memo_used[0]
                memo_used[0] = used

    # the remainder's monomials, lowest first
    left = 0
    for w in range(word + 1):
        left += popcount(bitmap[w])
    rows, degrees = np.empty((left, width), np.uint64), np.empty(left, np.int64)

    k = 0
    for w in range(word + 1):
        k = _take_word(bitmap, w, unranked, rows, degrees, k)

    return rows, _starts_of(degrees, left)


# ── Index spaces ─────────────────────────────────────────────────────────────
#
# A polynomial may hold its rows over a space of its own: bit i of a row
# stands for the variable whose key is `space[i]`, the keys increasing and
# each one used by some row (the space is then compact). Two polynomials meet
# in the union of their spaces. A renumbering that keeps the variables in
# order keeps the graded order: the highest bit in which two rows differ moves
# to the highest bit in which their images differ, and the degrees stay. So
# the rows of a polynomial stay sorted when its space grows or shrinks.

@njit(cache=True, nogil=True)
def remap(terms, positions, words):
    """Each row with its bit i moved to bit `positions[i]`, in rows of `words` words.

    :param terms: The rows.
    :param positions: The new index of each bit a row may have set, increasing
        over the bits that are set, so that the rows keep their order.
    :param words: The width of the new rows.
    :return: The renumbered rows.
    """
    count, width = terms.shape
    out = np.zeros((count, words), np.uint64)
    one = np.uint64(1)
    for r in range(count):
        for w in range(width):
            word = terms[r, w]
            while word:
                low = word & (~word + one)
                p = positions[64 * w + np.int64(popcount(low - one))]
                out[r, p >> 6] |= one << np.uint64(p & 63)
                word ^= low

    return out


@njit(cache=True, nogil=True)
def union_space(a, b):
    """The sorted union of two sorted arrays of keys, and where each key of either lands in it.

    :param a: Keys, increasing.
    :param b: Keys, increasing.
    :return: `(union, in_a, in_b)`: the union, and the position in it of each
        key of `a` and of `b`, increasing as `remap` needs them.
    """
    union = np.empty(a.shape[0] + b.shape[0], np.int64)
    in_a = np.empty(a.shape[0], np.int64)
    in_b = np.empty(b.shape[0], np.int64)

    # a key of a alone, of b alone, or of both
    i = j = k = 0
    while i < a.shape[0] or j < b.shape[0]:
        if j == b.shape[0] or (i < a.shape[0] and a[i] < b[j]):
            union[k] = a[i]
            in_a[i] = k
            i += 1
        elif i == a.shape[0] or b[j] < a[i]:
            union[k] = b[j]
            in_b[j] = k
            j += 1
        else:
            union[k] = a[i]
            in_a[i] = k
            in_b[j] = k
            i += 1
            j += 1
        k += 1

    return union[:k].copy(), in_a, in_b


@njit(cache=True, nogil=True)
def compact(terms, space):
    """The rows over only the variables they use, and the keys of those.

    :param terms: The rows, over `space`.
    :param space: The key of each bit's variable.
    :return: `(terms, space)` with every unused variable dropped; the rows
        keep their order, and are returned as they are if every variable is used.
    """
    width = terms.shape[1]
    used = np.zeros(width, np.uint64)
    for r in range(terms.shape[0]):
        for w in range(width):
            used[w] |= terms[r, w]

    kept = 0
    for w in range(width):
        kept += popcount(used[w])
    if kept == space.shape[0]:
        return terms, space

    # each used variable's new position, and its key
    positions = np.empty(space.shape[0], np.int64)
    new_space = np.empty(kept, np.int64)
    k = 0
    for i in range(space.shape[0]):
        if (used[i >> 6] >> np.uint64(i & 63)) & np.uint64(1):
            positions[i] = k
            new_space[k] = space[i]
            k += 1

    return remap(terms, positions, max(1, (kept + 63) >> 6)), new_space


@njit(cache=True, nogil=True)
def same_space(a, b):
    """Whether two spaces hold the same keys."""
    if a.shape[0] != b.shape[0]:
        return False
    for i in range(a.shape[0]):
        if a[i] != b[i]:
            return False
    return True


@njit(cache=True, nogil=True)
def aligned(a_terms, a_space, b_terms, b_space):
    """Two polynomials' rows over the union of their spaces, and the union.

    A polynomial whose space is the union already keeps its rows as they are.
    """
    if same_space(a_space, b_space) and a_terms.shape[1] == b_terms.shape[1]:
        return a_terms, b_terms, a_space

    union, in_a, in_b = union_space(a_space, b_space)
    words = max(1, (union.shape[0] + 63) >> 6)

    a = a_terms
    if union.shape[0] != a_space.shape[0] or a_terms.shape[1] != words:
        a = remap(a_terms, in_a, words)
    b = b_terms
    if union.shape[0] != b_space.shape[0] or b_terms.shape[1] != words:
        b = remap(b_terms, in_b, words)
    return a, b, union


@njit(cache=True, nogil=True)
def spaced_add(a_terms, a_starts, a_space, b_terms, b_starts, b_space):
    """The sum of two polynomials over compact spaces of their own, over the compact space of the sum.

    :return: `(terms, starts, space)`.
    """
    a, b, space = aligned(a_terms, a_space, b_terms, b_space)
    terms, starts = add(a, a_starts, b, b_starts)
    if terms.shape[0] < a.shape[0] + b.shape[0]:
        # a variable leaves the sum only with a monomial that cancelled
        terms, space = compact(terms, space)
    return terms, starts, space


@njit(cache=True, nogil=True)
def spaced_multiply(a_terms, a_starts, a_space, b_terms, b_starts, b_space):
    """The product of two polynomials over spaces of their own, over the compact space of the product.

    :return: `(terms, starts, space)`.
    """
    a, b, space = aligned(a_terms, a_space, b_terms, b_space)

    if b.shape[0] == 1:
        terms, starts = multiply_monomial(a, b[0])
    elif a.shape[0] == 1:
        terms, starts = multiply_monomial(b, a[0])
    else:
        terms, starts = multiply(a, b)

    terms, space = compact(terms, space)
    return terms, starts, space


def spaced_multiply_on_threads(
    a_terms: np.ndarray,
    a_space: np.ndarray,
    b_terms: np.ndarray,
    b_space: np.ndarray,
    pool: "Executor",
    threads: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`spaced_multiply`, the product's parts multiplied on the pool's threads (`multiply_on_threads`).

    Over `DENSE_VARIABLES` variables or fewer the product is one vector, on one thread.

    :return: `(terms, starts, space)`.
    """
    a, b, space = aligned(a_terms, a_space, b_terms, b_space)

    if space.shape[0] <= DENSE_VARIABLES:
        terms, starts = multiply(a, b)
    else:
        terms, starts, used = multiply_on_threads(a, b, pool, threads)
        if sum(word.bit_count() for word in used.tolist()) == space.shape[0]:
            # every variable is still in some monomial: the space is compact as it is
            return terms, starts, space

    terms, space = compact(terms, space)
    return terms, starts, space


@njit(inline="always")
def _position(space, key):
    """The first position in a space whose key is not below `key`: where the key is, if it is there."""
    p, high = 0, space.shape[0]
    while p < high:
        middle = (p + high) >> 1
        if space[middle] < key:
            p = middle + 1
        else:
            high = middle

    return p


@njit(cache=True, nogil=True)
def _into_space(rows, space, words):
    """Rows whose bit i is the variable with key i, renumbered into a space that may lack some of them.

    :param rows: The rows, in any order.
    :param space: The keys of the space, increasing.
    :param words: The width of the rows over the space.
    :return: `(rows, inside)`: the rows over `space`, in the same order, and
        whether every variable they use is in it; the rows mean nothing when it is not.
    """
    out = np.zeros((rows.shape[0], words), np.uint64)
    one = np.uint64(1)
    size = space.shape[0]

    for r in range(rows.shape[0]):
        for w in range(rows.shape[1]):
            word = rows[r, w]
            while word:
                low = word & (~word + one)
                key = 64 * w + np.int64(popcount(low - one))
                p = _position(space, key)
                if p == size or space[p] != key:
                    return out, False

                out[r, p >> 6] |= one << np.uint64(p & 63)
                word ^= low

    return out, True


@njit(cache=True, nogil=True)
def spaced_add_rows(terms, starts, space, rows):
    """The sum of a polynomial over a compact space of its own with a few monomials over variables that are their own keys.

    When the polynomial already uses the monomials' variables, they are
    renumbered into its space and merged in; no array of the polynomial is
    renumbered, and none but the sum is as long as it.

    :param rows: The monomials, bit i the variable with key i, in any order;
        one given twice cancels.
    :return: `(terms, starts, space)`.
    """
    b, inside = _into_space(rows, space, terms.shape[1])
    if not inside:
        b_terms, b_starts, b_space = spaced_from_rows(rows)
        return spaced_add(terms, starts, space, b_terms, b_starts, b_space)

    b_terms, b_starts = normalize(b)
    out, out_starts = add(terms, starts, b_terms, b_starts)
    if out.shape[0] < terms.shape[0] + b_terms.shape[0]:
        out, space = compact(out, space)
    return out, out_starts, space


@njit(cache=True, nogil=True)
def spaced_multiply_rows(terms, starts, space, rows):
    """The product of a polynomial over a compact space of its own with a few monomials over variables that are their own keys.

    :param rows: The other factor's monomials, as `spaced_add_rows` takes them.
    :return: `(terms, starts, space)`.
    """
    b, inside = _into_space(rows, space, terms.shape[1])
    if not inside:
        b_terms, b_starts, b_space = spaced_from_rows(rows)
        return spaced_multiply(terms, starts, space, b_terms, b_starts, b_space)

    if b.shape[0] == 1:
        out, out_starts = multiply_monomial(terms, b[0])
    else:
        b_terms, _ = normalize(b)
        out, out_starts = multiply(terms, b_terms)

    out, space = compact(out, space)
    return out, out_starts, space


@njit(cache=True, nogil=True)
def spaced_find(terms, starts, space, keys):
    """Whether the monomial whose variables have the keys `keys` is a row of a polynomial over a space.

    Each key is found in `space` by binary search and gives one bit of a row,
    which `find` looks up within its degree. A key the space lacks is in no
    monomial, and a key given twice is one variable.
    """
    row = np.zeros(terms.shape[1], np.uint64)
    one = np.uint64(1)
    size = space.shape[0]

    for k in range(keys.shape[0]):
        p = _position(space, keys[k])
        if p == size or space[p] != keys[k]:
            return False
        row[p >> 6] |= one << np.uint64(p & 63)

    return find(terms, starts, row) >= 0


@njit(cache=True, nogil=True)
def _ranked_in_range(keys, low, span):
    """The space of keys that lie within a short range, and each key's position in it.

    A key's position is the number of distinct keys below it, counted in a
    table over the range.

    :param low: The least key.
    :param span: The length of the range the keys lie in, from `low`.
    :return: `(space, positions)`: the distinct keys, increasing, and the
        position in them of each of `keys`.
    """
    # 1 at each key present, then at each place the number of distinct keys below it
    rank = np.zeros(span, np.int64)
    for k in range(keys.shape[0]):
        rank[keys[k] - low] = 1
    distinct = 0
    for i in range(span):
        present = rank[i]
        rank[i] = distinct
        distinct += present

    space = np.empty(distinct, np.int64)
    positions = np.empty(keys.shape[0], np.int64)
    for k in range(keys.shape[0]):
        positions[k] = rank[keys[k] - low]
        space[positions[k]] = keys[k]

    return space, positions


@njit(cache=True, nogil=True)
def _sorted_distinct(keys):
    """The distinct values of an array, increasing: a bottom-up merge sort, then each run of equal values once.

    Written out, where `np.unique` would do: numba's sorts are closures made
    per call site, and a kernel loaded from the cache has been seen to run
    another cached kernel's sort of the same element type (`np.argsort` in
    one, `np.sort` in the other) in place of its own. No kernel here uses
    `np.argsort` or `np.unique`, and `normalize`'s `np.sort` is the only numba
    sort among them (docs/architecture/boolean-logic/Graded ANF.md §2).
    """
    count = keys.shape[0]
    values = keys.copy()
    scratch = np.empty(count, np.int64)

    size = 1
    while size < count:
        for left in range(0, count, 2 * size):
            middle = min(left + size, count)
            right = min(left + 2 * size, count)
            a, b, k = left, middle, left

            while a < middle and b < right:
                if values[b] < values[a]:
                    scratch[k] = values[b]
                    b += 1
                else:
                    scratch[k] = values[a]
                    a += 1
                k += 1

            # what is left of either half
            while a < middle:
                scratch[k] = values[a]
                a += 1
                k += 1
            while b < right:
                scratch[k] = values[b]
                b += 1
                k += 1

        values, scratch = scratch, values
        size *= 2

    # each run of equal values once
    distinct = 0
    for i in range(count):
        if i == 0 or values[i] != values[i - 1]:
            scratch[distinct] = values[i]
            distinct += 1

    return scratch[:distinct].copy()


# The table `_ranked_far_apart` remembers recent keys in has two to this many
# slots; a key's slot is the top bits of its product with an odd constant
# (2^64 over the golden ratio), which spreads keys that share their low bits.
RECENT_KEY_BITS = 12
_SPREAD = np.uint64(0x9E3779B97F4A7C15)


@njit(cache=True, nogil=True)
def _ranked_far_apart(keys):
    """The space of keys spread over too long a range for a table, and each key's position in it.

    The distinct keys are few among many occurrences (variables among
    monomials), so sorting every occurrence would cost most of the call. A
    table remembers the key last seen at each of its slots: a key found
    there is skipped the first time round (the keys that are left hold every
    distinct key, some more than once, and are sorted), and has its position
    there the second.

    :return: `(space, positions)`, as `_ranked_in_range` gives them.
    """
    count = keys.shape[0]
    shift = np.uint64(64 - RECENT_KEY_BITS)
    recent = np.full(1 << RECENT_KEY_BITS, -1, np.int64)
    candidates = np.empty(count, np.int64)

    # the first time round, a key found at its slot is skipped
    found = 0
    for k in range(count):
        slot = (np.uint64(keys[k]) * _SPREAD) >> shift
        if recent[slot] != keys[k]:
            recent[slot] = keys[k]
            candidates[found] = keys[k]
            found += 1
    space = _sorted_distinct(candidates[:found])

    # the second time round, a key found at its slot has its position there
    recent[:] = -1
    where = np.empty(1 << RECENT_KEY_BITS, np.int64)
    positions = np.empty(count, np.int64)
    for k in range(count):
        slot = (np.uint64(keys[k]) * _SPREAD) >> shift
        if recent[slot] != keys[k]:
            recent[slot] = keys[k]
            where[slot] = _position(space, keys[k])
        positions[k] = where[slot]

    return space, positions


@njit(cache=True, nogil=True)
def spaced_from_keys(keys, lengths):
    """The sum of monomials given by their variables' keys, over the compact space of the sum.

    Monomial `r` is the next `lengths[r]` keys of `keys`; a key may repeat
    within a monomial, and a monomial given twice cancels.

    :return: `(terms, starts, space)`.
    """
    count = keys.shape[0]
    low = keys.min() if count else 0
    span = keys.max() - low + 1 if count else 0
    if span <= 4 * count + 4096:
        space, positions = _ranked_in_range(keys, low, span)
    else:
        space, positions = _ranked_far_apart(keys)

    # each monomial as a row over the space; a repeated key sets its bit again
    words = max(1, (space.shape[0] + 63) >> 6)
    rows = np.zeros((lengths.shape[0], words), np.uint64)
    one = np.uint64(1)
    k = 0
    for r in range(lengths.shape[0]):
        for _ in range(lengths[r]):
            p = positions[k]
            rows[r, p >> 6] |= one << np.uint64(p & 63)
            k += 1

    terms, starts = normalize(rows)
    terms, space = compact(terms, space)
    return terms, starts, space


@njit(cache=True, nogil=True)
def spaced_from_rows(rows):
    """The sum of rows whose bit i is the variable with key i, in any order, over its compact space.

    :return: `(terms, starts, space)`.
    """
    terms, starts = normalize(rows)
    terms, space = compact(terms, np.arange(64 * rows.shape[1]))
    return terms, starts, space


@njit(cache=True, nogil=True)
def keys_of(terms, space):
    """Each row's variables' keys, increasing, one row after another.

    :return: `(keys, offsets)`: row `r`'s keys are `keys[offsets[r]:offsets[r + 1]]`.
    """
    count = terms.shape[0]
    offsets = np.empty(count + 1, np.int64)
    offsets[0] = 0
    for r in range(count):
        offsets[r + 1] = offsets[r] + row_degree(terms, r)

    keys = np.empty(offsets[count], np.int64)
    one = np.uint64(1)
    k = 0
    for r in range(count):
        for w in range(terms.shape[1]):
            word = terms[r, w]
            while word:
                low = word & (~word + one)
                keys[k] = space[64 * w + np.int64(popcount(low - one))]
                word ^= low
                k += 1

    return keys, offsets


# ── The variable map ─────────────────────────────────────────────────────────


class Variables:
    """A map from a system's variables to the contiguous indices its bitsets use.

    Variables are indexed in the order they are first seen, unless the map is
    built from a sorted list. The leading monomial of a polynomial depends on
    the order of the indices, so a system that compares leading monomials with
    another representation indexes its variables in that representation's
    order.

    A map is not locked. Threads that add variables to one map take turns
    themselves: two that looked up the same new variable at once could each
    give it an index.

    :ivar names: The variable of each index.
    :vartype names: list[Hashable]
    """

    def __init__(self, names: Iterable[Hashable] = ()) -> None:
        self.names: list[Hashable] = []
        self._index: dict[Hashable, int] = {}
        for name in names:
            self.index(name)

    def __len__(self) -> int:
        return len(self.names)

    def __contains__(self, name: Hashable) -> bool:
        return name in self._index

    def index(self, name: Hashable) -> int:
        """The index of a variable, given the next free index if it is new.

        :param name: The variable.
        :type name: Hashable
        :return: Its index.
        :rtype: int
        """
        if name not in self._index:
            self._index[name] = len(self.names)
            self.names.append(name)
        return self._index[name]

    @property
    def words(self) -> int:
        """The 64-bit words a monomial over these variables needs (at least 1)."""
        return max(1, -(-len(self.names) // 64))

    def monomial(self,
        names: Iterable[Hashable],
        words: int | None = None
    ) -> np.ndarray:
        """The bitset of the monomial that multiplies these variables.

        :param names: The variables; none for the constant monomial 1.
        :type names: Iterable[Hashable]
        :param words: The width of the bitset; by default `words`.
        :type words: int | None
        :return: The bitset.
        :rtype: np.ndarray
        """
        indices = [self.index(name) for name in names]
        return bitset(indices, words if words is not None else self.words)


def bitset(
    indices: Iterable[int],
    words: int
) -> np.ndarray:
    """The bitset with the given bits set: bit `i` at bit `i mod 64` of word `i // 64`.

    :param indices: The bits.
    :type indices: Iterable[int]
    :param words: The number of 64-bit words.
    :type words: int
    :return: The words.
    :rtype: np.ndarray
    """
    words_array = np.zeros(words, np.uint64)
    for i in indices:
        words_array[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    return words_array


def index_sets(terms: np.ndarray) -> list[list[int]]:
    """The indices set in each row of `terms`, each in increasing order."""
    sets = []
    for row in terms.tolist():
        bits = []
        for w, word in enumerate(row):
            while word:
                low = word & -word
                bits.append(64 * w + low.bit_length() - 1)
                word ^= low
        sets.append(bits)

    return sets


def _bits_of(row: np.ndarray) -> list[int]:
    """The indices set in one bitset, in increasing order."""
    bits = []
    for w, word in enumerate(row.tolist()):
        while word:
            low = word & -word
            bits.append(64 * w + low.bit_length() - 1)
            word ^= low

    return bits


def _rows_of(
    integers: list[int],
    words: int | None
) -> np.ndarray:
    """Bitsets in Python ints as rows of `words` 64-bit words; by default as few as hold them all."""
    highest = max(integers, default=0).bit_length()
    width = max(1, -(-highest // 64)) if words is None else words
    if width == 1:
        return np.array(integers, np.uint64).reshape(len(integers), 1)

    # each int as its little-endian bytes, which are its words in order
    size = 8 * width
    data = b"".join([x.to_bytes(size, "little") for x in integers])
    return np.frombuffer(data, "<u8").astype(np.uint64).reshape(len(integers), width)


def integers_of(terms: np.ndarray) -> list[int]:
    """Each row as a bitset in a Python int, in the rows' order."""
    if terms.shape[1] == 1:
        return terms[:, 0].tolist()
    return [sum(word << (64 * w) for w, word in enumerate(row)) for row in terms.tolist()]


def _widen(
    terms: np.ndarray,
    words: int
) -> np.ndarray:
    if terms.shape[1] == words:
        return terms

    wider = np.zeros((terms.shape[0], words), np.uint64)
    wider[:, :terms.shape[1]] = terms
    return wider


# ── The polynomial ───────────────────────────────────────────────────────────


class GradedANF:
    """A polynomial over GF(2) in the Boolean ring, as graded arrays of bitset monomials.

    Variables are indices (see `Variables` for other names). Polynomials of
    different widths combine as if the narrower were padded with zero words.
    Instances are immutable: every operation returns a new polynomial.

    :ivar terms: The monomials, one bitset per row, in the graded order.
    :vartype terms: np.ndarray
    :ivar starts: The first row of each degree, and the row count at the end.
    :vartype starts: np.ndarray
    """
    __slots__ = ("starts", "terms")

    terms: np.ndarray
    starts: np.ndarray

    def __init__(self,
        monomials: Iterable[Iterable[int]] = (),
        words: int | None = None
    ) -> None:
        """The sum of the monomials, each given by its variables' indices.

        A monomial given twice cancels, as in `BooleanANF`; the empty monomial is 1.

        :param monomials: The monomials, each an iterable of variable indices.
        :type monomials: Iterable[Iterable[int]]
        :param words: The width of the bitsets; by default the least that holds every index.
        :type words: int | None
        """
        self.terms, self.starts = normalize(
            _rows_of([sum(1 << int(i) for i in set(m)) for m in monomials], words)
        )

    @classmethod
    def from_integers(cls,
        integers: Iterable[int],
        words: int | None = None
    ) -> Self:
        """The sum of monomials given as bitsets in Python ints, bit `i` for variable `i`.

        :param integers: The monomials; one given twice cancels.
        :type integers: Iterable[int]
        :param words: The width of the bitsets; by default the least that holds every index.
        :type words: int | None
        :return: The polynomial.
        :rtype: Self
        """
        return cls.from_arrays(*normalize(_rows_of(list(integers), words)))

    def integers_of_last(self) -> int:
        """The leading monomial, the last row, as a bitset in a Python int; 0 for the zero polynomial."""
        if not self.terms.shape[0]:
            return 0
        return sum(word << (64 * w) for w, word in enumerate(self.terms[-1].tolist()))

    def integers(self) -> list[int]:
        """Each monomial as a bitset in a Python int, in the graded order."""
        return integers_of(self.terms)

    @classmethod
    def from_arrays(cls,
        terms: np.ndarray,
        starts: np.ndarray
    ) -> Self:
        """A polynomial from arrays already in the graded order, taken as they are.

        :param terms: The monomials.
        :type terms: np.ndarray
        :param starts: The first row of each degree.
        :type starts: np.ndarray
        :return: The polynomial.
        :rtype: Self
        """
        polynomial = cls.__new__(cls)
        polynomial.terms = terms
        polynomial.starts = starts
        return polynomial

    @classmethod
    def zero(cls, words: int = 1) -> Self:
        """The zero polynomial."""
        return cls.from_arrays(np.zeros((0, words), np.uint64), np.zeros(1, np.int64))

    @classmethod
    def one(cls, words: int = 1) -> Self:
        """The constant 1."""
        return cls.from_arrays(np.zeros((1, words), np.uint64), np.array([0, 1], np.int64))

    @classmethod
    def monomial(cls, bits: np.ndarray) -> Self:
        """The polynomial with one monomial, given as a bitset."""
        terms = bits.reshape(1, -1).astype(np.uint64)
        degree = sum(int(word).bit_count() for word in bits.tolist())
        starts = np.zeros(degree + 2, np.int64)
        starts[degree + 1] = 1
        return cls.from_arrays(terms, starts)

    @classmethod
    def from_anf(cls,
        anf: "BooleanANF",
        variables: Variables | None = None
    ) -> Self:
        """The same polynomial as a `BooleanANF`.

        :param anf: The polynomial.
        :type anf: BooleanANF
        :param variables: The map from the ANF's variables to indices, extended
            with any it does not have; None when the variables are already
            non-negative ints, used as the indices themselves.
        :type variables: Variables | None
        :raises ValueError: If no map is given and a variable is not an int
            from 0 to `BooleanANF.NAMED_KEYS - 1`.
        :return: The polynomial.
        :rtype: Self
        """
        if variables is None:
            small = anf._small
            if small is not None:
                # bitsets over the ints themselves already
                return cls.from_integers(small)

            terms, starts, space = anf._spaced()
            if space.shape[0] and space[-1] >= (
                import_module("FRLab.BooleanLogic.BooleanANF").NAMED_KEYS
            ):
                raise ValueError("an ANF whose variables are not all ints from 0 to 2**61 - 2 needs a Variables map")

            # the ints are the indices: bit i of a row moves to bit space[i]
            words = (int(space[-1]) >> 6) + 1 if space.shape[0] else 1
            return cls.from_arrays(remap(terms, space, words), starts)

        indexed = [[variables.index(v) for v in term] for term in anf.terms]
        return cls(indexed, variables.words)

    def to_anf(self, variables: Variables | None = None) -> "BooleanANF":
        """The same polynomial as a `BooleanANF`.

        :param variables: The map whose names to use; None for the indices themselves.
        :type variables: Variables | None
        :return: The polynomial.
        :rtype: BooleanANF
        """
        # BooleanANF is built on this module, so it is imported only when used
        # (by module: the package rebinds the name BooleanANF to the class)
        boolean_anf = import_module("FRLab.BooleanLogic.BooleanANF")

        if variables is None:
            if self.terms.shape[0] <= boolean_anf.SMALL_TERMS and self.words <= boolean_anf.INDEX_LIMIT // 64:
                # few monomials over small ints: the bitsets a small ANF holds are
                # these rows
                return boolean_anf._of_ints(frozenset(integers_of(self.terms)))
            terms, space = compact(self.terms, np.arange(64 * self.words))
            return boolean_anf._of_spaced((terms, self.starts, space))

        names = variables.names
        return boolean_anf.BooleanANF(
            frozenset(frozenset(names[i] for i in m) for m in index_sets(self.terms)),
            fast_init=True
        )

    # ── shape ──

    @property
    def words(self) -> int:
        """The 64-bit words in each monomial's bitset."""
        return self.terms.shape[1]

    def __len__(self) -> int:
        return self.terms.shape[0]

    def __bool__(self) -> bool:
        return self.terms.shape[0] > 0

    def degree(self) -> int:
        """The highest degree of a monomial; 0 for constants, as `BooleanANF.degree` gives it."""
        return max(self.starts.shape[0] - 2, 0)

    def lead(self) -> np.ndarray | None:
        """The leading monomial's bitset: the highest in the graded order; None for 0."""
        return self.terms[-1] if self.terms.shape[0] else None

    def widened(self, words: int) -> "GradedANF":
        """The same polynomial with bitsets of `words` words, no fewer than it has.

        :param words: The width.
        :type words: int
        :return: The polynomial at that width.
        :rtype: GradedANF
        """
        if words == self.words:
            return self
        if words < self.words:
            raise ValueError(f"a polynomial of {self.words} words cannot be narrowed to {words}")
        return GradedANF.from_arrays(_widen(self.terms, words), self.starts)

    def is_one(self) -> bool:
        """Whether the polynomial is the constant 1."""
        return self.terms.shape[0] == 1 and self.starts.shape[0] == 2

    def monomials(self) -> Iterator[tuple[int, ...]]:
        """Each monomial as its variables' indices, in the graded order."""
        for row in self.terms:
            yield tuple(_bits_of(row))

    # ── arithmetic ──

    def _aligned(self, other: "GradedANF") -> tuple[np.ndarray, np.ndarray]:
        words = max(self.words, other.words)
        return _widen(self.terms, words), _widen(other.terms, words)

    def __add__(self, other: "GradedANF") -> "GradedANF":
        """The sum, which is the XOR of the two functions."""
        if self.terms.shape[1] == other.terms.shape[1]:
            return GradedANF.from_arrays(*add(self.terms, self.starts, other.terms, other.starts))
        mine, theirs = self._aligned(other)
        return GradedANF.from_arrays(*add(mine, self.starts, theirs, other.starts))

    __xor__ = __add__

    def __mul__(self, other: "GradedANF") -> "GradedANF":
        """The product, which is the AND of the two functions."""
        mine, theirs = self._aligned(other)
        if other.terms.shape[0] == 1:
            return GradedANF.from_arrays(*multiply_monomial(mine, theirs[0]))
        if self.terms.shape[0] == 1:
            return GradedANF.from_arrays(*multiply_monomial(theirs, mine[0]))
        return GradedANF.from_arrays(*multiply(mine, theirs))

    __and__ = __mul__

    def __invert__(self) -> "GradedANF":
        """The complement: the sum with 1."""
        return self + GradedANF.one(self.words)

    def times_monomial(self, bits: np.ndarray) -> "GradedANF":
        """The product with one monomial, given as a bitset.

        :param bits: The monomial.
        :type bits: np.ndarray
        :return: The product.
        :rtype: GradedANF
        """
        words = max(self.words, bits.shape[0])
        monomial = np.zeros(words, np.uint64)
        monomial[:bits.shape[0]] = bits
        return GradedANF.from_arrays(*multiply_monomial(_widen(self.terms, words), monomial))

    def assign(self,
        zeros: np.ndarray,
        ones: np.ndarray
    ) -> "GradedANF":
        """The polynomial with some variables given values.

        :param zeros: The bitset of the variables set to 0, at least `words` words.
        :type zeros: np.ndarray
        :param ones: The bitset of the variables set to 1, at least `words` words.
        :type ones: np.ndarray
        :return: The polynomial in the remaining variables.
        :rtype: GradedANF
        """
        words = self.words
        return GradedANF.from_arrays(*assign(self.terms, zeros[:words], ones[:words]))

    def __contains__(self, monomial: Iterable[int]) -> bool:
        """Whether a monomial, given by its variables' indices, is a term."""
        if not isinstance(monomial, np.ndarray):
            monomial = [int(i) for i in monomial]
            if any(i >= 64 * self.words for i in monomial):
                return False
            monomial = bitset(monomial, self.words)

        # a wider bitset is a term only if its extra words are zero
        bits = monomial
        if bits.shape[0] > self.words:
            if np.any(bits[self.words:]):
                return False
            bits = bits[:self.words]

        return find(self.terms, self.starts, np.ascontiguousarray(bits, np.uint64)) >= 0

    def __call__(self, point: Iterable[int]) -> int:
        """The value at a point: `point[i]` is variable `i`'s value, 0 or 1.

        :param point: The values.
        :type point: Iterable[int]
        :return: The polynomial's value, 0 or 1.
        :rtype: int
        """
        values = np.asarray(list(point), dtype=np.uint8)
        if values.shape[0] < 64 * self.words:
            values = np.concatenate([values, np.zeros(64 * self.words - values.shape[0], np.uint8)])
        bits = np.packbits(values[:64 * self.words], bitorder="little").view("<u8")
        return int(evaluate(self.terms, bits.astype(np.uint64)))

    # an operation never changes a polynomial's arrays, so a copy is the
    # polynomial itself
    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict) -> Self:
        return self

    # ── comparison ──

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GradedANF):
            return NotImplemented
        if self.terms.shape[0] != other.terms.shape[0]:
            return False
        mine, theirs = self._aligned(other)
        return bool(np.array_equal(mine, theirs))

    def __hash__(self) -> int:
        # trailing zero words do not change the polynomial: read column by
        # column, they are trailing zero bytes, and those are not hashed
        return hash((self.terms.shape[0], self.terms.T.tobytes().rstrip(b"\0")))

    def __repr__(self) -> str:
        return f"GradedANF({[list(m) for m in self.monomials()]!r})"
