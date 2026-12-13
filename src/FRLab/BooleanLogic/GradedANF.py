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
  monomials is the OR of their bitsets, and $`m`$ divides $`m'`$ exactly when
  $`m \\wedge \\lnot m' = 0`$.
- **Monomials are sorted, by degree and then by value.** The monomials sit in
  one array, `terms`, of shape `(count, words)`, ascending in the order
  $`m < m'`$ when $`\\deg m < \\deg m'`$, or the degrees are equal and $`m`$'s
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
    from FRLab.BooleanLogic.BooleanANF import BooleanANF

u64 = types.uint64


@intrinsic
def popcount(typingctx, word):
    """The number of 1 bits of a 64-bit word: one `POPCNT` instruction."""
    signature = u64(u64)

    def codegen(context, builder, sig, args):
        return builder.ctpop(args[0])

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


@njit(cache=True)
def pext_portable(word, mask):
    """The bits of `word` where `mask` has a 1, packed into the low bits in order: `pext`, one bit at a time."""
    out = np.uint64(0)
    bit = np.uint64(1)
    while mask:
        low = mask & (~mask + np.uint64(1))
        if word & low:
            out |= bit
        bit <<= np.uint64(1)
        mask ^= low
    return out


@njit(cache=True)
def pdep_portable(word, mask):
    """The low bits of `word`, in order, placed where `mask` has a 1: `pdep`, one bit at a time."""
    out = np.uint64(0)
    bit = np.uint64(1)
    while mask:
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
        _memmove(builder, _byte_pointer(builder, ary.data, args[1], row),
                 _byte_pointer(builder, ary.data, args[2], row), builder.mul(args[3], row))
        return context.get_dummy_value()

    return signature, codegen


@intrinsic
def move_items(typingctx, array, to, frm, count):
    """Move items `frm` to `frm + count - 1` of a contiguous 1-D array to start at `to`: one `llvm.memmove`."""
    signature = types.void(array, types.int64, types.int64, types.int64)

    def codegen(context, builder, sig, args):
        ary = context.make_array(sig.args[0])(context, builder, args[0])
        item = cgutils.unpack_tuple(builder, ary.strides, 1)[0]
        _memmove(builder, _byte_pointer(builder, ary.data, args[1], item),
                 _byte_pointer(builder, ary.data, args[2], item), builder.mul(args[3], item))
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


@njit(cache=True)
def _starts_of(degrees, count):
    """The `starts` of `count` rows sorted by degree, whose degrees are `degrees`."""
    highest = -1
    for i in range(count):
        highest = max(highest, degrees[i])
    starts = np.zeros(highest + 2, np.int64)
    for i in range(count):
        starts[degrees[i] + 1] += 1
    for d in range(highest + 1):
        starts[d + 1] += starts[d]
    return starts


# From this many one-word rows, `normalize` moves the rows into their degrees
# and sorts each degree's words with `np.sort`; below it, and for wider rows,
# it merge-sorts an index of the rows (docs/architecture/boolean-logic/Graded ANF.md §2).
SORT_WORDS_FROM = 512


@njit(cache=True)
def _cancel_pairs(rows):
    """Rows sorted into the graded order, with each run of equal rows kept once if its length is odd."""
    count = rows.shape[0]
    terms = np.empty_like(rows)
    degrees = np.empty(count, np.int64)
    k = 0
    i = 0
    while i < count:
        j = i + 1
        while j < count and compare_rows(rows, i, rows, j) == 0:
            j += 1
        if (j - i) % 2 == 1:
            copy_row(terms, k, rows, i)
            degrees[k] = row_degree(rows, i)
            k += 1
        i = j
    return terms[:k].copy(), _starts_of(degrees, k)


@njit(cache=True)
def normalize(rows):
    """Sort monomials into the graded order, cancelling repeats in pairs.

    Both ways sort by degree first, with a counting sort. Within a degree,
    one-word rows, once there are `SORT_WORDS_FROM` of them, are moved into
    place and their words sorted directly; otherwise an index of the rows is
    merge-sorted, which moves no row until the end.

    :param rows: Monomials in any order, each possibly repeated.
    :return: `(terms, starts)`: the polynomial they sum to.
    """
    count, width = rows.shape
    degrees = np.empty(count, np.int64)
    for i in range(count):
        degrees[i] = row_degree(rows, i)
    starts = _starts_of(degrees, count)

    if width == 1 and count >= SORT_WORDS_FROM:
        words = np.empty(count, np.uint64)
        fill = starts[:-1].copy()
        for i in range(count):
            words[fill[degrees[i]]] = rows[i, 0]
            fill[degrees[i]] += 1
        for d in range(starts.shape[0] - 1):
            words[starts[d]:starts[d + 1]] = np.sort(words[starts[d]:starts[d + 1]])
        return _cancel_pairs(words.reshape(count, 1))

    # counting sort by degree, then a merge sort of each degree's rows by value
    order = np.empty(count, np.int64)
    fill = starts[:-1].copy()
    for i in range(count):
        order[fill[degrees[i]]] = i
        fill[degrees[i]] += 1
    scratch = np.empty(count, np.int64)
    for d in range(starts.shape[0] - 1):
        low, high = starts[d], starts[d + 1]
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
    terms = np.empty((count, width), np.uint64)
    kept_degrees = np.empty(count, np.int64)
    kept = 0
    i = 0
    while i < count:
        j = i + 1
        while j < count and compare_rows(rows, order[i], rows, order[j]) == 0:
            j += 1
        if (j - i) % 2 == 1:
            copy_row(terms, kept, rows, order[i])
            kept_degrees[kept] = degrees[order[i]]
            kept += 1
        i = j
    return terms[:kept].copy(), _starts_of(kept_degrees, kept)


@njit(cache=True)
def add(a_terms, a_starts, b_terms, b_starts):
    """The sum of two polynomials: each degree's rows merged, equal monomials cancelling."""
    width = a_terms.shape[1]
    degrees = max(a_starts.shape[0], b_starts.shape[0]) - 1
    terms = np.empty((a_terms.shape[0] + b_terms.shape[0], width), np.uint64)
    starts = np.zeros(degrees + 1, np.int64)
    k = 0
    for d in range(degrees):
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
        while i < i_end:
            copy_row(terms, k, a_terms, i)
            i += 1
            k += 1
        while j < j_end:
            copy_row(terms, k, b_terms, j)
            j += 1
            k += 1
        starts[d + 1] = k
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


@njit(cache=True)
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
            low, high = 0, size
            while low < high:
                middle = (low + high) >> 1
                if degrees[middle] < degree or (degrees[middle] == degree
                                                and compare_rows(terms, middle, new, 0) < 0):
                    low = middle + 1
                else:
                    high = middle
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


@njit(cache=True)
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


@njit(cache=True)
def _indices(terms, masks, offsets):
    """Each monomial's index over the variables of `masks` (see `_variable_masks`)."""
    out = np.empty(terms.shape[0], np.uint64)
    for i in range(terms.shape[0]):
        k = np.uint64(0)
        for w in range(terms.shape[1]):
            k |= pext(terms[i, w], masks[w]) << np.uint64(offsets[w])
        out[i] = k
    return out


@njit(cache=True)
def _from_bits(bits, masks, offsets):
    """The graded `(terms, starts)` of the monomials whose index bits are set in `bits`.

    The indices are read in increasing order, and an index's monomial is
    larger exactly when the index is, so each degree comes out sorted.
    """
    width = masks.shape[0]
    variables = offsets[width]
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
    terms = np.empty((starts[highest + 1], width), np.uint64)
    fill = starts[:highest + 1].copy()
    for word in range(bits.shape[0]):
        x = bits[word]
        while x:
            low = x & (~x + np.uint64(1))
            k = np.uint64(64 * word) | np.uint64(popcount(low - np.uint64(1)))
            d = popcount(k)
            for w in range(width):
                part = (k >> np.uint64(offsets[w])) & ((np.uint64(1) << np.uint64(offsets[w + 1] - offsets[w])) - np.uint64(1))
                terms[fill[d], w] = pdep(part, masks[w])
            fill[d] += 1
            x ^= low
    return terms, starts


# Within a word, the bits whose index has bit i clear, for i = 0, ..., 5.
_LOW_HALVES = np.array([0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F,
                        0x00FF00FF00FF00FF, 0x0000FFFF0000FFFF, 0x00000000FFFFFFFF], np.uint64)


@njit(cache=True)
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
    for i in range(min(variables, 6)):
        shift = np.uint64(1 << i)
        low = _LOW_HALVES[i]
        for w in range(bits.shape[0]):
            x = bits[w]
            bits[w] = x ^ ((x & low) << shift)
    stride = 1
    for _ in range(6, variables):
        for base in range(0, bits.shape[0], 2 * stride):
            for w in range(base, base + stride):
                bits[w + stride] ^= bits[w]
        stride *= 2


@njit(cache=True)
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


@njit(cache=True)
def _multiply_mobius(a_terms, b_terms, masks, offsets):
    """The product by truth tables: $`c_{fg} = M(M c_f \\wedge M c_g)`$, since a
    product of functions is pointwise and the Möbius transform $`M`$ is its own inverse."""
    variables = offsets[a_terms.shape[1]]
    count = max(1, (1 << variables) >> 6)
    one = np.uint64(1)
    a_bits = np.zeros(count, np.uint64)
    for k in _indices(a_terms, masks, offsets):
        a_bits[k >> np.uint64(6)] ^= one << (k & np.uint64(63))
    b_bits = np.zeros(count, np.uint64)
    for k in _indices(b_terms, masks, offsets):
        b_bits[k >> np.uint64(6)] ^= one << (k & np.uint64(63))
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


@njit(cache=True)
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
        block = max(1, max(SORT_BLOCK_PAIRS, terms.shape[0]) // max(1, b_count))
        end = min(i + block, a_count)
        rows = np.empty(((end - i) * b_count, width), np.uint64)
        k = 0
        for r in range(i, end):
            for j in range(b_count):
                for w in range(width):
                    rows[k, w] = a_terms[r, w] | b_terms[j, w]
                k += 1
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


@njit(cache=True)
def multiply(a_terms, b_terms):
    """The product of two polynomials, by whichever of four methods costs least.

    Every method forms the product of each pair of monomials, their OR, and
    cancels repeats in pairs; they differ in how:

    - small products insert each OR into a sorted array as it is formed;
    - others `normalize` the ORs, a block of pairs at a time, and add the blocks;
    - when the operands use few variables, $`v`$ in all, a vector of $`2^v`$
      bits holds the product, one bit per monomial, and each pair flips one;
    - or the product is taken on truth tables, by three Möbius transforms,
      at a cost that depends on $`v`$ and not on the number of pairs.

    The choice estimates each method's time (the constants above), so every
    method gives the same result and only the time differs.
    """
    width = a_terms.shape[1]
    pairs = a_terms.shape[0] * b_terms.shape[0]
    masks, offsets = _variable_masks(a_terms, b_terms)
    variables = offsets[width]
    sort_ns = pairs * (SORT_NS_PER_PAIR if pairs < SORT_CACHED_PAIRS else SORT_NS_PER_PAIR_BEYOND_CACHE)
    dense_ns = sort_ns + 1.0
    mobius_ns = sort_ns + 1.0
    if variables <= DENSE_VARIABLES:
        vector_words = max(1, (1 << variables) >> 6)
        dense_ns = DENSE_SETUP_NS + pairs * DENSE_NS_PER_PAIR + vector_words * DENSE_NS_PER_WORD
        mobius_ns = MOBIUS_SETUP_NS + vector_words * (3 * variables * MOBIUS_NS_PER_WORD_PASS + DENSE_NS_PER_WORD)
    if sort_ns <= dense_ns and sort_ns <= mobius_ns:
        if pairs * (width + 1) <= INSERT_PAIR_WORDS:
            return _multiply_by_insertion(a_terms, b_terms)
        return _multiply_by_sorting(a_terms, b_terms)
    if dense_ns <= mobius_ns:
        return _multiply_dense(a_terms, b_terms, masks, offsets)
    return _multiply_mobius(a_terms, b_terms, masks, offsets)


@njit(cache=True)
def multiply_monomial(terms, monomial):
    """The product of a polynomial and one monomial $`m`$, a bitset of the same width.

    The rows $`t`$ that share no variable with $`m`$ keep their order: for two
    of them, $`t \\vee m`$ and $`t' \\vee m`$ differ in degree by what $`t`$
    and $`t'`$ do, and in the same variables, so they compare as $`t`$ and
    $`t'`$ do (docs/architecture/boolean-logic/Graded ANF.md §2). They are
    already in place, with no search and no sort. Only the rows that meet
    $`m`$ (whose degree drops) are sorted, and the two parts are merged, the
    merge cancelling products that coincide.
    """
    count, width = terms.shape
    degree = 0
    for w in range(width):
        degree += popcount(monomial[w])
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


@njit(cache=True)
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


@njit(cache=True)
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


@njit(cache=True)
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


@njit(cache=True)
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


@njit(cache=True)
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
    for i in range(1, count):
        j = i
        while j > 0 and (degrees[j] < degrees[j - 1] or (degrees[j] == degrees[j - 1]
                                                       and compare_rows(rows, j, rows, j - 1) < 0)):
            for w in range(rows.shape[1]):
                rows[j, w], rows[j - 1, w] = rows[j - 1, w], rows[j, w]
            degrees[j], degrees[j - 1] = degrees[j - 1], degrees[j]
            j -= 1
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


@njit(cache=True)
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

    The remainder lives in one of two buffers, its rows in graded order with
    each row's degree beside them; each step forms its product in scratch
    buffers and merges it with the remainder into the other buffer, so a step
    allocates nothing unless the remainder outgrows the buffers.
    """
    count, width = terms.shape
    longest = 0
    for i in range(basis_offsets.shape[0] - 1):
        longest = max(longest, basis_offsets[i + 1] - basis_offsets[i])
    lead_degrees = np.empty(leads.shape[0], np.int64)
    for i in range(leads.shape[0]):
        lead_degrees[i] = row_degree(leads, i)

    capacity = 2 * (count + longest) + 16
    rows, degrees = np.empty((capacity, width), np.uint64), np.empty(capacity, np.int64)
    spare, spare_degrees = np.empty((capacity, width), np.uint64), np.empty(capacity, np.int64)
    for d in range(starts.shape[0] - 1):
        for i in range(starts[d], starts[d + 1]):
            copy_row(rows, i, terms, i)
            degrees[i] = d
    kept, kept_degrees = np.empty((longest, width), np.uint64), np.empty(longest, np.int64)
    met, met_degrees = np.empty((longest, width), np.uint64), np.empty(longest, np.int64)
    product, product_degrees = np.empty((longest, width), np.uint64), np.empty(longest, np.int64)
    quotient = np.empty((1, width), np.uint64)

    while count > 0 and degrees[count - 1] > 0:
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

        # The product q g: the rows of g disjoint from q keep their order when
        # ORed with q (see multiply_monomial); the rest are sorted, then merged in.
        n_kept = n_met = 0
        for r in range(basis_offsets[selected], basis_offsets[selected + 1]):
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
        n_product = _merge_graded(kept, kept_degrees, n_kept, met, met_degrees, n_met, product, product_degrees)

        if count + n_product > rows.shape[0]:
            capacity = 2 * (count + n_product)
            grown, grown_degrees = np.empty((capacity, width), np.uint64), np.empty(capacity, np.int64)
            for i in range(count):
                copy_row(grown, i, rows, i)
                grown_degrees[i] = degrees[i]
            rows, degrees = grown, grown_degrees
            spare, spare_degrees = np.empty((capacity, width), np.uint64), np.empty(capacity, np.int64)
        count = _merge_graded(rows, degrees, count, product, product_degrees, n_product, spare, spare_degrees)
        rows, spare = spare, rows
        degrees, spare_degrees = spare_degrees, degrees
    return rows[:count].copy(), _starts_of(degrees, count)


# ── The variable map ─────────────────────────────────────────────────────────


class Variables:
    """A map from a system's variables to the contiguous indices its bitsets use.

    Variables are indexed in the order they are first seen, unless the map is
    built from a sorted list. The leading monomial of a polynomial depends on
    the order of the indices, so a system that compares leading monomials with
    another representation indexes its variables in that representation's
    order.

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

    def monomial(self, names: Iterable[Hashable], words: int | None = None) -> np.ndarray:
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


def bitset(indices: Iterable[int], words: int) -> np.ndarray:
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


def _rows_of(integers: list[int], words: int | None) -> np.ndarray:
    """Bitsets in Python ints as rows of `words` 64-bit words; by default as few as hold them all."""
    highest = max(integers, default=0).bit_length()
    width = max(1, -(-highest // 64)) if words is None else words
    if width == 1:
        return np.array(integers, np.uint64).reshape(len(integers), 1)
    mask = (1 << 64) - 1
    return np.array([[(x >> (64 * w)) & mask for w in range(width)] for x in integers],
                    np.uint64).reshape(len(integers), width)


def _widen(terms: np.ndarray, words: int) -> np.ndarray:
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

    def __init__(self, monomials: Iterable[Iterable[int]] = (), words: int | None = None) -> None:
        """The sum of the monomials, each given by its variables' indices.

        A monomial given twice cancels, as in `BooleanANF`; the empty monomial is 1.

        :param monomials: The monomials, each an iterable of variable indices.
        :type monomials: Iterable[Iterable[int]]
        :param words: The width of the bitsets; by default the least that holds every index.
        :type words: int | None
        """
        self.terms, self.starts = normalize(_rows_of([sum(1 << int(i) for i in set(m)) for m in monomials], words))

    @classmethod
    def from_integers(cls, integers: Iterable[int], words: int | None = None) -> Self:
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
        rows = self.terms.tolist()
        if self.words == 1:
            return [row[0] for row in rows]
        return [sum(word << (64 * w) for w, word in enumerate(row)) for row in rows]

    @classmethod
    def from_arrays(cls, terms: np.ndarray, starts: np.ndarray) -> Self:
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
    def from_anf(cls, anf: BooleanANF, variables: Variables | None = None) -> Self:
        """The same polynomial as a `BooleanANF`.

        :param anf: The polynomial.
        :type anf: BooleanANF
        :param variables: The map from the ANF's variables to indices, extended
            with any it does not have; None when the variables are already
            non-negative ints, used as the indices themselves.
        :type variables: Variables | None
        :raises ValueError: If no map is given and a variable is not a non-negative int.
        :return: The polynomial.
        :rtype: Self
        """
        if variables is None:
            if not anf._named:
                return anf._graded()
            # ints at or above INDEX_LIMIT, which the ANF names but the caller
            # asked to be used as indices all the same
            if not all(isinstance(v, (int, np.integer)) and v >= 0 for term in anf.terms for v in term):
                raise ValueError("an ANF whose variables are not all non-negative ints needs a Variables map")
            return cls(anf.terms)
        indexed = [[variables.index(v) for v in term] for term in anf.terms]
        return cls(indexed, variables.words)

    def to_anf(self, variables: Variables | None = None) -> BooleanANF:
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
            if self.words <= boolean_anf.INDEX_LIMIT // 64:
                return boolean_anf.BooleanANF._of(self)
            # an index at or above INDEX_LIMIT is a named variable of a BooleanANF
            return boolean_anf.BooleanANF(frozenset(frozenset(m) for m in index_sets(self.terms)), fast_init=True)
        names = variables.names
        return boolean_anf.BooleanANF(frozenset(frozenset(names[i] for i in m) for m in index_sets(self.terms)),
                                      fast_init=True)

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

    def assign(self, zeros: np.ndarray, ones: np.ndarray) -> "GradedANF":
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

    # an operation never changes a polynomial's arrays, so a copy is the polynomial itself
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
