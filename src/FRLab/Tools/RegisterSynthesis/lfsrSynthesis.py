import numpy as np
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic

from FRLab.BooleanLogic.GradedANF import popcount

from FRLab.Compilation.Backends.LLVM import slice_words
from FRLab.Compilation.Sliced import to_blocks


def _berlekamp_massey_bijective(seq):
    """Shortest LFSR generating `seq` whose update map is a bijection.

    A Fibonacci register is a bijection exactly when the bit the shift discards
    enters the feedback linearly and alone, i.e. f(s) = s[0] XOR B(s[1..m-1]).
    Imposing that on the generation condition f(seq[t..t+m-1]) = seq[t+m] and
    moving the known terms together gives

        B(seq[t+1], ..., seq[t+m-1])  =  seq[t+m] XOR seq[t]
               window w_t, m-1 bits           target d_t

    For a *linear* register B must itself be linear, so this is a system of
    GF(2) equations in the m-1 unknown tap coefficients rather than the lookup
    table the nonlinear variant solves. A fit exists at length m exactly when
    that system is consistent, which elimination decides.

    .. warning::
        A bijective register emits a *purely* periodic sequence, because every
        state of a bijection lies on a cycle. If `seq` is not purely periodic -- if it has a genuine transient -- no
        bijective register reproduces it, and the search degenerates rather than
        failing. Writing rho for the least period and tau for the minimal
        preperiod, positions tau-1 and tau-1+rho carry equal windows but opposite
        targets, so every length up to N - tau - rho is inconsistent and the
        result is N - tau - rho + 1: slope 1 in len(seq). See `docs/architecture/registers/Bijective Register Synthesis.md`.

    :param seq: A prefix of a binary sequence.
    :type seq: list[int]
    :return: The register length m and the degree-m connection polynomial, in
        the same coefficient convention `berlekamp_massey` returns.
    :rtype: tuple[int, numpy.ndarray]
    :raises ValueError: If no length below len(seq) admits a bijective fit.
    """
    seq = _bit_array(seq)
    m, polynomial = _bijective_fit(seq)
    if m == 0:
        raise ValueError(
            f"No bijective LFSR of length below {len(seq)} generates this sequence."
        )
    return m, polynomial


def berlekamp_massey(seq, bijective = False):
    """Recover the shortest LFSR whose output matches `seq`.

    The polynomial returned satisfies the **dual** relationship with the
    sequence -- it convolves it to zero -- which is the convention `Fibonacci`
    and `Galois` take as constructor input, so no reversal is needed at the
    boundary. See `docs/theory/conventions/Polynomial Conventions.md`.

    The register this produces is **not** always a bijection. It taps bit 0, and
    hence is invertible, only when the returned polynomial reaches full degree L.
    Nothing in the algorithm forces that tap, so a singular update map is a
    routine outcome on unstructured input rather than an edge case worth
    ignoring. Passing `bijective=True`
    restricts the search to the invertible ones -- but read the warning in
    :func:`_berlekamp_massey_bijective` first, because on a sequence with a
    transient that search degenerates rather than failing outright.

    Given several sequences, one per row of a two-dimensional array, it returns
    their **joint** relation: the shortest that every row satisfies
    (`joint_relation`). The rows are fitted together, bit-sliced, so that each
    operation of the fit acts on 64 to 512 of them at once
    (docs/architecture/registers/Bijective Register Synthesis.md, "Several
    sequences at once").

    :param seq: A prefix of a binary sequence, or an array with one prefix
        per row, all of the same length.
    :type seq: list[int] | list[list[int]] | numpy.ndarray
    :param bijective: If True, return the shortest LFSR whose update map is a
        bijection. Defaults to False, the original behaviour. One sequence only.
    :type bijective: bool
    :return: The linear complexity and the connection polynomial.
    :rtype: tuple[int, numpy.ndarray]
    :raises ValueError: If `bijective` is set for several sequences.
    """
    if isinstance(seq, np.ndarray):
        several = seq.ndim == 2
    else:
        # a list of lists; np.ndim of the whole list would convert all of it,
        # which costs as much as a short fit
        several = len(seq) > 0 and np.ndim(seq[0]) == 1

    if several:
        if bijective:
            raise ValueError("bijective=True takes one sequence, not a batch of them")
        return joint_relation(_berlekamp_massey_rows(np.asarray(seq, dtype=np.uint8)))
    if bijective:
        return _berlekamp_massey_bijective(seq)

    seq = _bit_array(seq)
    return _berlekamp_massey(len(seq), seq)


def _bit_array(seq) -> np.ndarray:
    """A binary sequence as an array of bytes, one bit in each.

    Only the lowest bit of each entry is read afterwards. A list of Python
    ints goes through `bytes`, which reads it several times faster than
    `numpy.asarray` does.

    :param seq: The sequence.
    :type seq: Iterable[int] | numpy.ndarray
    :return: Its terms, as `uint8`.
    :rtype: numpy.ndarray
    """
    if isinstance(seq, np.ndarray):
        return np.ascontiguousarray(seq, dtype=np.uint8)
    if not isinstance(seq, (list, tuple)):
        seq = list(seq)
    try:
        return np.frombuffer(bytes(seq), np.uint8)
    except (TypeError, ValueError):
        # entries that are not ints from 0 to 255
        return np.asarray(seq, dtype=np.uint8)


# ── One sequence, 64 bits to a word ─────────────────────────────────────────
#
# Berlekamp-Massey as in Massey's paper, with the sequence and both
# polynomials held 64 coefficients to a word. At step n the discrepancy is
#
#     d = sum over i = 0 .. L of C[i] s[n - i]        (over GF(2))
#
# which pairs C read upward with s read downward. So the sequence is stored
# reversed: s[n] is bit `top - n` of `rev`. Then s[n - i] is bit
# (top - n) + i, the window of the sequence the step needs starts at bit
# top - n and runs upward as C does, and d is the parity of the AND of C with
# that window, a word at a time. The update C <- C + x^(n - m) B is a shifted
# XOR of words. Nothing else of the algorithm changes: the same discrepancy,
# the same update, the same rule 2L <= n for when the length grows.
#
# C has degree at most L and B, the polynomial before the last change of
# length, degree at most the length it had then (`prev_L`), so each loop runs
# over only the words those degrees reach.


@intrinsic
def _trailing_zeros(typingctx, word):
    """The position of the lowest set bit of a nonzero 64-bit word."""
    signature = types.uint64(types.uint64)

    def codegen(context, builder, sig, args):
        return builder.cttz(args[0], cgutils.false_bit)

    return signature, codegen


@njit(cache=True)
def _write_reversed(rev, top, start, bits):
    """Store terms `start`, `start + 1`, ... of a sequence in `rev`: term n as bit `top - n`."""
    one = np.uint64(1)
    for i in range(bits.shape[0]):
        if bits[i] & 1:
            at = top - start - i
            rev[at >> 6] |= one << np.uint64(at & 63)


@njit(cache=True)
def _unpacked(words, count):
    """The first `count` bits of packed words, one to a byte."""
    out = np.empty(count, np.uint8)
    one = np.uint64(1)
    for i in range(count):
        out[i] = (words[i >> 6] >> np.uint64(i & 63)) & one
    return out


@njit(cache=True)
def _bm_words(rev, top, start, stop, curr, prev, spare, L, m, prev_L):
    """Steps `start` to `stop - 1` of Berlekamp-Massey on packed words.

    :param rev: The sequence reversed, term n as bit `top - n`, with one word
        beyond the word of bit `top`.
    :param curr: The connection polynomial C, coefficient i as bit i; it must
        hold bit `stop` and one word beyond.
    :param prev: The polynomial B from before the last change of length.
    :param spare: Scratch of the same size, which becomes B when the length
        changes.
    :param L: The linear complexity so far.
    :param m: The step of the last change of length, -1 if there was none.
    :param prev_L: The linear complexity before that change, which bounds the
        degree of B.
    :return: `L`, `m`, `prev_L`, and the arrays now holding B and the scratch.
    """
    sixty_four = np.uint64(64)

    for n in range(start, stop):
        # the window of the sequence starts at bit top - n
        at = top - n
        word = at >> 6
        bit = np.uint64(at & 63)
        last = L >> 6

        # the discrepancy: the parity of C AND the window
        d = np.uint64(0)
        if bit == 0:
            for k in range(last + 1):
                d ^= curr[k] & rev[word + k]
        else:
            back = sixty_four - bit
            for k in range(last + 1):
                d ^= curr[k] & ((rev[word + k] >> bit) | (rev[word + k + 1] << back))

        if popcount(d) & 1:
            grows = 2 * L <= n
            if grows:
                # C as it is now is the next B
                for k in range(last + 1):
                    spare[k] = curr[k]

            # C <- C + x^(n - m) B
            shift = n - m
            word = shift >> 6
            bit = np.uint64(shift & 63)
            if bit == 0:
                for k in range((prev_L >> 6) + 1):
                    curr[word + k] ^= prev[k]
            else:
                back = sixty_four - bit
                for k in range((prev_L >> 6) + 1):
                    value = prev[k]
                    curr[word + k] ^= value << bit
                    curr[word + k + 1] ^= value >> back

            if grows:
                prev, spare = spare, prev
                prev_L = L
                L = n + 1 - L
                m = n

    return L, m, prev_L, prev, spare


@njit(cache=True)
def _berlekamp_massey(N, seq):
    """The linear complexity and connection polynomial of the first `N` terms of `seq`."""
    words = (N >> 6) + 2
    rev = np.zeros(words, np.uint64)
    _write_reversed(rev, N - 1, 0, seq[:N])

    # C = B = 1
    curr = np.zeros(words, np.uint64)
    prev = np.zeros(words, np.uint64)
    spare = np.zeros(words, np.uint64)
    curr[0] = 1
    prev[0] = 1

    L, _, _, _, _ = _bm_words(rev, N - 1, 0, N, curr, prev, spare, 0, -1, 0)
    return L, _unpacked(curr, L + 1)


@njit(cache=True)
def _bijective_fit(seq):
    """The shortest bijective fit of `_berlekamp_massey_bijective`, by elimination on packed rows.

    For each length m in turn, the equation of position t is the row of
    m - 1 coefficients seq[t+1 .. t+m-1] with target seq[t+m] + seq[t]. A row
    is one run of m bits of the packed sequence, the window and then
    seq[t+m], with seq[t] added to its last bit. Rows are reduced as they
    come against an echelon basis, each basis row kept under the lowest
    column it has a 1 in. A row that reduces to the target bit alone reads
    0 = 1: the system is inconsistent, and the length is given up at once,
    without the rows that remain. When every row has been filed, the basis
    is solved from the highest pivot column down with every free coefficient
    0, which is the solution reduced row echelon form gives: the pivot
    columns of a system do not depend on how it is eliminated (column c is a
    pivot exactly when some combination of the rows has its lowest 1 in c),
    and the solution with the other coefficients 0 is unique.

    :param seq: The sequence, one bit to a byte.
    :type seq: numpy.ndarray
    :return: The length and the connection polynomial, or 0 and an empty
        array when no length below `len(seq)` has a fit.
    :rtype: tuple[int, numpy.ndarray]
    """
    N = seq.shape[0]
    one = np.uint64(1)
    sixty_four = np.uint64(64)

    packed = np.zeros((N >> 6) + 3, np.uint64)
    for n in range(N):
        if seq[n] & 1:
            packed[n >> 6] |= one << np.uint64(n & 63)

    row = np.empty((N >> 6) + 1, np.uint64)
    solution = np.empty((N >> 6) + 1, np.uint64)
    basis = np.empty(64, np.uint64)
    # for each column, the basis row whose lowest 1 is there;
    # the columns filled, in order
    row_of = np.full(N, -1, np.int64)
    pivots = np.empty(N, np.int64)

    for m in range(1, N):
        width = m - 1
        words = (width >> 6) + 1
        target = np.uint64(width & 63)
        keep = ~np.uint64(0) >> (np.uint64(63) - target)
        rank = 0
        consistent = True

        for t in range(N - m):
            # the row of position t: the window, then seq[t+m] + seq[t]
            first = (t + 1) >> 6
            bit = np.uint64((t + 1) & 63)
            if bit == 0:
                for k in range(words):
                    row[k] = packed[first + k]
            else:
                back = sixty_four - bit
                for k in range(words):
                    row[k] = (packed[first + k] >> bit) | (packed[first + k + 1] << back)
            row[words - 1] &= keep
            row[words - 1] ^= ((packed[t >> 6] >> np.uint64(t & 63)) & one) << target

            # reduce it against the basis, under its lowest 1
            k = 0
            while True:
                while k < words and row[k] == 0:
                    k += 1
                if k == words:
                    # a combination of the rows before it
                    break
                column = 64 * k + np.int64(_trailing_zeros(row[k]))
                if column == width:
                    consistent = False
                    break
                held = row_of[column]
                if held < 0:
                    if (rank + 1) * words > basis.shape[0]:
                        larger = np.empty(2 * (rank + 1) * words, np.uint64)
                        larger[:rank * words] = basis[:rank * words]
                        basis = larger
                    for j in range(words):
                        basis[rank * words + j] = row[j]
                    row_of[column] = rank
                    pivots[rank] = column
                    rank += 1
                    break
                for j in range(k, words):
                    row[j] ^= basis[held * words + j]

            if not consistent:
                break

        if consistent:
            # coefficient j is bit j; bit `width` is set so that a row's target
            # joins its parity
            for k in range(words):
                solution[k] = 0
            solution[words - 1] = one << target

            # back-substitution, from the highest pivot column down
            for column in range(width - 1, -1, -1):
                held = row_of[column]
                if held >= 0:
                    parity = np.uint64(0)
                    for j in range(column >> 6, words):
                        parity ^= basis[held * words + j] & solution[j]
                    if popcount(parity) & 1:
                        solution[column >> 6] |= one << np.uint64(column & 63)

            # Coefficient convention: _from_poly taps bit (size - idx) for each
            # nonzero P[idx] with idx >= 1, and drops the lowest-index entry, which
            # is why P[0] is set. Bit 0 needs idx = m; window position j is state
            # bit j+1, hence idx = m-1-j.
            polynomial = np.zeros(m + 1, np.uint8)
            polynomial[0] = 1
            polynomial[m] = 1
            for j in range(width):
                if (solution[j >> 6] >> np.uint64(j & 63)) & one:
                    polynomial[m - 1 - j] = 1
            return m, polynomial

        # forget this length's pivots before the next
        for i in range(rank):
            row_of[pivots[i]] = -1

    return 0, np.zeros(0, np.uint8)


def berlekamp_massey_iterator(seq, yield_rate = 1000, bijective = False):
    """Stream the Berlekamp-Massey fit, yielding the current result periodically.

    :param seq: A binary sequence or generator of one.
    :type seq: Iterable[int]
    :param yield_rate: Number of bits consumed between yields.
    :type yield_rate: int
    :param bijective: If True, yield the shortest fit whose update map is a
        bijection, matching `berlekamp_massey(..., bijective=True)` on the
        prefix consumed so far.
    :type bijective: bool
    :return: Successive (length, polynomial) pairs, the last covering all of seq.
    :rtype: Iterator[tuple[int, numpy.ndarray]]
    :raises ValueError: If bijective is True and some prefix admits no
        bijective fit.
    """
    if bijective:
        # The bijective fit is a rescan over m, not an incremental update, so
        # there is no streaming core to reuse: each yield reports the fit for
        # the prefix consumed so far. Cost per yield is that of the batch call.
        prefix = []
        for bit in seq:
            prefix.append(bit)
            if len(prefix) % yield_rate == 0:
                yield _berlekamp_massey_bijective(prefix)
        if len(prefix) % yield_rate:
            yield _berlekamp_massey_bijective(prefix)
        return

    # Each chunk below is read with zip(range(yield_rate), seq), which draws
    # from an iterator where it left off but restarts a list or array from its
    # first bit: without this, a list never runs out and the loop never ends.
    seq = iter(seq)

    # The fit of `_bm_words`, a chunk at a time. `capacity` bits of the
    # sequence fit, term n as bit capacity - 1 - n of `rev`; the polynomials
    # hold bit `capacity` and a word beyond.
    capacity = 2**10
    rev = np.zeros(capacity // 64 + 1, dtype=np.uint64)
    curr_guess = np.zeros(capacity // 64 + 2, dtype=np.uint64)
    curr_guess[0] = 1
    prev_guess = np.zeros(capacity // 64 + 2, dtype=np.uint64)
    prev_guess[0] = 1
    spare = np.zeros(capacity // 64 + 2, dtype=np.uint64)

    linear_complexity = 0
    last_update = -1
    previous_complexity = 0

    NotEnded = True
    start_idx = 0

    while NotEnded:
        # if it's time to resize (powers of 2)
        while start_idx + yield_rate >= capacity:
            # term n moves from bit capacity - 1 - n to bit 2 capacity - 1 - n:
            # up by `capacity` bits, which is capacity / 64 whole words
            new_rev = np.zeros(2 * capacity // 64 + 1, dtype=np.uint64)
            new_rev[capacity // 64 : capacity // 64 + rev.shape[0]] = rev
            rev = new_rev

            new_curr_guess = np.zeros(2 * capacity // 64 + 2, dtype=np.uint64)
            new_curr_guess[:curr_guess.shape[0]] = curr_guess
            curr_guess = new_curr_guess

            new_prev_guess = np.zeros(2 * capacity // 64 + 2, dtype=np.uint64)
            new_prev_guess[:prev_guess.shape[0]] = prev_guess
            prev_guess = new_prev_guess

            spare = np.zeros(2 * capacity // 64 + 2, dtype=np.uint64)

            capacity *= 2

        # read the next chunk
        new_chunk = _bit_array([x for _,x in zip(range(yield_rate), seq)])
        if len(new_chunk) < yield_rate:
            NotEnded = False
        _write_reversed(rev, capacity - 1, start_idx, new_chunk)

        # update variables with JIT code
        linear_complexity, last_update, previous_complexity, prev_guess, spare \
            = _bm_words(
                rev, capacity - 1, start_idx, start_idx + len(new_chunk),
                curr_guess, prev_guess, spare,
                linear_complexity, last_update, previous_complexity
            )

        # update the index and yield
        start_idx += yield_rate
        yield(linear_complexity, _unpacked(curr_guess, linear_complexity + 1))


# ── Several sequences at once ───────────────────────────────────────────────
#
# Berlekamp-Massey run on many sequences in the bit-sliced layout: the bits
# s_n of 64 W sequences are one block of W words, as are the coefficients of
# their connection polynomials, so the discrepancy and the update of every
# sequence's polynomial are computed together, a word operation for 64 of
# them. What differs between sequences is when the length changes; that is
# a mask over the lanes, and the polynomials are chosen between under it.
#
# Each lane follows `_berlekamp_massey` exactly. Its polynomial C and the
# shifted previous polynomial B' = x^(n - m) B, which the update adds to C,
# are kept as arrays of blocks. B' is multiplied by x at every step, in every
# lane, so it is stored at an offset that moves down by one per step instead
# of being copied: B'[i] is `shifted[offset + i]`.


@njit(cache=True)
def _sliced_bm(sequences, rows):
    """Berlekamp-Massey on every lane of bit-sliced sequences, `(groups, N, words)`.

    :return: The length of each of the first `rows` lanes' relation, and the
        relations' coefficients, row by row, lane `j`'s in row `j`.
    """
    groups, N, words = sequences.shape
    lanes = 64 * words
    lengths = np.zeros(groups * lanes, np.int64)
    polynomials = np.zeros((groups, N + 1, words), np.uint64)
    discrepancy = np.empty(words, np.uint64)
    grows = np.empty(words, np.uint64)

    for g in range(groups):
        count = min(lanes, rows - g * lanes)
        L = lengths[g * lanes:(g + 1) * lanes]
        C = polynomials[g]
        shifted = np.zeros((N + 3, words), np.uint64)
        offset = N + 1

        # C = 1 and B' = x (B = 1, m = -1) in every lane
        C[0, :] = np.uint64(0xFFFFFFFFFFFFFFFF)
        shifted[offset + 1, :] = np.uint64(0xFFFFFFFFFFFFFFFF)
        longest = 0
        shortest = 0
        s = sequences[g]

        for n in range(N):
            # the discrepancy of every lane: C's coefficients past a lane's
            # length are zero, so summing to the longest is exact
            nonzero = False
            for w in range(words):
                discrepancy[w] = 0
            for i in range(min(n, longest) + 1):
                for w in range(words):
                    discrepancy[w] ^= C[i, w] & s[n - i, w]
            for w in range(words):
                if discrepancy[w]:
                    nonzero = True

            if nonzero:
                # the lanes whose length changes: a discrepancy, and 2L <= n
                changes = False
                for w in range(words):
                    mask = np.uint64(0)
                    bits = discrepancy[w]
                    for b in range(64):
                        if (bits >> np.uint64(b)) & np.uint64(1) and 2 * L[64 * w + b] <= n:
                            mask |= np.uint64(1) << np.uint64(b)
                    grows[w] = mask
                    if mask:
                        changes = True

                # deg C <= L and deg B' <= n + 1 - L in each lane
                top = min(n + 1, max(longest, n + 1 - shortest))
                for i in range(top + 1):
                    for w in range(words):
                        c = C[i, w]
                        b = shifted[offset + i, w]
                        C[i, w] = c ^ (discrepancy[w] & b)
                        # where the length changes, B becomes the old C
                        shifted[offset + i, w] = (c & grows[w]) | (b & ~grows[w])

                # the new lengths, and the range of them over the lanes
                if changes:
                    for w in range(words):
                        mask = grows[w]
                        for b in range(64):
                            if (mask >> np.uint64(b)) & np.uint64(1):
                                L[64 * w + b] = n + 1 - L[64 * w + b]
                    longest = 0
                    shortest = N + 1
                    for j in range(count):
                        longest = max(longest, L[j])
                        shortest = min(shortest, L[j])

            # B' is multiplied by x: its offset moves down one
            offset -= 1

    # each lane's coefficients, out of the blocks
    relations = np.zeros((rows, N + 1), np.uint8)
    for r in range(rows):
        g, lane = r // lanes, r % lanes
        w, b = lane // 64, np.uint64(lane % 64)
        for i in range(lengths[r] + 1):
            relations[r, i] = np.uint8((polynomials[g, i, w] >> b) & np.uint64(1))

    return lengths[:rows], relations


def _berlekamp_massey_rows(sequences: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Each row's `berlekamp_massey` result, the rows fitted together bit-sliced.

    :param sequences: One sequence per row, all of the same length.
    :type sequences: np.ndarray
    :return: `(L, connection polynomial)` for each row, as `berlekamp_massey` gives it.
    :rtype: list[tuple[int, np.ndarray]]
    """
    rows = sequences.shape[0]
    if rows == 0:
        return []

    lengths, relations = _sliced_bm(to_blocks(sequences, slice_words()), rows)
    return [(int(L), relations[r, :L + 1].copy()) for r, L in enumerate(lengths)]


def joint_relation(relations: list[tuple[int, np.ndarray]]) -> tuple[int, np.ndarray]:
    """The shortest linear relation that sequences with each of these relations all satisfy.

    In Berlekamp-Massey's convention a relation of length $`L`$ with
    connection polynomial $`C(x) = \\sum_i r_i x^i`$, $`r_0 = 1`$, says
    $`P(E)\\,s = 0`$ for the shift $`E`$, where
    $`P(x) = x^L C(1/x) = x^{L - \\deg C} C^*(x)`$ and $`C^*`$ is $`C`$
    reversed: the factor $`x^{L - \\deg C}`$ covers a sequence's pre-period.
    A sequence satisfying $`P`$ satisfies every multiple of it, so all of them
    satisfy the least common multiple of their $`P`$, the least such. Since no
    $`C^*`$ is divisible by $`x`$, and reversal carries the least common
    multiple of the $`C^*`$ to that of the $`C`$ at the same degree, it is
    $`x^{\\max_k (L_k - \\deg C_k)} \\operatorname{lcm}_k(C_k)^*`$: in this
    convention, the connection polynomial $`\\operatorname{lcm}_k C_k`$ with
    $`\\max_k (L_k - \\deg C_k)`$ more steps of length.

    When each relation is the minimal one of its sequence, as Berlekamp-Massey
    gives it on at least twice the sequence's linear complexity in terms, this
    is the minimal relation of the space the sequences span.

    :param relations: `(L, connection polynomial)` pairs, as `berlekamp_massey` returns them.
    :type relations: list[tuple[int, np.ndarray]]
    :return: The joint length and connection polynomial, in the same convention.
    :rtype: tuple[int, np.ndarray]
    """
    # the distinct polynomials C_k, and the largest L_k - deg C_k
    distinct = set()
    pre_period = 0
    for L, relation in relations:
        polynomial = _as_bits(np.asarray(relation, dtype=np.uint8)[:L + 1])
        pre_period = max(pre_period, L - (polynomial.bit_length() - 1))
        distinct.add(polynomial)

    lcm = 1
    for polynomial in distinct:
        # most sequences of a register share a polynomial, or divide the lcm so far
        if _gf2_mod(lcm, polynomial):
            lcm = _gf2_multiply(lcm, _gf2_divide(polynomial, _gf2_gcd(lcm, polynomial)))

    coefficients = [(lcm >> i) & 1 for i in range(lcm.bit_length())]
    joint = np.array(coefficients + [0] * pre_period, dtype=np.uint8)
    return len(joint) - 1, joint


# Polynomials over GF(2) as Python integers, coefficient i in bit i: addition
# is XOR and multiplication by x^k a shift by k, so the arithmetic joint_relation
# needs is a few lines, and costs no field object (galois.GF(2) took 0.66 s to
# build the first time).

def _as_bits(coefficients: np.ndarray) -> int:
    return int.from_bytes(np.packbits(coefficients, bitorder="little").tobytes(), "little")


def _gf2_mod(
    a: int,
    b: int
) -> int:
    degree = b.bit_length()
    while a.bit_length() >= degree:
        a ^= b << (a.bit_length() - degree)
    return a


def _gf2_divide(
    a: int,
    b: int
) -> int:
    """The quotient of a by b, for b dividing a."""
    quotient = 0
    degree = b.bit_length()

    while a.bit_length() >= degree:
        shift = a.bit_length() - degree
        quotient |= 1 << shift
        a ^= b << shift

    return quotient


def _gf2_gcd(
    a: int,
    b: int
) -> int:
    while b:
        a, b = b, _gf2_mod(a, b)
    return a


def _gf2_multiply(
    a: int,
    b: int
) -> int:
    product = 0
    while b:
        low = b & -b
        product ^= a << (low.bit_length() - 1)
        b ^= low
    return product
