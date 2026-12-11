import numpy as np
from numba import njit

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
    seq = [int(b) for b in seq]

    for m in range(1, len(seq)):
        rows = [[seq[t + 1 + j] for j in range(m - 1)] for t in range(len(seq) - m)]
        targets = [seq[t + m] ^ seq[t] for t in range(len(seq) - m)]

        # Gaussian elimination over GF(2) on [rows | targets]
        width = m - 1
        augmented = [row[:] + [targets[i]] for i, row in enumerate(rows)]
        pivots, pivot_row = [], 0
        for col in range(width):
            candidate = next(
                (i for i in range(pivot_row, len(augmented)) if augmented[i][col]), None
            )
            if candidate is None:
                continue
            augmented[pivot_row], augmented[candidate] = \
                augmented[candidate], augmented[pivot_row]
            for i in range(len(augmented)):
                if i != pivot_row and augmented[i][col]:
                    augmented[i] = [x ^ y for x, y in zip(augmented[i], augmented[pivot_row])]
            pivots.append(col)
            pivot_row += 1

        # inconsistent iff some row reads 0 ... 0 | 1
        if any(all(v == 0 for v in row[:width]) and row[width] for row in augmented):
            continue

        taps = [0] * width
        for r, col in enumerate(pivots):
            taps[col] = augmented[r][width]

        # Coefficient convention: _from_poly taps bit (size - idx) for each
        # nonzero P[idx] with idx >= 1, and drops the lowest-index entry, which
        # is why P[0] is set. Bit 0 needs idx = m; window position j is state
        # bit j+1, hence idx = m-1-j.
        polynomial = np.zeros(m + 1, dtype='uint8')
        polynomial[0] = 1
        polynomial[m] = 1
        for j, bit in enumerate(taps):
            if bit:
                polynomial[m - 1 - j] = 1

        return m, polynomial

    raise ValueError(
        f"No bijective LFSR of length below {len(seq)} generates this sequence."
    )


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

    N = len(seq)
    if type(seq) != np.ndarray:
        seq = np.asarray(seq, dtype='uint8')
    return _berlekamp_massey(N,seq)

@njit
def _berlekamp_massey(N,seq):
    # N = total number of bits to process
    # current connection polynomial guess
    curr_guess = np.zeros(N, dtype='uint8')
    curr_guess[0] = 1
    # prev. connection polynomial guess
    prev_guess = np.zeros(N, dtype='uint8')
    prev_guess[0] = 1

    # L = current linear complexity
    L = 0
    # m = index of last change
    m = -1

    #n = index of bit we are correcting.
    for n in range(N):

        # calculate discrepancy from LFSR frame
        d = 0
        for i in range(L+1):
            d ^= (curr_guess[i] & seq[n-i])

        #handle discrepancy (if needed)
        if d != 0:

            #store copy of current guess
            temp = curr_guess.copy()

            #curr_guess = curr_guess - (x**(n-m) * prev_guess)
            shift = n-m
            for i in range(shift, N):
                curr_guess[i] ^= prev_guess[i - shift]

            #if 2L <= n, then the polynomial is unique
            #it's safe to update the linear complexity.
            if 2*L <= n:
                L = n + 1 - L
                prev_guess = temp
                m = n

    #return the linear complexity and connection polynomial
    return (L, curr_guess[:L+1])

@njit
def _bm_iterator_core(
    start_idx,yield_rate,
    arr,curr_guess,prev_guess,
    linear_complexity,last_update):

    # if it's time to resize (powers of 2)
    for n in range(start_idx, start_idx + yield_rate):

        #calculate discrepancy from LFSR frame
        discrepancy = 0
        for i in range(linear_complexity + 1):
            discrepancy ^= (curr_guess[i] & arr[n-i])

        #handle discrepancy (if needed)
        if discrepancy:

            #store copy of current guess
            temp = curr_guess.copy()

            #update current guess
            shift = n-last_update
            for i in range (shift, n+1):
                curr_guess[i] ^= prev_guess[i - shift]

            #update LC
            if 2 * linear_complexity <= n:
                linear_complexity = (n + 1) - linear_complexity
                prev_guess = temp
                last_update = n
    return arr, curr_guess, prev_guess, linear_complexity, last_update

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

    arr_size = 2**10
    arr = np.zeros(arr_size, dtype='uint8')

    curr_guess = np.zeros(arr_size, dtype='uint8')
    curr_guess[0] = 1

    prev_guess = np.zeros(arr_size, dtype='uint8')
    prev_guess[0] = 1

    linear_complexity = 0
    last_update = -1

    NotEnded = True
    start_idx = 0

    while NotEnded:
        # if it's time to resize (powers of 2)
        while start_idx + yield_rate >= arr_size:
            new_arr = np.zeros(arr_size * 2, dtype='uint8')
            new_arr[:arr_size] = arr
            arr = new_arr

            new_curr_guess = np.zeros(arr_size * 2, dtype='uint8')
            new_curr_guess[:arr_size] = curr_guess
            curr_guess = new_curr_guess

            new_prev_guess = np.zeros(arr_size * 2, dtype='uint8')
            new_prev_guess[:arr_size] = prev_guess
            prev_guess = new_prev_guess

            arr_size *= 2

        # grow arr:
        new_chunk = [x for _,x in zip(range(yield_rate), seq)]
        arr[start_idx : start_idx+len(new_chunk)] = new_chunk
        if len(new_chunk) < yield_rate:
            NotEnded = False


        # update variables with JIT code
        arr,curr_guess,prev_guess,linear_complexity,last_update \
            = _bm_iterator_core(
                start_idx, len(new_chunk),
                arr,curr_guess,prev_guess,
                linear_complexity,last_update
            )

        # update the index and yield
        start_idx += yield_rate
        yield(linear_complexity, curr_guess[:linear_complexity + 1])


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


def _gf2_mod(a: int, b: int) -> int:
    degree = b.bit_length()
    while a.bit_length() >= degree:
        a ^= b << (a.bit_length() - degree)
    return a


def _gf2_divide(a: int, b: int) -> int:
    """The quotient of a by b, for b dividing a."""
    quotient = 0
    degree = b.bit_length()
    while a.bit_length() >= degree:
        shift = a.bit_length() - degree
        quotient |= 1 << shift
        a ^= b << shift
    return quotient


def _gf2_gcd(a: int, b: int) -> int:
    while b:
        a, b = b, _gf2_mod(a, b)
    return a


def _gf2_multiply(a: int, b: int) -> int:
    product = 0
    while b:
        low = b & -b
        product ^= a << (low.bit_length() - 1)
        b ^= low
    return product
