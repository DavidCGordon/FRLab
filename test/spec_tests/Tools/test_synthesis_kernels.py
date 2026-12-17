"""Register synthesis on packed words, compiled searches and exact residuals.

The fits of `Tools/RegisterSynthesis` hold a sequence 64 bits to a word
(`berlekamp_massey` and its bijective search), run their searches compiled
(`BM_NL`) or carry the 2-adic discrepancy from term to term (`BM_FCSR`). These
tests state what each fit returns, independently of how it is computed: against
a search over every candidate on short sequences, at lengths on both sides of
a word, and for each prefix a streaming fit reports; and, at the sizes the fits
are used at, that their output convolves the sequence to zero and builds a
register that reproduces it. What the polynomial's coefficients mean is in
`test_berlekamp_massey.py`.
"""
import itertools
import math
import random

import galois
import numpy as np
import pytest

from FRLab.BooleanLogic.ChainingGeneration.Templates import arman_template

from FRLab.FeedbackFunctions import CMPR, FCSR, MPR, Fibonacci, Galois
from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Tools.RegisterSynthesis.fcsrSynthesis import BM_FCSR, FCSR_size, fcsr_eval
from FRLab.Tools.RegisterSynthesis.lfsrSynthesis import (
    _berlekamp_massey_rows,
    berlekamp_massey,
    berlekamp_massey_iterator,
)
from FRLab.Tools.RegisterSynthesis.nlfsrSynthesis import BM_NL, BM_NL_iterator

# ── Berlekamp-Massey ─────────────────────────────────────────────────────────

def test_the_fit_is_the_shortest_recurrence_of_every_short_sequence():
    # A relation of length L with taps c_1 .. c_L generates s when
    # s[n] = c_1 s[n-1] + ... + c_L s[n-L] for every n >= L. The linear
    # complexity is the least L that has such taps; the polynomial returned,
    # C = 1 + c_1 x + ... + c_L x^L, is one of them.
    for length in range(1, 9):
        for sequence in itertools.product((0, 1), repeat=length):
            # the least L, by trying every set of taps
            shortest = None
            for L in range(length + 1):
                for taps in itertools.product((0, 1), repeat=L):
                    if all(
                        sequence[n] == sum(taps[i] & sequence[n - 1 - i] for i in range(L)) % 2
                        for n in range(L, length)
                    ):
                        shortest = L
                        break
                if shortest is not None:
                    break

            L, polynomial = berlekamp_massey(list(sequence))
            assert L == shortest
            assert len(polynomial) == L + 1
            assert polynomial[0] == 1
            for n in range(L, length):
                assert sum(int(polynomial[i]) & sequence[n - i] for i in range(L + 1)) % 2 == 0


@pytest.mark.parametrize("L", [1, 2, 31, 63, 64, 65, 127, 128, 129, 200])
def test_an_impulse_response_gives_back_its_taps(L):
    # The sequence 0, ..., 0, 1 (L - 1 zeros) continued by
    # s[n] = c_1 s[n-1] + ... + c_L s[n-L] has linear complexity exactly L: a
    # shorter relation would have to produce the 1 from zeros. With at least
    # 2L terms the relation of length L is unique, so the fit is the taps.
    # L = 63, 64, 65 and 127, 128, 129 put the top coefficient on each side of
    # a word of the packed polynomial.
    random.seed(L)
    taps = [random.randint(0, 1) for _ in range(L)]

    sequence = [0] * (L - 1) + [1]
    while len(sequence) < 2 * L + 70:
        n = len(sequence)
        sequence.append(sum(taps[i] & sequence[n - 1 - i] for i in range(L)) % 2)

    fitted, polynomial = berlekamp_massey(sequence)
    assert fitted == L
    assert polynomial.tolist() == [1, *taps]


@pytest.mark.parametrize("length", [1, 2, 63, 64, 65, 300])
def test_zeros_then_a_one_has_full_complexity(length):
    # No relation shorter than the sequence produces its last term from the
    # zeros before it. Massey's update from C = 1 at the first discrepancy,
    # at step n, is C + x^(n+1): all L + 1 coefficients are returned.
    L, polynomial = berlekamp_massey([0] * (length - 1) + [1])
    assert L == length
    assert polynomial.tolist() == [1] + [0] * (length - 1) + [1]


def test_bits_are_read_alike_from_every_container():
    random.seed(3)
    bits = [random.randint(0, 1) for _ in range(500)]
    L, polynomial = berlekamp_massey(bits)

    # the last is a view of every other entry of an array, so not contiguous
    for sequence in (
        tuple(bits), np.array(bits, np.uint8), np.array(bits, np.int64),
        np.array(bits, bool), np.repeat(np.array(bits, np.uint8), 2)[::2]
    ):
        other_L, other = berlekamp_massey(sequence)
        assert other_L == L
        assert other.tolist() == polynomial.tolist()


def test_the_iterator_reports_the_fit_of_each_prefix():
    # 2,500 bits is past the 1,024 the iterator's arrays start with, so the
    # packed sequence is moved twice; the zeros in front put the first
    # discrepancy, where C becomes 1 + x^(n+1), in the middle of a chunk.
    random.seed(4)
    for sequence, rate in (
        ([random.randint(0, 1) for _ in range(2500)], 300),
        ([0] * 70 + [random.randint(0, 1) for _ in range(200)], 64),
        ([1, 0, 1, 1, 0, 0, 1], 1)
    ):
        yields = list(berlekamp_massey_iterator(iter(sequence), yield_rate=rate))

        for step, (L, polynomial) in enumerate(yields):
            read = min(len(sequence), (step + 1) * rate)
            expected_L, expected = berlekamp_massey(sequence[:read])
            assert L == expected_L
            assert polynomial.tolist() == expected.tolist()
        assert (len(yields) - 1) * rate <= len(sequence)


def test_the_bijective_fit_is_the_shortest_on_every_short_sequence():
    # A bijective fit of length m is taps b_0 .. b_(m-2) with
    # s[t+m] = s[t] + b_0 s[t+1] + ... + b_(m-2) s[t+m-1] for every t; the
    # polynomial has 1 at 0 and at m, and b_j at m - 1 - j.
    for length in range(2, 10):
        for sequence in itertools.product((0, 1), repeat=length):
            # the least m, by trying every set of taps
            shortest = None
            for m in range(1, length):
                for taps in itertools.product((0, 1), repeat=m - 1):
                    if all(
                        sequence[t + m]
                        == (sequence[t] + sum(taps[j] & sequence[t + 1 + j] for j in range(m - 1))) % 2
                        for t in range(length - m)
                    ):
                        shortest = m
                        break
                if shortest is not None:
                    break

            # at m = length - 1 there is one equation, in m - 1 unknowns with
            # the target on its own side: it has a solution unless m = 1
            if shortest is None:
                with pytest.raises(ValueError, match="No bijective LFSR"):
                    berlekamp_massey(list(sequence), bijective=True)
                continue

            m, polynomial = berlekamp_massey(list(sequence), bijective=True)
            assert m == shortest
            assert len(polynomial) == m + 1
            assert polynomial[0] == 1
            assert polynomial[m] == 1
            for t in range(length - m):
                fed = sequence[t] + sum(
                    int(polynomial[m - 1 - j]) & sequence[t + 1 + j] for j in range(m - 1)
                )
                assert sequence[t + m] == fed % 2


@pytest.mark.parametrize("size", [63, 64, 65, 66, 130])
def test_the_bijective_fit_finds_a_register_wider_than_a_word(size):
    # s[t+size] = s[t] + (taps on s[t+1 .. t+size-1]) from the impulse
    # 0, ..., 0, 1: a bijective register of length `size`, and no shorter
    # relation of any kind generates its output (as for the impulse response
    # above). Its equations have size - 1 coefficients and a target, 63 to
    # 130 bits: one word, exactly one word and more than one.
    random.seed(size)
    taps = [random.randint(0, 1) for _ in range(size - 1)]

    sequence = [0] * (size - 1) + [1]
    while len(sequence) < 3 * size:
        t = len(sequence) - size
        sequence.append((sequence[t] + sum(taps[j] & sequence[t + 1 + j] for j in range(size - 1))) % 2)

    m, polynomial = berlekamp_massey(sequence, bijective=True)
    assert m == size
    assert [int(polynomial[size - 1 - j]) for j in range(size - 1)] == taps


# ── nonlinear synthesis ──────────────────────────────────────────────────────

def test_the_nonlinear_feedback_gives_every_next_bit():
    # f(seq[t], ..., seq[t+m-1]) = seq[t+m] on every frame of the sequence
    random.seed(6)

    # the output of a 7-bit register whose feedback is a random table
    table = [random.randint(0, 1) for _ in range(1 << 7)]
    state = 0b1011001
    nonlinear = []
    for _ in range(400):
        nonlinear.append(state & 1)
        state = (state >> 1) | (table[state] << 6)

    for sequence in ([random.randint(0, 1) for _ in range(300)], nonlinear, [0] * 40 + [1] * 3, [1]):
        for bijective in (False, True):
            if bijective and len(sequence) < 2:
                continue

            m, feedback = BM_NL(sequence, bijective=bijective)
            for t in range(len(sequence) - m):
                assert feedback.eval(sequence[t:t + m]) == sequence[t + m]


def test_the_nonlinear_iterator_reports_the_fit_of_each_prefix():
    # A yield at bit n comes before the search reads that bit, so it is the
    # fit of the n bits before it. 2,500 bits is past the 1,024 the
    # iterator's arrays start with.
    random.seed(7)
    sequence = [random.randint(0, 1) for _ in range(2500)]
    yields = list(BM_NL_iterator(iter(sequence), yield_rate=600))
    assert len(yields) == 6

    for step, (m, feedback) in enumerate(yields[1:], start=1):
        read = min(len(sequence), step * 600)
        expected_m, expected = BM_NL(sequence[:read])
        assert m == expected_m
        assert str(feedback) == str(expected)

    # before any bit is read there is no frame, and the guess is the first bit
    assert yields[0][0] == 0


# ── 2-adic synthesis ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("length", [1, 2, 63, 64, 65, 200, 3000])
def test_the_fraction_fitted_expands_to_the_sequence(length):
    # BM_FCSR returns p/q, q odd and positive, whose 2-adic expansion begins
    # with the sequence. 3,000 random bits give a numerator and denominator of
    # about 1,500 bits each.
    random.seed(length)
    sequence = [random.randint(0, 1) for _ in range(length)]
    size, p, q = BM_FCSR(sequence)

    assert q > 0
    assert q % 2 == 1
    assert list(fcsr_eval(p, q, length)) == sequence
    assert size == FCSR_size(p, q)


def test_a_fraction_is_recovered_from_its_expansion():
    # p/q in lowest terms, q odd: with enough terms the best rational
    # approximation is the fraction itself (2-adic complexity about 40 bits,
    # 2,000 terms given).
    p, q = -0x5A17C3D29F, 0xB3C5D7E9F1
    sequence = list(fcsr_eval(p, q, 2000))
    assert BM_FCSR(sequence)[1:] == (p, q)
    assert BM_FCSR(np.array(sequence, np.uint8))[1:] == (p, q)


def test_the_size_of_a_register_is_exact_for_numerators_past_a_float():
    # For p <= 0 the size is max(1 + ceil(log2(|p|/3 + 1)), ceil(log2(q))),
    # and ceil(log2(|p|/3 + 1)) is the least s with 3 * 2^s >= |p| + 3.
    # |p| / 3 near 2^1500 is past the largest float.
    assert FCSR_size(-9, 3) == 3
    assert FCSR_size(-(3 * 2**1500 - 3), 3) == 1501
    assert FCSR_size(-(3 * 2**1500 - 2), 3) == 1502
    assert FCSR_size(-(2**3000), 3) == 1 + 2999


# ── At scale ─────────────────────────────────────────────────────────────────
#
# The tests above pin each fit down exactly on short sequences. These run the
# fits at the sizes they are used at, tens of thousands of bits and
# complexities of thousands, where a fault in the word arithmetic far from the
# start of the arrays would show and a small case could not. Each checks what
# the output is for: that the polynomial convolves the sequence to zero, and
# that the register built from a fit reproduces the sequence.

def test_long_linear_fits_agree_with_the_bit_sliced_fit_and_convolve_to_zero():
    # Two implementations of Berlekamp-Massey that share no code: the fit on
    # packed words, and the bit-sliced fit of several sequences at once
    # (`_berlekamp_massey_rows`), here given one row. Both must return the same
    # complexity and polynomial, and the polynomial C must annihilate the
    # sequence: sum_i C[i] s[n - i] = 0 for every n from L on, which is the
    # convolution C * s vanishing at those n (the dual convention of
    # docs/theory/conventions/Polynomial Conventions.md).
    random.seed(30)
    np.random.seed(30)
    cmpr = CMPR([
        MPR(size, [int(c) for c in galois.primitive_poly(2, size).coeffs[::-1]]) for size in (13, 7, 5, 3)
    ])
    cmpr.generate_chaining(template=arman_template(max_and=2))
    cmpr.compile()
    cmpr_bit_0 = [int(r[0]) for r in FeedbackRegister((1 << cmpr.size) - 1, cmpr).run(150_000)]

    lfsr = Fibonacci(23, [int(c) for c in galois.primitive_poly(2, 23).coeffs[::-1]])
    lfsr.compile()
    m_sequence = [int(r[0]) for r in FeedbackRegister(1, lfsr).run(300_000)]

    # s[n] = c_1 s[n-1] + ... + c_4097 s[n-4097], from 4,096 zeros and a one
    taps = np.array([random.randint(0, 1) for _ in range(4097)], np.int64)
    impulse = np.zeros(9_000, np.int64)
    impulse[4096] = 1
    for n in range(4097, 9_000):
        impulse[n] = np.dot(taps, impulse[n - 1::-1][:4097]) % 2
    impulse = impulse.tolist()

    # name: (sequence, its complexity if known, whether to compare with the
    # bit-sliced fit, which on one row costs a block of vector words per
    # coefficient and so is left out where the complexity is 70,000)
    sources = {
        "random": ([random.randint(0, 1) for _ in range(20_000)], None, True),
        # its complexity is within a few of the 70,782 upper() gives for the bit
        "cmpr_28": (cmpr_bit_0, None, False),
        "cmpr_28_prefix": (cmpr_bit_0[:12_000], None, True),
        "m_sequence_23": (m_sequence, 23, True),
        # an impulse response of length 4097: complexity exactly 4097
        "impulse_4097": (impulse, 4097, True),
    }

    # an impulse response gives back its own taps (C = 1 + c_1 x + ... )
    assert berlekamp_massey(impulse)[1].tolist() == [1, *taps.tolist()]

    for name, (sequence, expected, compare) in sources.items():
        L, polynomial = berlekamp_massey(sequence)
        if compare:
            (sliced_L, sliced), = _berlekamp_massey_rows(np.array([sequence], np.uint8))
            assert L == sliced_L, name
            assert polynomial.tolist() == sliced[:L + 1].tolist(), name
        if expected is not None:
            assert L == expected, name
        assert 2 * L <= len(sequence), name

        # The convolution through the FFT: its entries are integers at most
        # L + 1 (about 70,000), which float64 holds exactly, and the FFT's
        # rounding error is far below 1/2 at these lengths, so rounding
        # recovers them.
        size = 1 << (len(sequence) + L).bit_length()
        product = np.fft.irfft(
            np.fft.rfft(polynomial.astype(np.float64), size)
            * np.fft.rfft(np.array(sequence, np.float64), size),
            size
        )
        convolution = np.rint(product[:len(sequence)]).astype(np.int64) % 2
        assert not convolution[L:].any(), name


@pytest.mark.slow
def test_registers_built_from_long_fits_reproduce_the_sequence():
    # Fibonacci.from_seq and Galois.from_seq build a register from the fit;
    # run from the state they return, it must give the sequence back, bit for
    # bit. 6,000 random bits have complexity 3,000 or 3,001, so the register
    # spans 47 words of the packed polynomial; the CMPR output has complexity
    # about 1,000; and zeros then a one has complexity equal to its length, the
    # case where the fit returns all L + 1 coefficients.
    random.seed(31)
    np.random.seed(31)
    cmpr = CMPR([
        MPR(size, [int(c) for c in galois.primitive_poly(2, size).coeffs[::-1]]) for size in (11, 7, 5)
    ])
    cmpr.generate_chaining(template=arman_template(max_and=2))
    cmpr.compile()

    sequences = {
        "random": [random.randint(0, 1) for _ in range(6_000)],
        "cmpr_23": [int(r[0]) for r in FeedbackRegister((1 << cmpr.size) - 1, cmpr).run(4_000)],
        "zeros_then_a_one": [0] * 299 + [1],
    }

    for name, sequence in sequences.items():
        for family in (Fibonacci, Galois):
            state, register = family.from_seq(sequence)
            register.compile()
            produced = [int(r[0]) for r in FeedbackRegister(state, register).run(len(sequence))]
            assert produced == sequence, (name, family.__name__)


@pytest.mark.slow
@pytest.mark.parametrize("size", [300, 700])
def test_a_long_bijective_fit_builds_a_register_that_runs_both_ways(size):
    # A bijective register of `size` bits driven from the impulse 0, ..., 0, 1
    # has an output no shorter relation generates, so the bijective fit is that
    # register (as in test_the_bijective_fit_finds_a_register_wider_than_a_word).
    # Built with Fibonacci.from_seq, it reproduces the sequence; inverted, it
    # runs the sequence backwards, which only a bijection can.
    random.seed(size)
    taps = [random.randint(0, 1) for _ in range(size - 1)]

    sequence = [0] * (size - 1) + [1]
    while len(sequence) < 3 * size:
        t = len(sequence) - size
        sequence.append((sequence[t] + sum(taps[j] & sequence[t + 1 + j] for j in range(size - 1))) % 2)

    state, register = Fibonacci.from_seq(sequence, bijective=True)
    assert len(state) == size
    register.compile()
    produced = [int(r[0]) for r in FeedbackRegister(state, register).run(len(sequence))]
    assert produced == sequence

    # the state at time T is the window sequence[T : T + size]
    T = len(sequence) - size
    register.invert()
    register.compile()
    backwards = [int(r[0]) for r in FeedbackRegister(sequence[T:], register).run(T + 1)]
    assert backwards == sequence[T::-1]


def test_the_bijective_fit_of_an_m_sequence_is_its_lfsr():
    # An m-sequence is purely periodic and its minimal polynomial has a
    # nonzero constant term, so the shortest relation is already bijective:
    # both fits return the degree-23 primitive polynomial, from 200,000 bits.
    lfsr = Fibonacci(23, [int(c) for c in galois.primitive_poly(2, 23).coeffs[::-1]])
    lfsr.compile()
    sequence = [int(r[0]) for r in FeedbackRegister(1, lfsr).run(200_000)]

    plain = berlekamp_massey(sequence)
    bijective = berlekamp_massey(sequence, bijective=True)
    assert plain[0] == bijective[0] == 23
    assert plain[1].tolist() == bijective[1].tolist()


def test_the_streaming_fit_of_a_long_sequence_is_the_fit_of_each_prefix():
    random.seed(32)
    np.random.seed(32)
    cmpr = CMPR([
        MPR(size, [int(c) for c in galois.primitive_poly(2, size).coeffs[::-1]]) for size in (11, 7, 5)
    ])
    cmpr.generate_chaining(template=arman_template(max_and=2))
    cmpr.compile()

    # the CMPR's output, then random bits, so that the complexity grows again
    # after it has settled; 120,000 bits make the iterator's arrays double 7
    # times
    sequence = [int(r[0]) for r in FeedbackRegister((1 << cmpr.size) - 1, cmpr).run(100_000)]
    sequence += [random.randint(0, 1) for _ in range(20_000)]
    yields = list(berlekamp_massey_iterator(iter(sequence), yield_rate=9_999))

    for step, (L, polynomial) in enumerate(yields):
        read = min(len(sequence), (step + 1) * 9_999)
        expected_L, expected = berlekamp_massey(sequence[:read])
        assert L == expected_L
        assert polynomial.tolist() == expected.tolist()
    assert yields[-1][0] > 9_000


@pytest.mark.slow
def test_registers_built_from_long_nonlinear_fits_reproduce_the_sequence():
    # 3,000 random bits: the default fit and the bijective one, each built
    # into a Fibonacci register with from_seq(nonlinear=True), compiled and run
    # from the state it returns.
    random.seed(33)
    sequence = [random.randint(0, 1) for _ in range(3_000)]

    for bijective in (False, True):
        state, register = Fibonacci.from_seq(sequence, nonlinear=True, bijective=bijective)
        register.compile()
        produced = [int(r[0]) for r in FeedbackRegister(state, register).run(len(sequence))]
        assert produced == sequence, bijective

    # The bijective fit (23 bits wide), inverted, runs the sequence backwards,
    # which only a bijection can: started from the last window, bit 0 reads
    # s[T], s[T-1], ..., s[0].
    state, register = Fibonacci.from_seq(sequence, nonlinear=True, bijective=True)
    assert register.size > 20
    T = len(sequence) - len(state)
    forward_nodes = register.fn_list[-1].num_nodes()

    register.invert()
    # Its feedback is s[0] XOR B(s[1..m-1]) with B a XOR of minterms, so the
    # inverse s'[m-1] XOR B(s'[0..m-2]) is built on the same gates, plus a XOR
    # and a variable. The ANF of B would have up to 2^(m-1) monomials.
    assert register.fn_list[0].num_nodes() <= forward_nodes + 2

    register.compile()
    backwards = [int(r[0]) for r in FeedbackRegister(sequence[T:], register).run(T + 1)]
    assert backwards == sequence[T::-1]


def test_the_long_bijective_nonlinear_fit_is_the_least_consistent_length():
    # The bijective nonlinear fit is the least m at which the target
    # s[t + m] + s[t] is a function of the window s[t + 1 .. t + m - 1]: no two
    # positions share a window and differ in target. Checked directly, with a
    # dictionary of windows, on 20,000 random bits (m about 28).
    random.seed(34)
    sequence = [random.randint(0, 1) for _ in range(20_000)]

    m = 1
    while True:
        targets = {}
        consistent = True
        for t in range(len(sequence) - m):
            window = tuple(sequence[t + 1:t + m])
            d = sequence[t + m] ^ sequence[t]
            if window in targets and targets[window] != d:
                consistent = False
                break
            targets[window] = d

        if consistent:
            break
        m += 1

    assert BM_NL(sequence, bijective=True)[0] == m


def test_the_nonlinear_streaming_fit_of_a_long_sequence_is_the_fit_of_each_prefix():
    random.seed(35)
    sequence = [random.randint(0, 1) for _ in range(5_000)]
    yields = list(BM_NL_iterator(iter(sequence), yield_rate=1_300))

    # a yield at bit n is the fit of the n bits before it; the last, of all
    for step, (m, feedback) in enumerate(yields[1:], start=1):
        read = min(len(sequence), step * 1_300)
        expected_m, expected = BM_NL(sequence[:read])
        assert m == expected_m
        assert str(feedback) == str(expected)


def test_long_2_adic_fits_expand_to_the_sequence_and_recover_a_large_fraction():
    # 20,000 random bits: the fraction fitted, about 10,000 bits over 10,000
    # bits, expands to them (`fcsr_eval` computes the expansion directly).
    random.seed(36)
    sequence = [random.randint(0, 1) for _ in range(20_000)]
    size, p, q = BM_FCSR(sequence)

    assert q > 0
    assert q % 2 == 1
    assert list(fcsr_eval(p, q, len(sequence))) == sequence
    assert size == FCSR_size(p, q)

    # A fraction of 1,000-bit numerator and denominator, in lowest terms, is
    # the best approximation of its own expansion once there are a few more
    # than 2 * 1,000 terms.
    q = random.getrandbits(1000) | (1 << 999) | 1
    p = -random.getrandbits(999)
    divisor = math.gcd(p, q)
    p, q = p // divisor, q // divisor

    assert BM_FCSR(list(fcsr_eval(p, q, 4_000)))[1:] == (p, q)


@pytest.mark.parametrize("bits", [8, 52, 53, 54, 63, 64, 65, 128, pytest.param(400, marks=pytest.mark.slow)])
def test_an_fcsr_built_from_a_fit_reproduces_the_sequence(bits):
    # FCSR.from_seq builds the register of the fraction BM_FCSR returns, and
    # the state of that fraction (FCSR.state_from_frac); run from it, the
    # register's output is the sequence. The fraction's denominator has
    # `bits` bits: from about 53 on its numerator split and the register's
    # size are past what a float holds exactly, and from 64 past a machine
    # word. A positive numerator, whose expansion terminates, takes the other
    # branch of state_from_frac.
    random.seed(bits)
    q = random.getrandbits(bits) | (1 << (bits - 1)) | 1

    for p in (-random.getrandbits(bits - 1), random.getrandbits(bits - 2)):
        sequence = list(fcsr_eval(p, q, 4 * bits + 40))
        state, register = FCSR.from_seq(sequence)
        produced = [int(r[0]) for r in FeedbackRegister(state, register).run(len(sequence), compiled=False)]
        assert produced == sequence, p
