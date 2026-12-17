"""Tests for the packed strategy: families' facts, their residues, and the period on the packed layout.

A family reports facts about blocks of its update (`Compilation.Facts`), and
`Packed.plan` compiles each fact beside a residue: for each bit, the sum over
GF(2) of the bit's ANF and the ANF its fact claims. Fact plus residue is the
bit's function by the uniqueness of the ANF, so the packed kernel must agree
with `eval` on every state whatever the facts claim; a wrong fact may only
make it slower. The period searches on the packed layout must give exactly
what the searches on bytes give.
"""
import pickle
import random

import numpy as np
import pytest

from FRLab.BooleanLogic import AND, VAR
from FRLab.BooleanLogic.ChainingGeneration.Templates import fast_template

from FRLab.Compilation import IR, Drivers, Runtime, compile_update
from FRLab.Compilation.Facts import (
    Fact,
    Increment,
    LinearFact,
    Product,
    PythonWords,
    Shift,
)
from FRLab.Compilation.Packed import PackedProgram

from FRLab.FeedbackFunctions import (
    CMPR,
    FCSR,
    MPR,
    CrossJoin,
    FeedbackFunction,
    Fibonacci,
    Galois,
    TFunction,
)
from FRLab.FeedbackRegister import FeedbackRegister


def make_family(name):
    # polynomials are written lowest coefficient first: x^5 + x^2 + 1 is
    # [1, 0, 1, 0, 0, 1]
    random.seed(0)
    np.random.seed(0)

    if name == "fibonacci":
        return Fibonacci(5, [1, 0, 1, 0, 0, 1])
    if name == "galois":
        return Galois(5, [1, 0, 1, 0, 0, 1])
    if name == "mpr":
        return MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1])
    if name == "tfunction":
        return TFunction(6)

    if name == "crossjoin":
        joined = CrossJoin(7, [1, 1, 0, 0, 0, 0, 0, 1])
        joined.generate_nonlinearity(max_ands=3, tap_density=0.5)
        return joined

    if name == "wide_mpr":
        # x^70 + x^9 + 1 is not primitive, but a product modulo any P of degree
        # 70 is still a product
        return MPR(70, [1] + [0] * 8 + [1] + [0] * 60 + [1], [1, 1, 0, 1] + [0] * 60 + [1, 0, 0, 0, 0, 1])
    if name == "wide_fibonacci":
        return Fibonacci(100, [1] + [0] * 36 + [1] + [0] * 62 + [1])

    # otherwise a chained CMPR:
    chained = CMPR([
        MPR(7, [1, 1, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0]),
        MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]),
        MPR(3, [1, 1, 0, 1], [1, 0, 1]),
    ])
    chained.generate_chaining(template=fast_template())
    return chained


FAMILIES = ["fibonacci", "galois", "mpr", "tfunction", "crossjoin", "cmpr", "wide_mpr", "wide_fibonacci"]


# ── Facts and their ANFs ─────────────────────────────────────────────────────

@pytest.mark.parametrize("fact", [
    Shift(0, 7, taps=0b1000101),
    Shift(0, 7, feedback=0b0010011),
    Shift(3, 9, taps=0b100000001, feedback=0b11),
    # U = 1 + x + x^4 modulo P = x^5 + x^2 + 1: reduced by folding
    Product(0, 5, 0b10011, 0b100101),
    # U = 1 + x + x^2 + x^3 + x^4 modulo the dense P = x^6 + x^5 + ... + 1: by columns
    Product(2, 6, 0b111111, 0b1111111),
    Increment(0, 6),
    Increment(4, 6, reversed=True),
], ids=repr)
def test_a_facts_anf_is_its_step(fact):
    # the ANF a fact claims must be the function its step computes: evaluate
    # both on every value of the block, the other state bits left at 0
    words = PythonWords(64)
    mask = (1 << fact.width) - 1
    anfs = fact.anf()

    for block in range(1 << fact.width):
        state = {fact.low + k: block >> k & 1 for k in range(fact.width)}
        stepped = fact.step(words.constant(block)).value & mask

        for k, anf in enumerate(anfs):
            # an ANF's value: the parity of the terms whose variables are all 1
            value = sum(all(state[v] for v in term) for term in anf) % 2
            assert value == stepped >> k & 1


def test_an_increment_counts_upward():
    words = PythonWords(64)
    counter = Increment(0, 4)
    assert [counter.step(words.constant(v)).value & 0xF for v in (0, 1, 7, 15)] == [1, 2, 8, 0]

    # reversed, bit 3 is the least significant digit: 0b0001 is 8, and 8 + 1 = 9
    # is 0b1001
    reversed_counter = Increment(0, 4, reversed=True)
    assert reversed_counter.step(words.constant(0b0001)).value & 0xF == 0b1001
    assert reversed_counter.step(words.constant(0b1111)).value & 0xF == 0


def test_a_product_rejects_a_modulus_of_the_wrong_degree():
    with pytest.raises(ValueError, match="degree"):
        Product(0, 5, 0b10, 0b1011)


# ── The kernel on the packed layout ──────────────────────────────────────────

@pytest.mark.parametrize("family", FAMILIES)
def test_the_packed_kernel_matches_eval(family):
    fn = make_family(family)
    packed = fn.compile().packed
    assert packed is not None

    rng = np.random.default_rng(1)
    for _ in range(100):
        state = rng.integers(0, 2, fn.size, dtype=np.uint8)
        expected = np.array([f.eval(state) for f in fn.fn_list], dtype=np.uint8)
        assert np.array_equal(packed.step(state), expected)


@pytest.mark.parametrize("family", ["fibonacci", "galois", "mpr", "tfunction", "wide_mpr", "wide_fibonacci"])
def test_a_family_without_chaining_is_its_facts_alone(family):
    fn = make_family(family)
    program = fn.compile().packed_program
    assert program.residue_bits == ()
    assert sum(fact.width for fact in program.facts) == fn.size


def test_a_cmprs_residue_is_its_chaining():
    fn = make_family("cmpr")
    program = fn.compile().packed_program
    assert set(program.residue_bits) == {bit for bit, terms in enumerate(fn.has_chaining) if terms}


def test_a_wrong_fact_costs_only_speed():
    # the MPR's update is a product, not a shift: the residue makes up the
    # difference
    fn = make_family("mpr")
    wrong = [Shift(0, fn.size, taps=0b10110)]
    compiled = compile_update(fn.fn_list, list, facts=wrong)
    assert compiled.packed_program.residue_bits

    rng = np.random.default_rng(2)
    for _ in range(50):
        state = rng.integers(0, 2, fn.size, dtype=np.uint8)
        assert np.array_equal(compiled.packed.step(state), compiled(state))


def test_a_family_outside_the_library_brings_its_own_fact():
    # a rotation toward bit 0 is linear, so its fact needs only a step
    class Rotate(LinearFact):
        def step(self, block):
            return (block >> 1) | (block << (self.width - 1))

    class Rotation(FeedbackFunction):
        def __init__(self, size):
            super().__init__([VAR((i + 1) % size) for i in range(size)])

        def compilation_facts(self):
            return [Rotate(0, self.size)]

    fn = Rotation(9)
    program = fn.compile().packed_program
    assert program.facts == (Rotate(0, 9),)
    assert program.residue_bits == ()

    state = np.array([1, 0, 1, 1, 0, 0, 1, 1, 0], dtype=np.uint8)
    assert np.array_equal(fn._compiled.packed.step(state), np.roll(state, -1))
    assert FeedbackRegister(state, fn).period() == (9, 0)


def test_a_fact_whose_step_is_not_its_anf_is_rejected():
    class Miscounted(Increment):
        # steps by 2 while its ANF says 1
        def step(self, block):
            return block + 2

    fn = TFunction(6)
    compiled = compile_update(fn.fn_list, list, facts=[Miscounted(0, 6)])

    # facts are planned when the packed form is first asked for
    with pytest.raises(ValueError, match="disagree"):
        _ = compiled.packed_program


def test_overlapping_facts_are_rejected():
    fn = make_family("galois")
    compiled = compile_update(fn.fn_list, list, facts=[Shift(0, 3), Shift(2, 3)])
    with pytest.raises(ValueError, match="overlaps"):
        _ = compiled.packed_program


def test_no_packed_form_without_facts_or_on_the_numba_backend():
    assert make_family("galois").compile(backend="numba").packed is None
    # an FCSR reports no facts
    assert FCSR(4, 13).compile().packed is None

    inverted = make_family("galois")
    inverted.invert()
    assert inverted.compile().packed is None


def test_every_word_operation_means_the_same_in_llvm_and_python():
    class Everything(Fact):
        def step(self, block):
            mixed = ((block + 0b1011) ^ (block << 3)) | (block >> 2)
            counted = (mixed & -block) - (block.parity() << 5)
            zeros = ((block ^ 0x3FF) & 0x3FF) | 1
            return counted ^ block.reverse(self.width) ^ zeros.highest_bit() ^ (7 - block)

    fact = Everything(0, 10)
    program = PackedProgram(10, (fact,), IR.Program((), (), 0), ())
    kernel = Runtime.PackedKernel(program)
    words = PythonWords(program.bits)

    for value in [0, 1, 2, 0x155, 0x2AA, 0x3FF, *random.Random(3).sample(range(1024), 40)]:
        state = np.array([value >> k & 1 for k in range(10)], dtype=np.uint8)
        expected = fact.step(words.constant(value)).value & 0x3FF
        assert np.array_equal(kernel.step(state), [expected >> k & 1 for k in range(10)])


def test_a_pickled_handle_keeps_its_packed_form():
    fn = make_family("cmpr")
    compiled = fn.compile()
    copy = pickle.loads(pickle.dumps(compiled))
    assert copy.packed_program == compiled.packed_program

    state = np.ones(fn.size, dtype=np.uint8)
    assert np.array_equal(copy.packed.step(state), compiled(state))


# ── The period on the packed layout ──────────────────────────────────────────

@pytest.mark.parametrize("safe", [True, False])
@pytest.mark.parametrize("family", ["fibonacci", "galois", "mpr", "tfunction", "crossjoin", "cmpr"])
def test_the_packed_period_is_the_period_on_bytes(family, safe):
    fn = make_family(family)
    compiled = fn.compile()

    for seed in range(4):
        state = np.random.default_rng(seed).integers(0, 2, fn.size, dtype=np.uint8)
        reg = FeedbackRegister(state, fn)
        on_packed = reg.period(safe=safe)
        assert compiled._packed is not None

        # the same search on the byte layout, which the other tests check
        # against eval
        search = Drivers.period_safe if safe else Drivers.period_unsafe
        assert on_packed == search(state, compiled._address, fn.size, 2**25 if safe else 2**26)


def test_the_packed_period_finds_a_preperiod():
    # a shift whose top bit is v0 AND v1 is not a bijection: states fall into
    # a cycle after a preperiod. The Fibonacci fact still describes the shift,
    # and the AND, which replaced the feedback, is the residue
    fn = Fibonacci(6, [1, 1, 0, 0, 0, 0, 1])
    fn[5] = AND(VAR(0), VAR(1))
    compiled = fn.compile()
    assert compiled.packed_program.residue_bits == (5,)

    for value in range(64):
        expected = FeedbackRegister(value, fn).period(compiled=False)
        assert FeedbackRegister(value, fn).period() == expected
        assert expected[1] > 0 or value in (0, 63)


def test_the_packed_period_gives_up_at_the_limit():
    fn = make_family("tfunction")
    fn.compile()
    reg = FeedbackRegister(0, fn)

    # a 6-bit counter has period 64
    assert reg.period() == (64, 0)
    assert reg.period(limit=63) is None
    assert reg.period(safe=False, limit=63) is None
    assert reg.period(safe=False, limit=64) == (64, 0)
