"""Tests for BooleanANF: algebraic structure, identity elements, and round-trip conversion.

BooleanANF represents functions in Algebraic Normal Form, read as a frozenset
of frozensets (monomials) and held as bitsets.  Because ANF is a canonical form, equality of
BooleanANF objects implies functional equivalence.  The tests here check
that the algebraic ring laws hold and that conversion to/from BooleanFunction
preserves semantics.

The final section checks the stronger statement behind that canonicity: the
ANF is the image of the truth table under the Mobius (Reed-Muller) transform
on the subset lattice, with the coefficient of monomial S equal to the XOR of
f over every subset of S.  Those tests compute the transform independently
and compare term for term.
"""
import pickle
import random
from itertools import product as iter_product

import pytest

from FRLab.BooleanLogic import AND, CONST, NOT, OR, VAR, XOR, BooleanFunction
from FRLab.BooleanLogic.BooleanANF import BooleanANF

# ── Fixtures ──────────────────────────────────────────────────────────────────

# x0 XOR x1*x2  (degree 2, 3 variables)
_FN = XOR(VAR(0), AND(VAR(1), VAR(2)))
_A = BooleanANF.from_BooleanFunction(_FN)         # x0 + x1*x2

_B = BooleanANF.from_BooleanFunction(VAR(0))       # x0
_C = BooleanANF.from_BooleanFunction(AND(VAR(1), VAR(2)))  # x1*x2

_ZERO = BooleanANF()                               # additive identity
_ONE  = BooleanANF([True])                         # multiplicative identity


# ── Identity elements ─────────────────────────────────────────────────────────

def test_xor_zero_is_identity():
    """XOR with the empty ANF (zero) leaves a function unchanged."""
    assert (_A ^ _ZERO) == _A

def test_and_one_is_identity():
    """AND with logical-1 ANF leaves a function unchanged."""
    assert (_A & _ONE) == _A

def test_and_zero_is_absorbing():
    """AND with the empty ANF (zero) produces the empty ANF."""
    assert (_A & _ZERO) == _ZERO


# ── Self-cancellation (GF(2) property) ───────────────────────────────────────

def test_xor_with_itself_is_zero():
    """In GF(2), a XOR a = 0."""
    assert (_A ^ _A) == _ZERO

def test_xor_with_itself_is_zero_for_single_var():
    """Self-XOR is zero for a single-variable ANF."""
    assert (_B ^ _B) == _ZERO


# ── Commutativity ─────────────────────────────────────────────────────────────

def test_xor_is_commutative():
    """XOR is commutative: a XOR b == b XOR a."""
    assert (_B ^ _C) == (_C ^ _B)

def test_and_is_commutative():
    """AND is commutative: a AND b == b AND a."""
    assert (_B & _C) == (_C & _B)


# ── Associativity ─────────────────────────────────────────────────────────────

def test_xor_is_associative():
    """XOR is associative: (a XOR b) XOR c == a XOR (b XOR c)."""
    d = BooleanANF.from_BooleanFunction(CONST(1))
    assert ((_A ^ _B) ^ d) == (_A ^ (_B ^ d))

def test_and_is_associative():
    """AND is associative: (a AND b) AND c == a AND (b AND c)."""
    x0 = BooleanANF.from_BooleanFunction(VAR(0))
    x1 = BooleanANF.from_BooleanFunction(VAR(1))
    x2 = BooleanANF.from_BooleanFunction(VAR(2))
    assert ((x0 & x1) & x2) == (x0 & (x1 & x2))


# ── Distributivity ───────────────────────────────────────────────────────────

def test_and_distributes_over_xor():
    """AND distributes over XOR: a AND (b XOR c) == (a AND b) XOR (a AND c)."""
    assert (_B & (_C ^ _ZERO)) == ((_B & _C) ^ (_B & _ZERO))

def test_distributivity_nontrivial():
    """x0 AND (x0 XOR x1*x2) == x0*x0 XOR x0*x1*x2 == x0 XOR x0*x1*x2 in GF(2)."""
    lhs = _B & _A
    rhs = (_B & _B) ^ (_B & _C)
    assert lhs == rhs


# ── Degree ────────────────────────────────────────────────────────────────────

def test_degree_of_constant_is_zero():
    """The constant-1 ANF has degree 0 (empty monomial = degree 0)."""
    assert _ONE.degree() == 0

def test_degree_of_empty_is_zero():
    """The empty (zero) ANF has degree 0 by the max-with-default convention."""
    assert _ZERO.degree() == 0

def test_degree_of_linear_function():
    """A single variable x0 has degree 1."""
    assert _B.degree() == 1

def test_degree_of_product():
    """x1 AND x2 has degree 2."""
    assert _C.degree() == 2

def test_and_degree_additive_for_disjoint_vars():
    """For disjoint variable sets, degree(a AND b) = degree(a) + degree(b)."""
    x0 = BooleanANF.from_BooleanFunction(VAR(0))
    x1 = BooleanANF.from_BooleanFunction(VAR(1))
    assert (x0 & x1).degree() == x0.degree() + x1.degree()


# ── Inversion ─────────────────────────────────────────────────────────────────

def test_inversion_xors_constant():
    """Inverting an ANF XORs in the constant-1 term."""
    assert (~_B) == (_B ^ _ONE)

def test_double_inversion_is_identity():
    """Inverting twice returns the original ANF."""
    assert (~~_A) == _A


# ── Membership ────────────────────────────────────────────────────────────────

def test_constant_term_present_after_inversion():
    """After inverting a non-constant ANF, the constant term (True) is present."""
    assert (True in (~_B))

def test_constant_term_absent_in_pure_variable():
    """A pure variable ANF has no constant term."""
    assert (True not in _B)

def test_variable_term_present():
    """The term {0} (i.e. x0) is present in the x0 ANF."""
    assert ([0] in _B)

def test_variable_term_absent_in_product():
    """x0 alone is not a term in x1*x2."""
    assert ([0] not in _C)

def test_false_term_contains_returns_true_by_convention():
    """False / 0 passed to __contains__ always returns True by API convention.

    _convert_iterable_term maps False/0 to None, and __contains__ returns True
    for None inputs.  This is by design: the zero element is trivially 'present'
    in the sense that the query is vacuous.
    """
    assert (False in _A)
    assert (0 in _A)


# ── Equality and hash ─────────────────────────────────────────────────────────

def test_equal_anfs_have_equal_hash():
    """If a == b, then hash(a) == hash(b) (required by Python contract)."""
    a_copy = BooleanANF(_A.frozensets(), fast_init=True)
    assert _A == a_copy
    assert hash(_A) == hash(a_copy)

def test_unequal_anfs_are_not_equal():
    """Distinct ANFs are not equal."""
    assert _B != _C


# ── Round-trip through BooleanFunction ───────────────────────────────────────

def test_round_trip_is_functionally_equivalent():
    """from_BooleanFunction(anf.to_BooleanFunction()) recovers the same ANF."""
    recovered = BooleanANF.from_BooleanFunction(_A.to_BooleanFunction())
    assert recovered == _A

def test_round_trip_preserves_degree():
    """Degree is preserved after ANF → BooleanFunction → ANF round-trip."""
    fn = _A.to_BooleanFunction()
    recovered = BooleanANF.from_BooleanFunction(fn)
    assert recovered.degree() == _A.degree()

def test_round_trip_agrees_on_all_inputs():
    """The round-trip function evaluates identically to the original on all inputs."""
    fn_orig  = _FN
    fn_round = BooleanANF.from_BooleanFunction(_FN).to_BooleanFunction()
    for bits in iter_product([0, 1], repeat=3):
        inp = list(bits)
        assert fn_orig.eval(inp) == fn_round.eval(inp), (
            f"Mismatch at input {inp}"
        )


# ── Substitution ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("variables", [
    # ints: products of few pairs formed as bitsets in Python
    list(range(12)),
    # ints past one 64-bit word
    list(range(60, 140)),
    # any hashable, as dict keys
    ["a", "b", ("s", 1), None],
    # mixed
    [0, 1, 2, "k"],
])
def test_compose_substitutes_each_variable_as_the_set_model_does(variables):
    from FRLab.BooleanLogic.BooleanANF import SMALL_TERMS

    rng = random.Random(len(variables) + 7)

    def model_product(a, b):
        product = set()
        for x in a:
            for y in b:
                product ^= {x | y}
        return frozenset(product)

    for _ in range(20):
        polynomial = BooleanANF(
            [rng.sample(variables, rng.randint(0, 3)) for _ in range(rng.randint(0, 2 * SMALL_TERMS))]
        )

        # images from one monomial to past the small form, so that products
        # cross from bitsets in Python to the compiled kernels; one variable
        # is left out, and stays as it is
        held = variables[:-1]
        images = {
            v: BooleanANF(
                [rng.sample(variables, rng.randint(0, 3)) for _ in range(rng.randint(1, 2 * SMALL_TERMS))]
            )
            for v in held
        }

        # substitute monomial by monomial in the set model
        expected = set()
        for monomial in polynomial.frozensets():
            image = frozenset({frozenset()})
            for v in monomial:
                image = model_product(image, images[v].frozensets() if v in images else {frozenset({v})})
            expected ^= image

        assert polynomial.compose(images).frozensets() == expected


def test_compose_takes_a_list_for_int_variables_and_leaves_the_rest():
    x0_plus_1 = BooleanANF([[0], []])
    x1_x2 = BooleanANF([[1, 2]])
    # (x0 + 1) x1 + x5 with x0 -> x1 x2, x1 -> x0 + 1; x5 is past the list
    composed = BooleanANF([[0, 1], [1], [5]]).compose([x1_x2, x0_plus_1])
    assert composed == (x1_x2 ^ _ONE) & x0_plus_1 ^ BooleanANF([[5]])

    assert BooleanANF([True]).compose([x1_x2]) == _ONE
    assert BooleanANF().compose([x1_x2]) == _ZERO


def test_compose_rejects_an_image_that_is_not_an_anf():
    with pytest.raises(TypeError, match="not a BooleanANF"):
        BooleanANF([[0]]).compose([VAR(1)])


def test_composing_with_the_update_clocks_a_register_symbolically():
    from FRLab.FeedbackFunctions import CMPR, MPR
    from FRLab.FeedbackRegister import FeedbackRegister

    fn = CMPR([MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]), MPR(3, [1, 1, 0, 1], [1, 0, 1])])
    fn[0].add_arguments(BooleanFunction.from_ANF([[5, 6], [7]]))
    update = [BooleanANF.from_BooleanFunction(f) for f in fn.fn_list]

    # if p is bit 0 at time t in the bits at time 0, p composed with the
    # update is bit 0 at time t + 1: the state at time 1 put in for time 0
    bit_0 = BooleanANF([[0]])
    rng = random.Random(3)
    seeds = [rng.getrandbits(8) for _ in range(20)]
    registers = [FeedbackRegister(seed, fn) for seed in seeds]

    for _ in range(12):
        for seed, register in zip(seeds, registers, strict=True):
            start = [(seed >> i) & 1 for i in range(8)]
            assert bit_0.to_BooleanFunction().eval(start) == register._state[0]
            register.clock(compiled=False)

        bit_0 = bit_0.compose(update)


# ── Listing and conversion ────────────────────────────────────────────────────

# both forms
@pytest.mark.parametrize("size", [5, 40, 200])
def test_monomials_are_listed_in_graded_order(size):
    rng = random.Random(size)
    anf = BooleanANF([rng.sample(range(130), rng.randint(0, 4)) for _ in range(size)])

    listed = anf.monomials()
    assert {frozenset(m) for m in listed} == anf.frozensets()
    assert all(list(m) == sorted(m) for m in listed)
    # by degree, then by the highest variable in which two monomials differ
    assert listed == sorted(listed, key=lambda m: (len(m), m[::-1]))

    named = BooleanANF([["b", "a"], ["c"], ["a", "c"], []])
    assert {frozenset(m) for m in named.monomials()} == named.frozensets()
    assert [len(m) for m in named.monomials()] == [0, 1, 2, 2]


# each form: small and large, over ints, over names, and over both
@pytest.mark.parametrize("size", [6, 300])
@pytest.mark.parametrize("variables", ["ints", "names", "mixed"])
def test_terms_and_iteration_read_what_monomials_lists(size, variables):
    rng = random.Random(size)
    names = [f"v{i}" for i in range(40)]
    pool = {"ints": list(range(60)), "names": names, "mixed": list(range(30)) + names}[variables]
    anf = BooleanANF([rng.sample(pool, rng.randint(0, 3)) for _ in range(size)])

    listed = anf.monomials()
    assert anf.terms == listed
    assert list(anf) == listed
    assert all(type(m) is tuple for m in listed)
    assert len(listed) == len(anf)

    # the constant monomial is the empty tuple, and it comes first
    assert (() in listed) == (() in anf)
    if () in anf:
        assert listed[0] == ()


@pytest.mark.parametrize("size", [6, 300])
def test_reading_the_monomials_keeps_nothing_on_the_polynomial(size):
    rng = random.Random(size)
    monomials = [rng.sample(range(60), rng.randint(0, 3)) for _ in range(size)]
    anf = BooleanANF(monomials)

    # every read decodes the bitsets and hands the result to the caller, and
    # a membership test searches them: the frozensets and the table of
    # bitsets are kept by `materialize` and by nothing else
    assert anf.terms == list(anf)
    str(anf)
    assert anf.monomials()[-1] in anf
    assert [0, 1, 2, 3] not in anf
    anf.to_JSON()
    assert pickle.loads(pickle.dumps(anf)) == anf
    anf.degree()
    anf ^ BooleanANF([[0, 1]])
    anf & BooleanANF([[0, 1], [2]])
    assert anf.frozensets() == {frozenset(m) for m in anf.monomials()}
    assert anf._terms is None
    assert anf._members is None

    # frozensets given to the constructor are not kept either: the ANF holds
    # its bitsets, whatever it was built from
    given = frozenset(frozenset(m) for m in anf.monomials())
    built = BooleanANF(given, fast_init=True)
    assert built == anf
    assert built._terms is None


@pytest.mark.parametrize("size", [6, 300])
@pytest.mark.parametrize("variables", ["ints", "names"])
def test_materialize_keeps_the_frozensets_that_frozensets_reads(size, variables):
    rng = random.Random(size)
    pool = list(range(60)) if variables == "ints" else [f"v{i}" for i in range(40)]
    anf = BooleanANF([rng.sample(pool, rng.randint(0, 3)) for _ in range(size)])
    listed = anf.monomials()

    terms = anf.frozensets()
    assert type(terms) is frozenset
    assert terms == {frozenset(m) for m in listed}
    assert frozenset() in terms or () not in anf

    # kept once asked for, and the same set at every read from then on
    assert anf.materialize("frozensets") is None
    assert anf.frozensets() == terms
    assert anf.frozensets() is anf.frozensets()
    assert anf.materialize("frozensets") is None

    # the polynomial reads and computes as before it was materialized
    assert anf.terms == listed
    assert all(m in anf for m in listed)
    assert all(frozenset(m) in anf for m in listed)
    assert [pool[0], pool[1], pool[2], pool[3]] not in anf

    other = BooleanANF([rng.sample(pool, 2) for _ in range(5)])
    assert (anf ^ other).frozensets() == terms ^ other.frozensets()
    assert anf == BooleanANF(listed)
    assert hash(anf) == hash(BooleanANF(listed))


@pytest.mark.parametrize("size", [6, 300])
@pytest.mark.parametrize("variables", ["ints", "wide", "names"])
def test_membership_is_the_same_whichever_form_is_kept(size, variables):
    from FRLab.BooleanLogic.BooleanANF import _KEYS

    rng = random.Random(size)
    # "wide" needs rows of more than one 64-bit word
    pool = {"ints": list(range(60)), "wide": list(range(50, 250)), "names": [f"v{i}" for i in range(40)]}[variables]
    anf = BooleanANF([rng.sample(pool, rng.randint(0, 3)) for _ in range(size)])
    model = {frozenset(m) for m in anf.monomials()}

    # every monomial as a tuple, a frozenset and a list in another order, the
    # constant, terms that are mostly absent, one with a variable given twice
    # (one variable), and terms over variables the polynomial does not have
    unseen = ("never a variable", size, variables)
    probes = list(anf.monomials())
    probes += [frozenset(m) for m in anf.monomials()]
    probes += [list(m)[::-1] for m in anf.monomials()]
    probes += [(), [pool[0], pool[0]], [pool[0], 5000], [5000.0], [unseen], [pool[1], unseen]]
    probes += [rng.sample(pool, rng.randint(1, 3)) for _ in range(200)]
    expected = [frozenset(term) in model for term in probes]
    assert True in expected
    assert False in expected

    # with nothing kept, the bitsets are searched, and asking about a variable
    # no polynomial has had does not make it one
    assert [term in anf for term in probes] == expected
    assert unseen not in _KEYS

    # the default form is a table to look the terms up in, and returns nothing
    assert anf.materialize() is None
    assert [term in anf for term in probes] == expected
    assert anf.terms == [tuple(m) for m in anf.monomials()]

    assert anf.materialize("frozensets") is None
    assert anf.frozensets() == model
    assert [term in anf for term in probes] == expected
    assert anf.materialize() is None
    assert [term in anf for term in probes] == expected

    # the constant shortcuts are read the same in every form: 0 is in every polynomial
    assert (True in anf) == (1 in anf) == (frozenset() in model)
    assert False in anf
    assert 0 in anf

    with pytest.raises(ValueError, match="form must be"):
        anf.materialize("arrays")


def test_to_BooleanFunction_writes_the_monomials_in_the_order_monomials_lists_them():
    # equal polynomials, whatever order they were built in, give the same function
    a = BooleanANF([[3, 1], [0], [2], [1, 2], []])
    b = BooleanANF([[], [1, 2], [2], [0], [1, 3]])
    assert str(a.to_BooleanFunction()) == str(b.to_BooleanFunction())
    assert BooleanANF.from_BooleanFunction(a.to_BooleanFunction()) == a


def test_a_function_written_as_a_sum_of_products_reads_as_its_anf():
    # a sum of products of variables, as translate_ANF writes one, is read
    # monomial by monomial; the same function written any other way is
    # expanded gate by gate, and the two must agree
    sums = [
        XOR(AND(VAR(0), VAR(1)), VAR(2), CONST(1)),
        # a repeated monomial cancels
        XOR(AND(VAR(0), VAR(1)), AND(VAR(1), VAR(0)), VAR(3)),
        XOR(VAR(4), CONST(0), CONST(True)),
        # x2 x2 is x2
        XOR(AND(VAR(2), VAR(2)), VAR(2)),
    ]

    for fn in sums:
        expanded = BooleanANF.from_BooleanFunction(NOT(NOT(fn)))
        assert BooleanANF.from_BooleanFunction(fn) == expanded


# ── ANF as the Mobius transform of the truth table ────────────────────────────

def random_xor_of_ands(rng, n, terms=3, max_degree=3):
    """A random XOR of AND terms over n variables, as an arbitrary test function."""
    return XOR(*[
        AND(*[VAR(j) for j in rng.sample(range(n), rng.randint(1, max_degree))])
        for _ in range(terms)
    ])


@pytest.mark.parametrize("trial", range(8))
def test_anf_terms_are_the_mobius_transform_of_the_truth_table(trial):
    """The ANF's monomials are exactly the subsets with nonzero Mobius coefficient.

    The transform is computed here by the standard in-place butterfly over the
    n bit positions, which is the subset-XOR formula evaluated for every S at
    once.  Comparing the resulting index sets against the library's terms pins
    both the coefficients and the monomial indexing.
    """
    rng = random.Random(1000 + trial)
    n = 4
    f = random_xor_of_ands(rng, n)

    truth_table = [f.eval([(i >> k) & 1 for k in range(n)]) for i in range(2 ** n)]

    coefficients = list(truth_table)
    for k in range(n):
        for i in range(2 ** n):
            if i & (1 << k):
                coefficients[i] ^= coefficients[i ^ (1 << k)]

    expected = {
        frozenset(k for k in range(n) if (i >> k) & 1)
        for i in range(2 ** n) if coefficients[i]
    }
    assert BooleanANF.from_BooleanFunction(f).frozensets() == expected, (
        f"trial {trial}: ANF terms disagree with the Mobius transform"
    )


@pytest.mark.parametrize("trial", range(8))
def test_anf_reconstructs_the_original_truth_table(trial):
    """Evaluating the ANF reproduces f on every input -- the transform is invertible.

    Mobius inversion over GF(2) is an involution, so rebuilding a function from
    its ANF monomials must return the same truth table.  This is the round trip
    the uniqueness claim rests on, checked exhaustively rather than at sampled
    points.
    """
    rng = random.Random(2000 + trial)
    n = 4
    f = random_xor_of_ands(rng, n)

    terms = [sorted(term) for term in BooleanANF.from_BooleanFunction(f)]
    rebuilt = BooleanFunction.from_ANF(terms) if terms else CONST(0)

    for i in range(2 ** n):
        state = [(i >> k) & 1 for k in range(n)]
        assert rebuilt.eval(state) == f.eval(state), (
            f"trial {trial}: ANF reconstruction differs at input {state}"
        )


@pytest.mark.parametrize("trial", range(8))
def test_eval_and_eval_ANF_agree_on_every_input(trial):
    """`f.eval` and `f.translate_ANF().eval` agree on all 2^n inputs.

    `translate_ANF` rewrites the DAG into a XOR-of-ANDs; it is a structural
    rewrite that must preserve semantics exactly.  Exhaustive comparison is
    cheap at n = 4 and catches sign/ordering errors that sampled inputs miss.
    """
    rng = random.Random(3000 + trial)
    n = 4
    f = XOR(AND(VAR(0), VAR(1)), OR(VAR(2), NOT(VAR(3))), random_xor_of_ands(rng, n, terms=2))
    translated = f.translate_ANF()

    for i in range(2 ** n):
        state = [(i >> k) & 1 for k in range(n)]
        assert translated.eval(state) == f.eval(state), (
            f"trial {trial}: translate_ANF changed the value at {state}"
        )


@pytest.mark.parametrize("trial", range(8))
def test_degree_is_the_largest_monomial_size_and_is_bounded_by_n(trial):
    """`degree()` equals the largest ANF monomial's size, and never exceeds n.

    Over GF(2) every variable satisfies x^2 = x, so no monomial can repeat a
    variable and the degree is capped at the number of variables.  A degree
    above n would mean the ANF had stopped reducing x^2 to x.
    """
    rng = random.Random(4000 + trial)
    n = 5
    f = random_xor_of_ands(rng, n, terms=4, max_degree=4)

    anf = BooleanANF.from_BooleanFunction(f)
    terms = list(anf)
    expected = max((len(term) for term in terms), default=0)

    assert anf.degree() == expected, "ANF degree should be the largest monomial size"
    assert f.degree() == expected, "BooleanFunction.degree should agree with its ANF"
    assert anf.degree() <= n, "degree cannot exceed the number of variables over GF(2)"


@pytest.mark.parametrize("trial", range(8))
def test_xor_of_functions_is_symmetric_difference_of_anf_terms(trial):
    """ANF addition is GF(2) addition: terms cancel in pairs.

    Adding two functions adds their coefficient vectors mod 2, so a monomial
    present in both drops out.  This is what makes the ANF a linear-algebraic
    object and is the step annihilator search relies on.
    """
    rng = random.Random(5000 + trial)
    n = 4
    f, g = random_xor_of_ands(rng, n), random_xor_of_ands(rng, n)

    f_terms = BooleanANF.from_BooleanFunction(f).frozensets()
    g_terms = BooleanANF.from_BooleanFunction(g).frozensets()
    combined = BooleanANF.from_BooleanFunction(XOR(f, g)).frozensets()

    assert combined == f_terms ^ g_terms, (
        f"trial {trial}: XOR of ANFs is not the symmetric difference of their terms"
    )


def test_constant_and_zero_functions_have_the_expected_anf():
    """The constant 1 is the empty monomial; the zero function has no monomials.

    The empty set indexes the degree-0 term (the empty product is 1), so
    CONST(1) must carry exactly `frozenset()` and CONST(0) must carry nothing.
    Getting this backwards would silently shift every function by a constant.
    """
    assert BooleanANF.from_BooleanFunction(CONST(1)).frozensets() == {frozenset()}
    assert BooleanANF.from_BooleanFunction(CONST(0)).frozensets() == set()
    # negation adds the constant term, since NOT(x) = 1 + x over GF(2)
    assert BooleanANF.from_BooleanFunction(NOT(VAR(0))).frozensets() == {frozenset(), frozenset({0})}


# ── equality against other types ─────────────────────────────────────────────
# __eq__ used to assume its operand was a BooleanANF and read `other.terms`, so
# comparing against anything else raised AttributeError -- including the implicit
# comparisons `in` performs. The data model requires __eq__ to accept any object
# and return NotImplemented for types it does not handle.

def test_anf_equality_is_by_term_set():
    assert BooleanANF([(0, 1)]) == BooleanANF([(0, 1)])
    assert BooleanANF([(0, 1)]) != BooleanANF([(1,)])

@pytest.mark.parametrize("other", [5, "x0", None, (0, 1), [(0, 1)]],
                         ids=["int", "str", "None", "tuple", "list"])
def test_anf_compares_unequal_to_other_types(other):
    anf = BooleanANF([(0, 1)])
    assert (anf == other) is False
    assert anf != other

def test_anf_membership_among_other_types():
    """`in` compares against every element, so a mixed list used to raise."""
    anf = BooleanANF([(0, 1)])
    assert anf not in [1, "x", None]
    assert anf in [1, BooleanANF([(0, 1)])]


# ── The bitset backend ────────────────────────────────────────────────────────
#
# A BooleanANF holds up to SMALL_TERMS monomials as a frozenset (of int
# bitsets when every variable is an int below INDEX_LIMIT, of frozensets
# otherwise) and more as graded arrays of bitsets over the variables that
# polynomial uses. None of that may show: every operation must agree with the
# frozenset-of-frozensets model, whatever form its operands and result are in.

@pytest.mark.parametrize("variables", [
    # ints: the variables are their own bit indices
    list(range(12)),
    # ints past one 64-bit word
    list(range(60, 140)),
    # any hashable: frozensets while small, bits of its own space when large
    ["a", "b", ("s", 1), None],
    # mixed: one variable that is not a small int decides the small form
    [0, 1, 2, "k"],
    # ints too large to be their own bit in a small ANF
    [0, 1, 4095, 4096, 2**40],
])
def test_operations_agree_with_the_set_model_across_both_tiers(variables):
    from FRLab.BooleanLogic.BooleanANF import SMALL_TERMS

    rng = random.Random(len(variables))

    def model_product(a, b):
        product = set()
        for x in a:
            for y in b:
                product ^= {x | y}
        return frozenset(product)

    for _ in range(30):
        # sizes from a few monomials to past the small tier's limit
        a_terms, b_terms = (
            {
                frozenset(rng.sample(variables, rng.randint(0, 3)))
                for _ in range(rng.randint(0, 2 * SMALL_TERMS))
            }
            for _ in range(2)
        )
        a, b = BooleanANF(a_terms, fast_init=True), BooleanANF(b_terms, fast_init=True)

        assert (a ^ b).frozensets() == a.frozensets() ^ b.frozensets()
        assert (a * b).frozensets() == model_product(a.frozensets(), b.frozensets())
        assert (~a).frozensets() == a.frozensets() ^ {frozenset()}
        assert len(a) == len(a_terms)
        assert a.degree() == max((len(t) for t in a_terms), default=0)
        for term in a_terms:
            assert term in a

        # equal polynomials reached by different routes are equal and hash equal
        rebuilt = BooleanANF(list(a.frozensets()))
        assert rebuilt == a
        assert hash(rebuilt) == hash(a)


def test_a_result_over_int_variables_equals_one_built_from_ints():
    # x0*k + k cancels "k" out of the sum's monomials only after an operation;
    # the result must then be the same object as one built from ints alone
    mixed = BooleanANF([[0, "k"], [1]]) + BooleanANF([[0, "k"]])
    assert mixed == BooleanANF([[1]])
    assert hash(mixed) == hash(BooleanANF([[1]]))


def test_large_int_variables_are_not_bit_indices():
    from FRLab.BooleanLogic.BooleanANF import INDEX_LIMIT
    from FRLab.BooleanLogic.GradedANF import GradedANF

    # as its own index, 2**40 would need a bitset of 2**40 bits; as one of
    # the polynomial's own variables it costs one bit, and the polynomial is
    # the same however it was reached
    big = BooleanANF([[2**40, 3], [INDEX_LIMIT]])
    assert big.frozensets() == {frozenset({2**40, 3}), frozenset({INDEX_LIMIT})}
    assert big * big == big
    assert big + BooleanANF([[2**40, 3], [INDEX_LIMIT]]) == BooleanANF()

    cancelled = big + BooleanANF([[2**40, 3], [INDEX_LIMIT], [INDEX_LIMIT - 1]])
    assert cancelled == BooleanANF([[INDEX_LIMIT - 1]])
    assert hash(cancelled) == hash(BooleanANF([[INDEX_LIMIT - 1]]))

    # GradedANF takes ints as indices however large; back in a BooleanANF,
    # one past the limit is no bit index again
    wide = GradedANF.from_anf(BooleanANF([[5000], [1]]))
    assert wide.to_anf() == BooleanANF([[5000], [1]])


def test_variables_that_are_equal_are_one_variable_in_every_form():
    from fractions import Fraction

    # a frozenset holds equal objects once, whatever their types, and so must
    # the bitsets: 5000, 5000.0, Fraction(5000) and complex(5000) are one
    # variable, in a small polynomial (frozensets) and a large one (keys)
    for size in (3, 40):
        as_ints = BooleanANF([[5000, i] for i in range(size)])
        for same in (5000.0, Fraction(5000), complex(5000)):
            other = BooleanANF([[same, i] for i in range(size)])
            assert other == as_ints
            assert hash(other) == hash(as_ints)
            assert as_ints + other == BooleanANF()
            assert other.frozensets() == as_ints.frozensets()
            assert [same, 1] in as_ints

    # a number equal to no int is a variable of its own
    assert BooleanANF([[5000.5, i] for i in range(40)]) != BooleanANF([[5000, i] for i in range(40)])


@pytest.mark.parametrize("size", [3, 40])
def test_a_monomial_may_be_given_as_an_iterator(size):
    # an iterator can be read once: the constructor must not consume one on
    # a path it then abandons (a later variable that is not a small int)
    variables = [[0, 1], [2, "a"], *([i, i + 3] for i in range(size))]
    assert BooleanANF(iter(v) for v in variables) == BooleanANF(variables)
    assert BooleanANF([iter(v) for v in variables]) == BooleanANF(variables)
    assert BooleanANF([(x for x in v) for v in variables]).frozensets() == {frozenset(v) for v in variables}


@pytest.mark.parametrize("size", [3, 40])
def test_a_variable_of_a_subclass_of_int_is_the_variable_its_equality_says(size):
    # a frozenset tells variables apart by == and hash, so the bitset forms
    # must too: an int subclass that redefines them is not its int value
    class Tag(int):
        __hash__ = object.__hash__

        def __eq__(self, other):
            return self is other

    tag = Tag(3)
    variables = [[0], [tag], *([i] for i in range(2, size))]
    anf = BooleanANF(variables)

    # [tag] and [3] did not cancel
    assert len(anf) == size
    assert anf.frozensets() == {frozenset(v) for v in variables}
    assert [tag] in anf
    assert BooleanANF([[tag]]) != BooleanANF([[3]])


def test_a_large_polynomial_is_as_wide_as_the_variables_it_uses():
    # a large polynomial's bitsets are over its own variables, in increasing
    # order of their keys: neither the size of an int variable nor the number
    # of other variables the process has seen widens them
    for i in range(300):
        BooleanANF([[("seen before", i)]])

    rng = random.Random(31)
    variables = [("late", i) for i in range(10)] + [2**40 + i for i in range(10)] + list(range(10))
    monomials = {frozenset(rng.sample(variables, rng.randint(0, 3))) for _ in range(200)}
    anf = BooleanANF(monomials, fast_init=True)

    rows, _, space = anf._numba_parts()
    assert rows.shape == (len(monomials), 1)
    assert space.shape[0] == len(variables)
    assert anf.frozensets() == monomials

    # a product is over the variables of both factors, and no more
    others = [("later", i) for i in range(30)]
    factor = BooleanANF([[v] for v in others])
    rows, _, space = (anf * factor)._numba_parts()
    assert space.shape[0] == len(variables) + len(others)
    assert rows.shape[1] == 1


@pytest.mark.parametrize("variables", [
    # one word, the few monomials given as ints
    list(range(40)),
    # past one word
    list(range(60, 140)),
    # a large polynomial with named variables
    [("k", i) for i in range(20)] + list(range(20)),
])
def test_a_large_polynomial_combines_with_a_few_monomials_as_the_set_model_does(variables):
    # a few monomials over small ints are merged into a large polynomial's
    # arrays directly: over variables it has or lacks, cancelling its own
    # monomials or not, on either side of the operator
    rng = random.Random(len(variables))
    ints = [v for v in variables if isinstance(v, int)]
    for _ in range(40):
        large_terms = {frozenset(rng.sample(variables, rng.randint(0, 3))) for _ in range(60)}
        # some new monomials over ints, and some of the large polynomial's own
        few_terms = (
            {frozenset(rng.sample(ints + [141, 142], rng.randint(0, 3))) for _ in range(rng.randint(0, 3))}
            | set(rng.sample(
                sorted(t for t in large_terms if all(isinstance(v, int) for v in t)),
                rng.randint(0, 2)
            ))
        )
        large, few = BooleanANF(large_terms, fast_init=True), BooleanANF(few_terms, fast_init=True)

        product = set()
        for x in large_terms:
            for y in few_terms:
                product ^= {x | y}

        assert (large + few).frozensets() == (few + large).frozensets() == large_terms ^ few_terms
        assert (large * few).frozensets() == (few * large).frozensets() == product
        assert large + few == BooleanANF(large_terms ^ few_terms, fast_init=True)
        assert large * few == BooleanANF(product, fast_init=True)


def test_the_lead_term_is_the_largest_in_the_graded_order():
    from FRLab.Cryptanalysis.Components.EquationStores.GrobnerEqStore import (
        monomial_order,
    )

    rng = random.Random(9)
    # both tiers
    for size in (1, 5, 40, 200):
        anf = BooleanANF([rng.sample(range(130), rng.randint(0, 4)) for _ in range(size)])
        if anf.frozensets():
            assert anf._lead_term() == max(anf.frozensets(), key=monomial_order)

    named = BooleanANF([["b", "a"], ["c"], ["a", "c"]])
    assert named._lead_term() == max(named.frozensets(), key=monomial_order)
    assert BooleanANF()._lead_term() is None


def test_anfs_pickle_and_copy_as_their_terms():
    import copy
    import pickle

    for anf in (
        BooleanANF([[0, 1], [70], []]),
        # the graded tier
        BooleanANF([[i, i + 1] for i in range(100)]),
        BooleanANF([["x", 3], [("t", 2)]])
    ):
        assert pickle.loads(pickle.dumps(anf)) == anf
        assert copy.deepcopy(anf) == anf


@pytest.mark.parametrize("variables", [
    # ints, past three words
    list(range(200)),
    # named and int variables mixed
    [("k", i) for i in range(40)] + list(range(20)),
])
def test_a_sum_built_a_term_at_a_time_reads_as_the_sum_of_its_terms(variables):
    import pickle

    from FRLab.BooleanLogic.GradedANF import GradedANF

    # a sum of a large polynomial and a smaller one is held unmerged, as
    # sorted runs, until it is read; however and whenever it is read, it must
    # be the set model's sum, and sums built on one prefix must not touch it
    # or each other
    rng = random.Random(len(variables))
    model, total = set(), BooleanANF()
    for step in range(600):
        term = {frozenset(rng.sample(variables, rng.randint(0, 3))) for _ in range(rng.choice((1, 1, 3, 40)))}
        total = total + BooleanANF(term, fast_init=True)
        model ^= term
        if step % 151 == 0:
            # reading in the middle merges this sum, and the next ones build on
            # it
            assert total.frozensets() == model

    prefix = frozenset(model)
    branch = total + BooleanANF([[variables[0]]])
    other_branch = total + BooleanANF([[variables[1]]])

    assert other_branch.frozensets() == prefix ^ {frozenset({variables[1]})}
    assert branch.frozensets() == prefix ^ {frozenset({variables[0]})}
    assert total.frozensets() == prefix

    # each way of reading a sum not yet merged
    assert total == BooleanANF(prefix, fast_init=True)
    assert hash(total + BooleanANF()) == hash(BooleanANF(prefix, fast_init=True))
    assert len(branch) == len(prefix ^ {frozenset({variables[0]})})
    assert (total + BooleanANF([[variables[2]]])).degree() == max(len(t) for t in prefix)
    assert (frozenset({variables[0]}) in total + BooleanANF()) == (frozenset({variables[0]}) in prefix)
    assert (total + BooleanANF([[variables[3]]])) * BooleanANF([[]]) == total + BooleanANF([[variables[3]]])
    assert ~(total + BooleanANF([[variables[4]]])) == BooleanANF(
        prefix ^ {frozenset({variables[4]}), frozenset()}, fast_init=True
    )
    assert BooleanANF.from_JSON((total + BooleanANF([[variables[5]]])).to_JSON()) == \
        BooleanANF(prefix ^ {frozenset({variables[5]})}, fast_init=True)
    assert pickle.loads(pickle.dumps(total + BooleanANF())) == total
    assert not hasattr(total + BooleanANF([[variables[6]]]), "no_such_attribute")

    # cancelling every monomial with a named variable leaves a polynomial over
    # ints, which has the int form and equals one built from ints
    int_terms = {t for t in prefix if all(isinstance(v, int) for v in t)}
    over_ints = total + BooleanANF(prefix - int_terms, fast_init=True)
    assert over_ints == BooleanANF(int_terms, fast_init=True)
    assert hash(over_ints) == hash(BooleanANF(int_terms, fast_init=True))
    assert total + BooleanANF(prefix, fast_init=True) == BooleanANF()

    if variables == list(range(200)):
        assert GradedANF.from_anf(total + BooleanANF()).to_anf() == total


@pytest.mark.parametrize("variables", [
    # ints, past three words
    list(range(200)),
    # named and int variables mixed
    [("k", i) for i in range(40)] + list(range(20)),
])
def test_a_sum_of_many_small_terms_reads_as_the_sum_of_its_terms(variables):
    from FRLab.BooleanLogic.BooleanANF import LOOSE_TERMS, UNMERGED_FROM

    # the small terms added to a sum not yet merged are only noted, and summed
    # `LOOSE_TERMS` at a time: past that many, and when two such sums are
    # added, the result must still be the set model's sum, and a sum that
    # later ones were built on must stay what it was
    rng = random.Random(len(variables) + 1)
    large = {frozenset(rng.sample(variables, 3)) for _ in range(UNMERGED_FROM + 200)}
    model, total = set(large), BooleanANF(large, fast_init=True)

    for step in range(2 * LOOSE_TERMS + 100):
        term = {frozenset(rng.sample(variables, rng.randint(0, 3))) for _ in range(rng.choice((1, 2, 5)))}
        total = total + BooleanANF(term, fast_init=True)
        model ^= term

        # keep two sums partway: before and past LOOSE_TERMS small terms
        if step == LOOSE_TERMS // 2:
            early_model, early = frozenset(model), total
        if step == LOOSE_TERMS + 50:
            later_model, later = frozenset(model), total

    assert (early + later).frozensets() == early_model ^ later_model
    assert (later + total).frozensets() == later_model ^ model
    assert total.frozensets() == model
    assert later.frozensets() == later_model
    assert early.frozensets() == early_model


@pytest.mark.parametrize("variables", [
    # ints, past three words
    list(range(200)),
    # named and int variables mixed
    [("k", i) for i in range(40)] + list(range(20)),
])
def test_a_product_on_threads_is_the_product_on_one(variables, monkeypatch):
    import sys
    from concurrent.futures import ThreadPoolExecutor

    import FRLab

    # with more than one thread allowed, a product of many pairs is cut into
    # sub-products that run on them; it must be the set model's product, in
    # the same form, whichever thread asks for it. A low threshold and small
    # pieces, so that these small products are cut into many; the product
    # with a single monomial has pairs enough, and is the one never cut.
    monkeypatch.setattr(sys.modules[BooleanANF.__module__], "THREADED_FROM_PAIRS", 300)
    monkeypatch.setattr(sys.modules["FRLab.BooleanLogic.GradedANF"], "PIECE_PAIRS", 256)

    rng = random.Random(len(variables))
    operands = []
    for size in (60, 60, 400, 3, 1):
        operands.append({frozenset(rng.sample(variables, rng.randint(1, 3))) for _ in range(size)})
    # the constant is the monomial with no highest variable, on either side
    operands[0].add(frozenset())
    operands[1].add(frozenset())
    pairs = [
        (operands[0], operands[1]), (operands[2], operands[1]), (operands[2], operands[3]),
        (operands[2], operands[2]), (operands[2], operands[4])
    ]

    models = []
    for f, g in pairs:
        model = set()
        for s in f:
            for t in g:
                model ^= {s | t}
        models.append(model)

    on_one = [BooleanANF(f, fast_init=True) * BooleanANF(g, fast_init=True) for f, g in pairs]
    FRLab.set_num_threads(3)
    try:
        on_three = [BooleanANF(f, fast_init=True) * BooleanANF(g, fast_init=True) for f, g in pairs]
        # the same products asked for from four threads of the caller's at once
        with ThreadPoolExecutor(4) as callers:
            at_once = list(callers.map(
                lambda fg: BooleanANF(fg[0], fast_init=True) * BooleanANF(fg[1], fast_init=True),
                pairs * 3
            ))
    finally:
        FRLab.set_num_threads(1)

    for product, one, model in zip(on_three, on_one, models, strict=True):
        assert product.frozensets() == model
        assert product == one
        assert hash(product) == hash(one)
    for product, one in zip(at_once, on_one * 3, strict=True):
        assert product == one


def test_a_variable_first_met_by_several_threads_at_once_is_one_variable():
    import sys
    import threading

    # a variable that is not a small int is given a key when first met, and a
    # large polynomial holds its monomials over keys: two threads that met a
    # new variable at once and gave it a key each would build polynomials in
    # which it does not cancel against itself. The variables' hash is Python
    # code, as a user's class has, so a thread can be switched out in the
    # middle of the lookup; a short switch interval makes that frequent.
    class Named:
        def __init__(self, name):
            self.name = name

        def __hash__(self):
            return hash(self.name)

        def __eq__(self, other):
            return isinstance(other, Named) and self.name == other.name

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for trial in range(40):
            names = [Named(("met at once", trial, i)) for i in range(40)]
            together = threading.Barrier(8)
            built = [None] * 8

            def build(slot, names=names, together=together, built=built):
                together.wait()
                built[slot] = BooleanANF([[name] for name in names])

            threads = [threading.Thread(target=build, args=(slot,)) for slot in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            for polynomial in built:
                assert len(polynomial) == 40
                assert polynomial == built[0]
                assert len(polynomial + built[0]) == 0
    finally:
        sys.setswitchinterval(interval)


def test_a_sum_not_yet_merged_reads_as_the_sum_from_several_threads_at_once():
    import sys
    import threading
    from concurrent.futures import ThreadPoolExecutor

    # a sum grown a term at a time is merged when first read (`_pending_sum`).
    # Threads that share it as an operand read it at the same time: each must
    # see the merged sum, whichever of them merges it, and none a sum that is
    # half merged. A short switch interval puts the threads inside each
    # other's reads.
    random.seed(7)
    twice = BooleanANF([[201], [202, 5]])
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(5):
            total = BooleanANF([random.sample(range(200), 2) for _ in range(1200)])
            model = set(total.frozensets())
            for _ in range(1500):
                term = BooleanANF([random.sample(range(200), random.randint(1, 3))])
                total = total + term
                model ^= term.frozensets()

            # eight readers, in four ways, released at once
            together = threading.Barrier(8)

            def read(reader, total=total, together=together):
                together.wait()
                if reader % 4 == 0:
                    return len(total)
                if reader % 4 == 1:
                    return ((total + twice) + twice).frozensets()
                if reader % 4 == 2:
                    return total.frozensets()
                return (total * BooleanANF([[]])).frozensets()

            with ThreadPoolExecutor(8) as readers:
                seen = list(readers.map(read, range(8)))

            for reader, value in enumerate(seen):
                assert value == (len(model) if reader % 4 == 0 else model)
            assert total.frozensets() == model
    finally:
        sys.setswitchinterval(interval)
