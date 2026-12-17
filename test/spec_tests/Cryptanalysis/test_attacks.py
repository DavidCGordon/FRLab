"""End-to-end tests for the algebraic attacks: NAA, RAA and FAA.

Each attack runs in two phases. The offline phase inspects the register and the
output function and produces `attack_data` -- an equation system, index maps, and
the number of keystream bits it needs. The online phase takes a keystream
produced from a secret state and solves for that state.

The test that matters is therefore the round trip: seed a register, emit the
keystream the offline phase asked for, and require the online phase to return
the state we started from. Anything weaker -- that the phases run, that they
return the right shape -- would pass against an attack that recovers nothing.

Every attack is run across both of its offline paths and every online store and
solver `docs/architecture/cryptanalysis/Attack_Compatibilities.md` documents as compatible.
The register is deliberately small (a 5-bit and a 3-bit MPR, chained) so each
round trip takes a second or two; these attacks are exponential in the register
size. Wiring follows `.claude/commands/attack-setup.md`.
"""
import random

import numpy as np
import pytest

from FRLab.BooleanLogic import AND, VAR, XOR, BooleanANF
from FRLab.BooleanLogic.ChainingGeneration.Templates import arman_template

from FRLab.FeedbackFunctions import CMPR, MPR
from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Cryptanalysis.Attacks import fast_algebraic_attack
from FRLab.Cryptanalysis.Attacks.fast_algebraic_attack import FAA_offline, FAA_online
from FRLab.Cryptanalysis.Attacks.naive_algebraic_attack import NAA_offline, NAA_online
from FRLab.Cryptanalysis.Attacks.reduced_algebraic_attack import RAA_offline, RAA_online
from FRLab.Cryptanalysis.Components.Annihilators.SparseAnnihilator import annihilators
from FRLab.Cryptanalysis.Components.EquationSolving.GaussElim import GaussElimSolver
from FRLab.Cryptanalysis.Components.EquationSolving.Grob_Solver import GrobnerSolver
from FRLab.Cryptanalysis.Components.EquationSolving.LU_Solver import LUSolver
from FRLab.Cryptanalysis.Components.EquationSolving.SplitGrob_Solver import (
    SplitGrobnerSolver,
)
from FRLab.Cryptanalysis.Components.EquationStores.GrobnerEqStore import GroebnerEqStore

_SECRET = 42
_TIME_LIMIT = 120
# Chaining generation draws from np.random, and FAA's dynamic path draws from
# random, so both are seeded and every run attacks the same register. Seed 1 is
# not arbitrary: its register leaves one variable undetermined after Groebner
# reduction, so the split solver genuinely splits rather than finding the system
# already solved -- some seeds (3 and 4, for instance) never enter that loop.
_REGISTER_SEED = 1


def _target():
    """A small chained CMPR, seeded, and a degree-2 output function f = x0 x1 + x2."""
    random.seed(_REGISTER_SEED)
    np.random.seed(_REGISTER_SEED)
    M5 = MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1])
    M3 = MPR(3, [1, 1, 0, 1], [1, 0, 1])
    cmpr = CMPR([M5, M3])
    cmpr.generate_chaining(template=arman_template(max_and=2))
    return cmpr, XOR(AND(VAR(0), VAR(1)), VAR(2))


def _keystream(cmpr, output_fn, num_bits):
    """The output bit of a register seeded with the secret, for `num_bits` clocks.

    A uint8 array: RAA and FAA XOR the keystream into a uint8 coefficient vector
    in place, which numpy refuses from a wider dtype such as int64.
    """
    reg = FeedbackRegister(_SECRET, cmpr)
    return np.array(
        [int(output_fn.eval(state._state)) for state in reg.run(num_bits, compiled=False)],
        dtype=np.uint8,
    )


def _secret_state(cmpr):
    return list(FeedbackRegister(_SECRET, cmpr)._state)


def _offline_path(cmpr, use_profiles):
    """Keyword arguments selecting an offline path.

    With monomial profiles the variable count is known ahead of time, equations
    come from `CubeEqGenerator`, and no rank tracker is built. Without them the
    attack discovers variables through `SubstitutionEqGenerator` and tracks rank
    to decide when it has enough equations -- and never compiles the feedback
    function, which is what exposed guess-and-solve's old assumption that it had.
    """
    if not use_profiles:
        return {}
    return {"monomial_profiles": cmpr.monomial_profiles(), "variable_blocks": cmpr.blocks}


_PATHS = pytest.mark.parametrize(
    "use_profiles", [True, False], ids=["profile-path", "dynamic-path"]
)


# Every documented online store + solver pairing for RAA and FAA, as factories so
# each case gets fresh instances.
_ONLINE_COMBINATIONS = [
    pytest.param(dict, id="defaults-LU"),
    pytest.param(lambda: {"solver": GaussElimSolver()}, id="GaussElim"),
    pytest.param(
        lambda: {"solver": GrobnerSolver(),
                 "online_store": GroebnerEqStore(simplify_mode=None)},
        id="Groebner-store-and-solver",
    ),
    pytest.param(
        lambda: {"solver": SplitGrobnerSolver(),
                 "online_store": GroebnerEqStore(simplify_mode=None)},
        id="Groebner-store-split-solver",
    ),
]


# ── the pairs the attacks are built on ───────────────────────────────────────
# Two (g, h = f*g) pairs are used below.
#
# The annihilator pair is the best one `annihilators` finds. For f = x0 x1 + x2
# no degree-1 annihilator exists, and every degree-1 g leaves h of degree 2, so
# the degree-minimising search settles on g = f + 1 at degrees (2, 0): a true
# annihilator, h = 0. That is exactly what RAA wants. For FAA it is the
# degenerate case -- with h = 0 there is no linear relation to exploit.
#
# The fast pair is what FAA is actually for: g = x0 of degree 1, and
# h = x0 x1 + x0 x2 nonzero. FAA's cost is set by deg g, because the linear
# relation of the sequence h(s_t) cancels h whatever its degree, so FAA prefers
# this pair over the degree-2 true annihilator.

def test_the_annihilator_pair_annihilates_the_output_function():
    """g is an annihilator of f exactly when f * g is the zero function."""
    _cmpr, output_fn = _target()
    _degrees, basis = annihilators(output_fn)
    annihilator = basis[0]
    multiple = AND(output_fn, annihilator).translate_ANF()

    for bits in range(2 ** 3):
        state = [(bits >> i) & 1 for i in range(3)]
        assert output_fn.eval(state) * annihilator.eval(state) == 0, (
            f"g does not annihilate f at {state}"
        )
        assert multiple.eval(state) == 0, f"h = f*g is nonzero at {state}"

def test_the_fast_pair_has_a_nonzero_multiple():
    """If h were zero, FAA's tests would exercise nothing RAA doesn't."""
    _cmpr, output_fn = _target()
    g = VAR(0)
    h = AND(output_fn, g).translate_ANF()

    assert BooleanANF.from_BooleanFunction(h).terms, "h = f*g is the zero function"
    for bits in range(2 ** 3):
        state = [(bits >> i) & 1 for i in range(3)]
        assert h.eval(state) == (output_fn.eval(state) & g.eval(state))


# ── NAA ──────────────────────────────────────────────────────────────────────

@pytest.mark.slow
@_PATHS
@pytest.mark.parametrize("make_solver", [LUSolver, GaussElimSolver],
                         ids=["LUSolver", "GaussElimSolver"])
def test_naa_recovers_the_secret_state(use_profiles, make_solver):
    """NAA layers keystream constants onto an LU-shaped store; both solvers take them."""
    cmpr, output_fn = _target()
    attack_data = NAA_offline(cmpr, output_fn, 0, _TIME_LIMIT,
                              **_offline_path(cmpr, use_profiles))
    keystream = _keystream(cmpr, output_fn, attack_data.keystream_needed)
    recovered = NAA_online(cmpr, output_fn, keystream, attack_data, solver=make_solver())

    assert recovered is not None, "NAA returned no solution"
    assert list(np.asarray(recovered).ravel()) == _secret_state(cmpr)

@pytest.mark.slow
def test_naa_rejects_the_grobner_solver():
    """The one enforced incompatibility: NAA defers keystream constants, which
    Groebner reduction has no way to accept separately."""
    cmpr, output_fn = _target()
    attack_data = NAA_offline(cmpr, output_fn, 0, _TIME_LIMIT,
                              **_offline_path(cmpr, True))
    keystream = _keystream(cmpr, output_fn, attack_data.keystream_needed)

    with pytest.raises(ValueError, match="GrobnerSolver"):
        NAA_online(cmpr, output_fn, keystream, attack_data, solver=GrobnerSolver())


# ── RAA ──────────────────────────────────────────────────────────────────────

@pytest.mark.slow
@_PATHS
@pytest.mark.parametrize("make_kwargs", _ONLINE_COMBINATIONS)
def test_raa_recovers_the_secret_state(use_profiles, make_kwargs):
    cmpr, output_fn = _target()
    _degrees, basis = annihilators(output_fn)
    annihilator = basis[0]
    multiple = AND(output_fn, annihilator).translate_ANF()
    attack_data = RAA_offline(cmpr, annihilator, multiple, 0, 4, _TIME_LIMIT, **_offline_path(cmpr, use_profiles))
    keystream = _keystream(cmpr, output_fn, attack_data.keystream_needed)
    recovered = RAA_online(cmpr, output_fn, keystream, attack_data, **make_kwargs())

    assert recovered is not None, "RAA returned no solution"
    assert list(np.asarray(recovered).ravel()) == _secret_state(cmpr)


# ── FAA ──────────────────────────────────────────────────────────────────────

@pytest.mark.slow
@_PATHS
@pytest.mark.parametrize("make_kwargs", _ONLINE_COMBINATIONS)
def test_faa_recovers_the_secret_state(use_profiles, make_kwargs):
    """FAA in the case it exists for: h nonzero, cancelled by its linear relation."""
    cmpr, output_fn = _target()
    g = VAR(0)
    h = AND(output_fn, g).translate_ANF()
    attack_data = FAA_offline(cmpr, g, h, 0, 4, _TIME_LIMIT, **_offline_path(cmpr, use_profiles))
    keystream = _keystream(cmpr, output_fn, attack_data.keystream_needed)
    recovered = FAA_online(cmpr, output_fn, keystream, attack_data, **make_kwargs())

    assert recovered is not None, "FAA returned no solution"
    assert list(np.asarray(recovered).ravel()) == _secret_state(cmpr)

@pytest.mark.slow
@_PATHS
def test_faa_recovers_with_a_true_annihilator(use_profiles):
    """The degenerate case, h = 0: FAA must still work when handed RAA's pair."""
    cmpr, output_fn = _target()
    _degrees, basis = annihilators(output_fn)
    annihilator = basis[0]
    multiple = AND(output_fn, annihilator).translate_ANF()
    attack_data = FAA_offline(cmpr, annihilator, multiple, 0, 4, _TIME_LIMIT, **_offline_path(cmpr, use_profiles))
    keystream = _keystream(cmpr, output_fn, attack_data.keystream_needed)
    recovered = FAA_online(cmpr, output_fn, keystream, attack_data)

    assert recovered is not None, "FAA returned no solution"
    assert list(np.asarray(recovered).ravel()) == _secret_state(cmpr)


# ── FAA's linear relation ────────────────────────────────────────────────────
# The relation is fitted to the multiple's sequence from a random state, and
# must hold for the sequence from the target's state too. A state on a short
# cycle gives a sequence of lower linear complexity: on the 10-bit
# CMPR(M7, M3) below, the 127-cycle states give 99 against 189 for the
# 889-cycle ones, whose relation every state's sequence satisfies. The offline
# phase therefore checks the relation against further random states.

@pytest.mark.slow
@pytest.mark.parametrize(
    ("chain_seed", "use_profiles", "random_seed"), [(2, True, 23), (5, False, 1)],
    ids=["profile-path", "dynamic-path"]
)
def test_faa_recovers_the_state_when_its_first_random_state_is_on_a_short_cycle(
    chain_seed,
    use_profiles,
    random_seed
):
    """With random seeded as below, the first state FAA fits its relation to
    is on a 127-cycle, whose sequence's relation the target's sequence breaks.
    The relation the offline phase keeps must hold for the target anyway."""
    random.seed(chain_seed)
    np.random.seed(chain_seed)
    cmpr = CMPR([MPR(7, [1, 1, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0]), MPR(3, [1, 1, 0, 1], [1, 0, 1])])
    cmpr.generate_chaining(template=arman_template(max_and=2))
    output_fn = XOR(AND(VAR(0), VAR(1)), VAR(2))
    g, h = VAR(0), AND(output_fn, VAR(0)).translate_ANF()

    # The premise: the offline phase's first random draw is this state, on a
    # cycle shorter than the 889 of the register's long cycle.
    random.seed(random_seed)
    first = random.getrandbits(cmpr.size)
    assert FeedbackRegister(first, cmpr).period(compiled=False, limit=2**11)[0] < 889

    random.seed(random_seed)
    attack_data = FAA_offline(cmpr, g, h, 0, 4, _TIME_LIMIT, **_offline_path(cmpr, use_profiles))
    # The full relation: 189 or 190 long, not the 99 or 100 of a short cycle.
    assert len(attack_data.linear_relation) >= 189

    keystream = _keystream(cmpr, output_fn, attack_data.keystream_needed)
    recovered = FAA_online(cmpr, output_fn, keystream, attack_data)

    assert recovered is not None, "FAA returned no solution"
    assert list(np.asarray(recovered).ravel()) == _secret_state(cmpr)


def test_a_relation_below_the_bound_is_the_joint_one_of_many_states():
    # The first state drawn gives the constant sequence 111..., relation 1 + x
    # (length 1), below the bound of 2; every other state gives the
    # alternating 0101..., relation 1 + x^2. The relation kept is the one all
    # RELATION_STATES sequences satisfy: lcm(1 + x, 1 + x^2) = 1 + x^2.
    random.seed(0)
    calls = []

    def sequences(states, count):
        calls.append(len(states))
        rows = np.array([[i % 2 for i in range(count)]] * len(states), dtype=np.uint8)
        rows[0] = 1
        return rows

    complexity, relation = fast_algebraic_attack._linear_relation(10, sequences, bound=2)

    assert calls == [1, fast_algebraic_attack.RELATION_STATES]
    assert complexity == 2
    assert list(relation) == [1, 0, 1]


def test_a_relation_at_the_profile_s_bound_is_kept_from_one_state():
    # No state's sequence has a larger linear complexity than the profile's
    # bound, and a relation that reaches it is the minimal polynomial every
    # state's sequence satisfies ("Checking the relation" in Algebraic
    # Attacks.md), so no further state is drawn.
    random.seed(4)
    calls = []

    def sequences(states, count):
        calls.append(len(states))
        # s_n = s_(n-3) + s_(n-5), connection polynomial 1 + x^3 + x^5, the
        # reciprocal of the primitive 1 + x^2 + x^5: an m-sequence, linear
        # complexity 5
        bits = [1, 0, 0, 0, 0]
        while len(bits) < count:
            bits.append(bits[-3] ^ bits[-5])
        return np.array([bits] * len(states), dtype=np.uint8)

    complexity, relation = fast_algebraic_attack._linear_relation(10, sequences, bound=5)

    assert calls == [1]
    assert complexity == 5
    assert list(relation) == [1, 0, 0, 1, 0, 1]


def test_without_a_bound_the_sequences_lengthen_until_the_relation_is_stable():
    random.seed(5)
    counts = []

    def sequences(states, count):
        counts.append(count)
        return np.array([[i % 2 for i in range(count)]] * len(states), dtype=np.uint8)

    complexity, relation = fast_algebraic_attack._linear_relation(12, sequences)

    first = fast_algebraic_attack.FIRST_RELATION_LENGTH
    # one draw of twice the first length: its prefix and the whole agree
    assert counts == [2 * first]
    assert complexity == 2
    assert list(relation) == [1, 0, 1]


def test_without_a_bound_a_register_is_fitted_on_twice_its_number_of_states():
    random.seed(5)
    counts = []

    # a 10-bit register whose 1,024 states form one cycle, read by a function
    # that is 1 on one of them: the sequence is 1 once in every 1,024 terms,
    # and its minimal relation is x^1024 + 1. Its first 1,024 terms, a one and
    # then zeros, satisfy a relation of length 1, so the fit needs 2 * 2^10
    # terms, which bound the linear complexity of any 10-bit register's sequence
    def sequences(states, count):
        counts.append(count)
        return np.array([[int(i % 1024 == 0) for i in range(count)]] * len(states), dtype=np.uint8)

    complexity, relation = fast_algebraic_attack._linear_relation(10, sequences)

    # one draw, of 2 * 2^10 terms: no longer fit could differ from it
    assert counts == [2048]
    assert complexity == 1024
    assert list(relation) == [1] + [0] * 1023 + [1]


# ── initialization rounds ────────────────────────────────────────────────────
# With init_rounds = r, the offline phase keeps no equation for the first r
# clocks: row i of its equations is the one at clock r + i. Every attack takes
# the keystream from clock 0, initialization included, and pairs each row with
# its own clock's bit.

@pytest.mark.slow
@_PATHS
@pytest.mark.parametrize("attack", ["NAA", "RAA", "FAA"])
@pytest.mark.parametrize("init_rounds", [1, 5])
def test_every_attack_recovers_the_state_after_initialization_rounds(
    attack,
    init_rounds,
    use_profiles
):
    cmpr, output_fn = _target()
    path = _offline_path(cmpr, use_profiles)
    random.seed(1)

    if attack == "NAA":
        attack_data = NAA_offline(cmpr, output_fn, init_rounds, _TIME_LIMIT, **path)
        online = NAA_online
    elif attack == "RAA":
        _degrees, basis = annihilators(output_fn)
        multiple = AND(output_fn, basis[0]).translate_ANF()
        attack_data = RAA_offline(cmpr, basis[0], multiple, init_rounds, 4, _TIME_LIMIT, **path)
        online = RAA_online
    else:
        g = VAR(0)
        attack_data = FAA_offline(
            cmpr, g, AND(output_fn, g).translate_ANF(), init_rounds, 4, _TIME_LIMIT, **path
        )
        online = FAA_online

    keystream = _keystream(cmpr, output_fn, attack_data.keystream_needed)

    recovered = online(cmpr, output_fn, keystream, attack_data)

    assert recovered is not None, f"{attack} returned no solution"
    assert list(np.asarray(recovered).ravel()) == _secret_state(cmpr)
