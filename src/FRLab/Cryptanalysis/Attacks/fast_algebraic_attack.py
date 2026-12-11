import random
import time
from dataclasses import dataclass

import galois
import numba
import numpy as np
from numba.core import types as nb_types

from FRLab import FeedbackRegister
from FRLab.Reporting import format_duration, get_logger

from FRLab.BooleanLogic import BooleanFunction

from FRLab.FeedbackFunctions import FeedbackFunction

from FRLab.Tools.RegisterSynthesis.lfsrSynthesis import (
    berlekamp_massey_iterator,
)
from FRLab.Tools.RootCounting.MonomialProfile import MonomialProfile

from FRLab.Cryptanalysis.Components.EquationGenerators.CubeEqGenerator import (
    CubeEqGenerator,
    get_var_map,
)
from FRLab.Cryptanalysis.Components.EquationGenerators.SubstitutionEqGenerator import (
    SubstitutionEqGenerator,
)
from FRLab.Cryptanalysis.Components.EquationSolving.LU_Solver import LUSolver
from FRLab.Cryptanalysis.Components.EquationStores.EqStore import EqStore
from FRLab.Cryptanalysis.Components.EquationStores.FilteringEqStore import (
    FilteringEqStore,
)
from FRLab.Cryptanalysis.Components.EquationStores.LUEqStore import LUEqStore

log = get_logger(__name__)

u8 = nb_types.uint8
u64 = nb_types.uint64

# The linear relation is fitted to the multiple's sequence from a random state,
# and must hold for the sequence from the target's state too. A state on a
# short cycle can give a sequence of lower linear complexity, whose relation
# misses roots the target's sequence has (on a 10-bit CMPR(M7, M3), 135 of the
# 1,024 states do). So the relation is checked against the sequences from
# further random states before it is trusted: RELATION_CHECKS of them in a
# row must satisfy it, and at most MAX_RELATION_STATES states are drawn in all.
RELATION_CHECKS = 3
MAX_RELATION_STATES = 8
_GF2 = galois.GF(2)


def _satisfies(relation: np.ndarray, sequence: list[int]) -> bool:
    """Whether a sequence satisfies a linear relation on every window.

    The relation is in Berlekamp-Massey's convention, ``r[0] = 1`` first:
    ``sum(r[i] * s[n - i]) = 0`` for every ``n >= L``, with ``L = len(r) - 1``.
    """
    length = len(relation) - 1
    bits = np.asarray(sequence, dtype=np.uint8)
    windows = np.zeros(len(bits) - length, dtype=np.uint8)
    for i in np.flatnonzero(relation):
        windows ^= bits[length - i: len(bits) - i]
    return not windows.any()


def _combine(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The shortest relation two sequences both satisfy, in Berlekamp-Massey's
    convention.

    A relation of length L with connection polynomial C(x) = sum(r[i] x^i),
    r[0] = 1, says P(E) s = 0 for the shift E, where
    P(x) = x^L C(1/x) = x^(L - deg C) C*(x) and C* is C reversed: the factor
    x^(L - deg C) covers a sequence's pre-period. A sequence satisfying P
    satisfies every multiple of it, so both satisfy lcm(P, P'), the least
    such. Since C* and C'* are not divisible by x, and reversal carries their
    least common multiple to lcm(C, C') at the same degree,
    lcm(P, P') = x^max(L - deg C, L' - deg C') lcm(C, C')*: in this
    convention, the connection polynomial lcm(C, C') with that many more
    steps of length.
    """
    def degree(relation):
        return int(np.flatnonzero(relation)[-1])

    lcm = galois.lcm(galois.Poly(first, field=_GF2, order="asc"),
                     galois.Poly(second, field=_GF2, order="asc"))
    coefficients = np.array(lcm.coefficients(order="asc"), dtype=np.uint8)
    pre_period = max(len(first) - 1 - degree(first), len(second) - 1 - degree(second))
    return np.concatenate([coefficients, np.zeros(pre_period, dtype=np.uint8)])


def _linear_relation(size, fit, sample, bound=None):
    """A linear relation for the multiple's sequence, checked against states
    other than the one it was fitted to.

    ``fit(state)`` returns the linear complexity and relation of the
    multiple's sequence from ``state``; ``sample(state, count)`` returns its
    first ``count`` bits. Each state is drawn uniformly at random.

    The relation fitted to the first state is trusted at once if its linear
    complexity equals ``bound``, the monomial profile's upper bound, which no
    sequence's can exceed. Otherwise it is checked against the sequences from
    further states until `RELATION_CHECKS` in a row satisfy it; a state whose
    sequence does not is fitted, and its relation combined with the current
    one by `_combine`. If a fraction p of the states give a relation too
    short for the rest, all of the first RELATION_CHECKS + 1 draws are such
    states with probability p ** (RELATION_CHECKS + 1).

    :raises RuntimeError: if `MAX_RELATION_STATES` states are drawn before
        the checks pass.
    """
    # One step of the log per candidate relation: its fit, then its checks.
    log.step("Linear relation")
    linear_complexity, relation = fit(random.getrandbits(size))
    if bound is not None and linear_complexity == bound:
        log.info("Checks skipped: linear complexity at the profile's bound")
        return linear_complexity, relation

    drawn, passed, attempt = 1, 0, 1
    while passed < RELATION_CHECKS:
        if drawn == MAX_RELATION_STATES:
            raise RuntimeError(
                f"The linear relation of the multiple still changed after {MAX_RELATION_STATES} random "
                f"states, so no relation can be trusted to hold for the target's state."
            )
        state = random.getrandbits(size)
        drawn += 1
        # The check is exact when the sample holds at least LC(sequence) windows
        # past the relation's length: the sequence the relation leaves then
        # satisfies a recurrence of that order and starts with that many zeros,
        # so it is zero. With a profile, LC(sequence) <= bound.
        count = linear_complexity + (bound if bound is not None else linear_complexity) + 256
        check = log.progress(f"Check {passed + 1}", total=count, unit="b")
        satisfied = _satisfies(relation, sample(state, count))
        check.set_result("satisfied" if satisfied else "broken")
        check.update(count)
        if satisfied:
            passed += 1
            continue
        # A new candidate: the relation the breaking state's sequence needs,
        # combined with the current one.
        attempt += 1
        log.step(f"Linear relation (attempt {attempt})")
        _, state_relation = fit(state)
        relation = _combine(relation, state_relation)
        linear_complexity = len(relation) - 1
        log.info("Combined with the previous relation: linear complexity %d", linear_complexity)
        passed = 0
    return linear_complexity, relation


@dataclass
class FAAOfflineData:
    """What the offline phase of the fast algebraic attack hands to the online phase.

    The offline phase records the annihilator's equation at each clock time,
    as coefficient rows over a monomial index, together with a linear relation
    on the low-degree multiple's output sequence. The online phase sums
    annihilator equations along that relation, weighted by keystream bits,
    which cancels the multiple's contribution, and solves.

    :ivar idx_to_comb: Monomial index to monomial (a sorted tuple of state bits).
    :ivar comb_to_idx: Monomial to monomial index.
    :ivar annihilator_equations: One row per clock time: the annihilator's
        coefficients at that time.
    :ivar linear_relation: The linear relation on the multiple's sequence,
        reversed for use as a dot product rather than a convolution.
    :ivar num_vars: The number of monomials indexed.
    :ivar keystream_needed: How many keystream bits the online phase needs.
    :ivar margin: The extra equations generated beyond the linear complexity.
    :ivar init_rounds: The clock time of the first equation: row i of the
        equations is the one at clock ``init_rounds + i``. The online phase
        takes the keystream from clock 0, as NAA's does, and reads it from
        this clock on.
    """
    idx_to_comb: dict[int, tuple[int, ...]]
    comb_to_idx: dict[tuple[int, ...], int]
    annihilator_equations: np.ndarray
    linear_relation: np.ndarray
    num_vars: int
    keystream_needed: int
    margin: int
    init_rounds: int = 0


@log.stage("Offline phase (Fast Algebraic Attack)")
def FAA_offline(
    feedback_fn: FeedbackFunction,
    annihilator: BooleanFunction,
    multiple: BooleanFunction,
    init_rounds: int,
    margin: int,
    time_limit: int,

    # both are needed to specify a monomial layout:
    # this enables optimizations
    monomial_profiles: list[MonomialProfile] | None = None,
    variable_blocks: list[list[int]] | None = None
) -> FAAOfflineData:

    start_time = time.time()

    # compute equations for the annihilator:
    if monomial_profiles != None and variable_blocks != None:
        log.info("Monomial profile optimization: on")

        log.step("Monomial profile for the annihilator")
        annihilator_mp = annihilator.remap_constants([
            (0, MonomialProfile.logical_zero()),
            (1, MonomialProfile.logical_one())
        ]).eval_ANF(monomial_profiles)

        log.step("Monomial profile for the low degree multiple")
        # Precompute LC for low degree multiple:
        multiple_mp = multiple.remap_constants([
            (0, MonomialProfile.logical_zero()),
            (1, MonomialProfile.logical_one())
        ]).eval_ANF(monomial_profiles)
        max_LC = multiple_mp.upper()

        log.step("Variable map")
        # A map with all subsets filled in, to sum over cubes
        variable_indices = get_var_map(
            feedback_fn, annihilator_mp, variable_blocks, complete_subsets = True
        )

        # use berlekamp_massey to get the exact relation
        feedback_fn.compile()
        multiple_compiled = multiple.compile()

        def sample(state, count):
            return [int(multiple_compiled(r._state)) for r in FeedbackRegister(state, feedback_fn).run(count)]

        def fit(state):
            # 2 * max_LC bits determine a relation of length at most max_LC
            test_register = FeedbackRegister(state, feedback_fn)
            count = 2*max_LC+256
            bits = log.progress("Berlekamp-Massey", total=count, unit="b")
            # berlekamp_massey_iterator always yields at least once, even for an
            # empty sequence, so the loop replaces these before anything reads them
            curr_LC = 0
            curr_relation = np.array([], dtype='uint8')
            for curr_LC, curr_relation in berlekamp_massey_iterator(
                seq = (multiple_compiled(r._state) for r in test_register.run(count)),
                yield_rate=1000
            ):
                # Set before the count reaches the total, which closes the meter.
                bits.set_result(f"linear complexity {curr_LC}")
                bits.update_to(min(bits.count + 1000, count))
                if bits.shown:
                    bits.set_status(f"Linear complexity: {curr_LC}/{max_LC}")
            bits.close()
            return curr_LC, np.array(curr_relation, dtype=np.uint8)

        linear_complexity, linear_relation = _linear_relation(feedback_fn.size, fit, sample, bound=max_LC)

        # flip linear relation, due to dot product vs convolution
        linear_relation = linear_relation[::-1]
        margin += linear_complexity
        log.info("Linear complexity of the multiple: %d", linear_complexity)

        # use precomputed maps for faster eq generation and storage
        annihilator_eqs = EqStore(variable_indices)
        eq_gen = CubeEqGenerator(
            feedback_fn, annihilator, (len(variable_indices) + margin),
            variable_indices,
        )

        # No rank tracker on this path: the monomial profile already bounds the
        # variable count, so there is nothing to check ranks against. Its
        # absence *is* the flag -- see the guard in the equation loop below.
        annihilator_LU = None
        count_into_margin = 0
        total = len(variable_indices) + margin

    else:
        log.info("Monomial profile optimization: off")

        # create dynamic storage and generation
        annihilator_eqs = EqStore()
        annihilator_LU = LUEqStore()
        annihilator_LU.link(annihilator_eqs)

        # ensure all variables are in the eq store:
        for v in range(len(feedback_fn)):
            annihilator_eqs._update_known_monomials((v,))
            annihilator_LU._update_known_monomials((v,))

        eq_gen = SubstitutionEqGenerator(
            feedback_fn, annihilator, 2**feedback_fn.size
        )

        # have to check ranks, since number of
        # variables isnt known ahead of time
        count_into_margin = 0
        total = None

        # Precompute LC for low degree multiple:
        # because max_LC isnt known, test until there are no changes:
        feedback_fn.compile()

        def sample(state, count):
            return [int(multiple.eval(r)) for r in FeedbackRegister(state, feedback_fn).run(count)]

        def fit(state):
            test_register = FeedbackRegister(state, feedback_fn)
            bits = log.progress("Berlekamp-Massey", unit="b")
            curr_LC = 0
            curr_relation = []
            # berlekamp_massey_iterator always yields at least once, even for an
            # empty sequence, so the loop replaces these before anything reads them
            linear_complexity = 0
            linear_relation = np.array([], dtype='uint8')
            for linear_complexity, linear_relation in berlekamp_massey_iterator(
                seq = (multiple.eval(r) for r in test_register.run(2**(feedback_fn.size))),
                yield_rate=1000
            ):
                bits.update(1000)
                if bits.shown:
                    bits.set_status(f"Linear complexity: {linear_complexity}")

                # check lengths first for more efficient short circuit:
                if (linear_complexity == curr_LC) and (len(linear_relation) == len(curr_relation)) and np.all(linear_relation == curr_relation):
                    break

                curr_LC = linear_complexity
                # A copy: the iterator yields a view of a buffer it keeps
                # updating, so the comparison above would see the new values.
                curr_relation = linear_relation.copy()
            bits.set_result(f"linear complexity {linear_complexity}")
            bits.close()
            return linear_complexity, np.array(linear_relation, dtype=np.uint8)

        linear_complexity, linear_relation = _linear_relation(feedback_fn.size, fit, sample)
        curr_LC = linear_complexity

        # flip linear relation, due to dot product vs convolution
        linear_relation = linear_relation[::-1]
        margin += linear_complexity
        log.info("Linear complexity of the multiple: %d", curr_LC)

    log.step("Generating equations")
    found = log.progress("Equations found", total=total, unit="eq")

    # main equation loop
    for t, ann_eq in enumerate(eq_gen): #type: ignore  (to narrow types correctly)
        ann_eq: BooleanFunction | np.ndarray[tuple[int],np.dtype[np.uint8]]

        # don't generate equations for initialization rounds
        if t < init_rounds: continue

        annihilator_eqs.insert_equation(ann_eq, identifier = t)
        found.update_to(annihilator_eqs.num_eqs)
        if found.shown and total is None:
            found.set_status(f"of {annihilator_eqs.num_vars} monomials so far, plus {margin} margin")

        if time_limit and (time.time() - start_time >= time_limit):
            found.close()
            log.warning("Time limit reached after %s, with %d equations",
                        format_duration(time.time() - start_time), annihilator_eqs.num_eqs)
            break

        # break step only necessary for dynamic stores:
        # reduces speed a fair bit, due to extra insert
        if annihilator_LU is not None:
            ann_independent = annihilator_LU.insert_equation(ann_eq, identifier = t)

            # continue for margin more steps after hitting linear
            # recurrent phase (not perfect but better than nothing)
            if not (ann_independent):
                count_into_margin += 1
                if count_into_margin == margin:
                    found.close()
                    log.info("Linear complexity reached; %d margin equations generated", margin)
                    break

    found.close()
    keystream_needed = max(annihilator_eqs.equation_ids.values()) + 1
    log.info("Keystream needed: %d bits; monomials: %d", keystream_needed, annihilator_eqs.num_vars)

    return FAAOfflineData(
        idx_to_comb = annihilator_eqs.idx_to_comb,
        comb_to_idx = annihilator_eqs.comb_to_idx,
        annihilator_equations = annihilator_eqs.equations[:annihilator_eqs.num_eqs,:annihilator_eqs.num_vars],
        linear_relation = linear_relation,
        num_vars = annihilator_eqs.num_vars,
        keystream_needed = keystream_needed,
        margin = margin - (linear_complexity),
        init_rounds = init_rounds,
    )


@numba.njit(u8[:](u64,u8[:],u8[:,:],u8[:]))
def sum_over_linear_relationship(
    start_idx: int,
    keystream: np.ndarray[tuple[int],np.dtype[np.uint8]],
    equations: np.ndarray[tuple[int,int],np.dtype[np.uint8]],
    linear_relation: np.ndarray[tuple[int],np.dtype[np.uint8]]
):
    coef_vector = np.zeros((equations.shape[1],), dtype="uint8")

    for i in range(len(linear_relation)):
        if (keystream[start_idx + i])==1 and (linear_relation[i]==1):
            for j in range(equations.shape[1]):
                coef_vector[j] ^= equations[start_idx + i, j]

    return coef_vector


# Dont need known bits: this is because each equation is cheap (relative to cube attacks)
# and the known bits doesnt /really/ help with the monomials (without a big loop), so it
# doesnt shrink the system that much, but does introduce a lot of overhead.
@log.stage("Online phase (Fast Algebraic Attack)")
def FAA_online(
    feedback_fn: FeedbackFunction,
    output_fn: BooleanFunction,
    keystream: list[int] | np.ndarray[tuple[int],np.dtype[np.uint8]],
    attack_data: FAAOfflineData,
    test_length: int = 1000,
    time_limit: float | None = None,
    solver=None,
    online_store=None,
):
    if solver is None:
        solver = LUSolver()

    start_time = time.time()

    if type(keystream) == np.ndarray:
        pass
    elif type(keystream) == list:
        keystream = np.array(keystream, dtype = 'uint8')
    else:
        raise ValueError(f"Keystream must be a list or u8 ndarray, not {type(keystream)}")

    # unpack attack_data
    num_vars = attack_data.num_vars
    # Row i is the equation at clock init_rounds + i, and the keystream runs
    # from clock 0: pair each row with its own clock's bit. The solver checks
    # candidates against the whole keystream, from clock 0.
    num_eqs = len(attack_data.annihilator_equations)
    aligned = np.ascontiguousarray(keystream[attack_data.init_rounds:])

    annihilator_eqs = attack_data.annihilator_equations
    linear_relation = attack_data.linear_relation

    comb_to_idx = attack_data.comb_to_idx
    idx_to_comb = attack_data.idx_to_comb

    if online_store is None:
        online_store = LUEqStore(comb_to_idx, consistent=True)

    log.step("Equation substitution")

    from FRLab.Cryptanalysis.Components.Adapters.online_insertion import (
        make_online_inserter,
    )

    total_online_eqs = num_eqs - len(linear_relation)
    insert_eq, finalize = make_online_inserter(
        online_store, idx_to_comb,
        total_eqs=total_online_eqs, num_vars=num_vars,
    )

    for eq_idx in range(total_online_eqs):
        coef_vector = sum_over_linear_relationship(
            eq_idx, aligned, annihilator_eqs, linear_relation
        )
        try:
            enough = insert_eq(coef_vector, eq_idx)
        except ValueError as error:
            if "Inconsistent" not in str(error):
                raise
            raise ValueError(
                "FAA's online equations contradict each other: the keystream does not satisfy the system "
                "the offline phase built. The likeliest cause is a linear relation that does not hold for "
                "the target's state; see RELATION_CHECKS in fast_algebraic_attack.py."
            ) from error
        if enough:
            break
        if time_limit and (time.time() - start_time >= time_limit):
            log.warning("Time limit reached during substitution")
            break

    finalize()

    if isinstance(online_store, FilteringEqStore):
        solved_count = online_store.num_determined
    else:
        solved_count = online_store.num_eqs
    log.info("Variables solved by substitution: %d/%d", solved_count, num_vars)

    if time_limit and (time.time() - start_time >= time_limit):
        log.warning("Online phase timed out after %s", format_duration(time.time() - start_time))
        return None

    log.step("Solving")
    initial_state, _, _ = solver.solve(
        online_store, feedback_fn, output_fn, keystream,
        test_length=test_length,
    )
    return initial_state
