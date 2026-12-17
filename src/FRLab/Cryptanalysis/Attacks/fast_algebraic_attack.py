import random
import time
from dataclasses import dataclass

import numba
import numpy as np
from numba.core import types as nb_types

from FRLab import FeedbackRegister
from FRLab.Reporting import format_duration, get_logger

from FRLab.BooleanLogic import BooleanANF, BooleanFunction

from FRLab.Compilation import njit

from FRLab.FeedbackFunctions import FeedbackFunction

from FRLab.Tools.RegisterSynthesis.lfsrSynthesis import berlekamp_massey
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
# 1,024 states do). So unless the first state's relation reaches the profile's
# bound, the relation is the joint one of RELATION_STATES random states' sequences,
# fitted together bit-sliced: it misses a root only if none of them is "full"
# ("Checking the relation" in docs/theory/attacks/Algebraic Attacks.md).
RELATION_STATES = 512

# Without a profile nothing bounds the linear complexity, so the sequences are
# lengthened, from FIRST_RELATION_LENGTH bits and doubling, until the joint
# relation of one length is that of the next, or the fit is on 2 * 2**size bits.
FIRST_RELATION_LENGTH = 1024


def _linear_relation(size, sequences, bound=None):
    """A linear relation every state's sequence of the multiple satisfies, with high probability.

    ``sequences(states, count)`` returns the first ``count`` bits of the
    multiple's sequence from each state, one row per state. States are drawn
    uniformly at random.

    With a profile, ``bound`` is its upper bound on the linear complexity,
    which no sequence's exceeds, and each sequence is fitted on
    ``2 * bound + 256`` bits. The relation fitted to one state is kept at once
    if its length reaches ``bound``: it is then the minimal polynomial every
    state's sequence satisfies. Otherwise the relation is the joint one of
    `RELATION_STATES` states, the shortest all their sequences satisfy; if a
    fraction p of the states are not full, it fails to hold for every state
    with probability at most p ** RELATION_STATES. Without a profile, the
    joint relation is fitted to longer and longer sequences until it stops
    changing, or until it has been fitted on ``2 * 2**size`` bits, twice the
    most the linear complexity of a sequence of a register of that size can
    be.

    :return: The relation's length and its connection polynomial, in
        Berlekamp-Massey's convention.
    """
    log.step("Linear relation")
    first = random.getrandbits(size)

    # with a profile, one state's relation is kept if it reaches the bound
    if bound is not None:
        count = 2 * bound + 256
        linear_complexity, relation = berlekamp_massey(sequences([first], count)[0])
        if linear_complexity == bound:
            log.info("One state suffices: linear complexity at the profile's bound")
            return linear_complexity, relation

        log.info(
            "Linear complexity %d of one state is below the profile's bound %d: "
            "fitting %d states together", linear_complexity, bound, RELATION_STATES
        )

    states = [first] + [random.getrandbits(size) for _ in range(RELATION_STATES - 1)]
    if bound is not None:
        return berlekamp_massey(sequences(states, count))

    # each length's bits are drawn once, and its prefix gives the shorter fit;
    # a sequence of a register of `size` bits has linear complexity at most
    # 2**size, so a fit on twice that many bits is its minimal relation, and
    # the lengths stop once one has been made
    count = FIRST_RELATION_LENGTH
    bits = sequences(states, 2 * count)
    linear_complexity, relation = berlekamp_massey(bits[:, :count])
    while count < 2**(size + 1):
        longer = berlekamp_massey(bits)
        log.info("Joint linear complexity on %d bits: %d", 2 * count, longer[0])
        if longer[0] == linear_complexity and np.array_equal(longer[1], relation):
            break

        linear_complexity, relation = longer
        count *= 2
        if count < 2**(size + 1):
            bits = sequences(states, 2 * count)

    return linear_complexity, relation


def _compiled(feedback_fn, multiple):
    """Compile the update and the multiple, unless they are compiled already;
    return the multiple's handle. A handle that is kept is current: changing
    a function discards its compiled code."""
    if getattr(feedback_fn, "_compiled", None) is None:
        feedback_fn.compile()
    if getattr(multiple, "_compiled", None) is None:
        multiple.compile()
    return multiple._compiled


@njit
def _sequence(register, function, count):
    """The function's value on each of the register's next `count` states, its current one first."""
    return np.array([function(r) for r in register.run(count)], dtype=np.uint8)


@njit
def _sequences(states, function, count):
    """`_sequence` from each state of a batch register, one per row."""
    sequences = np.empty((count, len(states)), np.uint8)
    for t, r in enumerate(states.run(count)):
        function(r, out=sequences[t])
    return sequences.T


def _sequences_of(feedback_fn, multiple_compiled):
    """``sequences(states, count)`` for `_linear_relation`: the multiple's
    sequence from each state, the states clocked together as a batch."""
    def sequences(states, count):
        if len(states) == 1:
            # one state: a single register, which costs less per clock than a
            # batch of one
            return _sequence(FeedbackRegister(states[0], feedback_fn), multiple_compiled, count)[np.newaxis]

        size = feedback_fn.size
        matrix = np.array([[(state >> i) & 1 for i in range(size)] for state in states], dtype=np.uint8)
        return _sequences(FeedbackRegister(matrix, feedback_fn), multiple_compiled, count)
    return sequences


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
        multiple_compiled = _compiled(feedback_fn, multiple)

        linear_complexity, linear_relation = _linear_relation(
            feedback_fn.size, _sequences_of(feedback_fn, multiple_compiled), bound=max_LC)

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
            feedback_fn, annihilator, 2**feedback_fn.size, anf=True
        )

        # have to check ranks, since number of
        # variables isnt known ahead of time
        count_into_margin = 0
        total = None

        # the multiple's linear relation: max_LC isn't known, so the
        # sequences are lengthened until it stops changing
        linear_complexity, linear_relation = _linear_relation(
            feedback_fn.size, _sequences_of(feedback_fn, _compiled(feedback_fn, multiple)))
        curr_LC = linear_complexity

        # flip linear relation, due to dot product vs convolution
        linear_relation = linear_relation[::-1]
        margin += linear_complexity
        log.info("Linear complexity of the multiple: %d", curr_LC)

    log.step("Generating equations")
    found = log.progress("Equations found", total=total, unit="eq")

    # main equation loop
    for t, ann_eq in enumerate(eq_gen): # type: ignore  (to narrow types correctly)
        ann_eq: BooleanANF | np.ndarray[tuple[int],np.dtype[np.uint8]]

        # don't generate equations for initialization rounds
        if t < init_rounds: continue

        annihilator_eqs.insert_equation(ann_eq, identifier = t)
        found.update_to(annihilator_eqs.num_eqs)
        if found.shown and total is None:
            found.set_status(f"of {annihilator_eqs.num_vars} monomials so far, plus {margin} margin")

        if time_limit and (time.time() - start_time >= time_limit):
            found.close()
            log.warning(
                "Time limit reached after %s, with %d equations",
                format_duration(time.time() - start_time), annihilator_eqs.num_eqs
            )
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

    # row i is the equation at clock init_rounds + i, and the keystream runs
    # from clock 0: pair each row with its own clock's bit; the solver checks
    # candidates against the whole keystream, from clock 0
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
                "the target's state; see RELATION_STATES in fast_algebraic_attack.py."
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
