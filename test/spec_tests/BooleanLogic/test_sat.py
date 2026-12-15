"""Sanity tests for SAT solving: satisfiable, unsatisfiable, solution correctness,
functional equivalence, and model enumeration.

SAT support is patched onto BooleanFunction via FRLab.BooleanLogic.SAT, which is
imported automatically when FRLab.BooleanLogic is loaded.
"""
import pytest
from pysat.solvers import Solver

from FRLab.BooleanLogic import AND, CONST, NOT, OR, SAT, VAR, XOR
from FRLab.BooleanLogic.SAT import (
    DEFAULT_SAT_SOLVER,
    _preferring_sat_solver,
    get_sat_solver,
    set_sat_solver,
    using_sat_solver,
)

# ── satisfiable / unsatisfiable ──────────────────────────────────────────────

def test_sat_var_is_satisfiable():
    """VAR(0) is satisfiable — set x0 = True."""
    result = VAR(0).sat()
    assert result is not None
    assert result[0] is True

def test_sat_const_one_is_satisfiable():
    """CONST(1) is always true; sat() should return a (possibly empty) assignment."""
    result = CONST(1).sat()
    assert result is not None

def test_sat_const_zero_is_unsatisfiable():
    """CONST(0) is always false."""
    result = CONST(0).sat()
    assert result is None

def test_sat_contradiction_unsatisfiable():
    """AND(x0, NOT(x0)) is a contradiction."""
    result = AND(VAR(0), NOT(VAR(0))).sat()
    assert result is None

def test_sat_tautology_satisfiable():
    """OR(x0, NOT(x0)) is always true."""
    result = OR(VAR(0), NOT(VAR(0))).sat()
    assert result is not None

def test_sat_conjunction_requires_all_true():
    """AND(x0, x1, x2) is satisfiable only when all three variables are True."""
    fn = AND(VAR(0), VAR(1), VAR(2))
    sol = fn.sat()
    assert sol is not None
    assert sol.get(0) is True
    assert sol.get(1) is True
    assert sol.get(2) is True

def test_sat_solution_satisfies_function():
    """The assignment returned by sat() actually evaluates the function to 1."""
    fn = AND(VAR(0), OR(VAR(1), VAR(2)))
    sol = fn.sat()
    assert sol is not None
    # Build a state vector; unmentioned variables default to 0
    state = [int(sol.get(i, False)) for i in range(3)]
    assert fn.eval(state) == 1

def test_sat_solution_satisfies_xor():
    """XOR(x0, x1) solution correctly evaluates to 1."""
    fn = XOR(VAR(0), VAR(1))
    sol = fn.sat()
    assert sol is not None
    state = [int(sol.get(i, False)) for i in range(2)]
    assert fn.eval(state) == 1


# ── functional equivalence ───────────────────────────────────────────────────

def test_functionally_equivalent_self():
    """Every function is equivalent to itself."""
    fn = XOR(AND(VAR(0), VAR(1)), VAR(2))
    assert fn.functionally_equivalent(fn)

def test_functionally_equivalent_anf_round_trip():
    """A function converted to ANF and back is functionally equivalent to the original."""
    from FRLab.BooleanLogic import BooleanANF
    fn = XOR(AND(VAR(0), VAR(1)), VAR(2), CONST(1))
    fn2 = BooleanANF.from_BooleanFunction(fn).to_BooleanFunction()
    assert fn.functionally_equivalent(fn2)

def test_functionally_not_equivalent():
    """XOR(x0, x1) and AND(x0, x1) are not equivalent."""
    f = XOR(VAR(0), VAR(1))
    g = AND(VAR(0), VAR(1))
    assert not f.functionally_equivalent(g)


# ── model enumeration ────────────────────────────────────────────────────────

def test_enum_models_xor_two_solutions():
    """XOR(x0, x1) has exactly two satisfying assignments: (0,1) and (1,0)."""
    fn = XOR(VAR(0), VAR(1))
    models = list(fn.enum_models())
    assert len(models) == 2
    for sol in models:
        state = [int(sol.get(i, False)) for i in range(2)]
        assert fn.eval(state) == 1

def test_enum_models_and_one_solution():
    """AND(x0, x1) over two bits has exactly one satisfying assignment: (1,1)."""
    fn = AND(VAR(0), VAR(1))
    models = list(fn.enum_models())
    assert len(models) == 1
    assert models[0].get(0) is True
    assert models[0].get(1) is True

def test_enum_models_all_satisfy():
    """Every enumerated model actually satisfies the function."""
    fn = OR(VAR(0), VAR(1), VAR(2))
    for sol in fn.enum_models():
        state = [int(sol.get(i, False)) for i in range(3)]
        assert fn.eval(state) == 1


def test_functionally_equivalent_gives_one_answer_with_any_solver():
    """The solver is a choice of speed: the answer is the same with each.

    x0 x1 + x0 x2 = x0 (x1 + x2) over GF(2), and neither equals x0 x1.
    """
    f = XOR(AND(VAR(0), VAR(1)), AND(VAR(0), VAR(2)))
    g = AND(VAR(0), XOR(VAR(1), VAR(2)))
    for solver_name in ("cadical195", "minisat22", "glucose4"):
        with using_sat_solver(solver_name):
            assert f.functionally_equivalent(g)
            assert not f.functionally_equivalent(AND(VAR(0), VAR(1)))


# ── which solver answers ─────────────────────────────────────────────────────
# One setting chooses the solver for every SAT call that names none. In order:
# the innermost `using_sat_solver` block, then `set_sat_solver`, then what the
# calling part of the library prefers, then DEFAULT_SAT_SOLVER.

def test_the_solver_setting_is_read_in_order_of_precedence():
    """A block overrides the process setting, which overrides a library preference."""
    assert get_sat_solver() == DEFAULT_SAT_SOLVER

    with _preferring_sat_solver("minisat22"):
        assert get_sat_solver() == "minisat22"

        # blocks nest, the innermost first
        with using_sat_solver("glucose4"):
            assert get_sat_solver() == "glucose4"
            with using_sat_solver("cadical153"):
                assert get_sat_solver() == "cadical153"
            assert get_sat_solver() == "glucose4"
        assert get_sat_solver() == "minisat22"

        try:
            set_sat_solver("glucose3")
            assert get_sat_solver() == "glucose3"
            with using_sat_solver("glucose4"):
                assert get_sat_solver() == "glucose4"
        finally:
            # the setting is the process's: put it back for the tests that follow
            set_sat_solver(None)
        assert get_sat_solver() == "minisat22"

    assert get_sat_solver() == DEFAULT_SAT_SOLVER


def test_the_solver_setting_rejects_a_name_pysat_does_not_know():
    """A misspelt solver fails where it is set, not at the next SAT call."""
    with pytest.raises(ValueError, match="no-such-solver"):
        set_sat_solver("no-such-solver")
    with pytest.raises(ValueError, match="no-such-solver"), using_sat_solver("no-such-solver"):
        pass

    assert get_sat_solver() == DEFAULT_SAT_SOLVER


def test_sat_calls_use_the_setting_unless_they_name_a_solver(monkeypatch):
    """`sat`, `enum_models` and `functionally_equivalent` create the solver the setting names.

    The solvers are recorded as they are created. A `solver_name` argument is
    for that one call and wins over the setting.
    """
    created = []
    monkeypatch.setattr(
        SAT, "Solver",
        lambda name, **options: created.append(name) or Solver(name=name, **options),
    )

    f = XOR(VAR(0), VAR(1))
    f.sat()
    list(f.enum_models())
    f.functionally_equivalent(VAR(0))
    assert created == [DEFAULT_SAT_SOLVER] * 3

    created.clear()
    with using_sat_solver("minisat22"):
        f.sat()
        list(f.enum_models())
        f.functionally_equivalent(VAR(0))
        f.sat(solver_name="glucose4")
        list(f.enum_models(solver_name="glucose4"))
    assert created == ["minisat22"] * 3 + ["glucose4"] * 2


# ── the encoding's clause list, and the hand-off to the solver ────────────────

def test_tseytin_keeps_one_copy_of_each_clause_in_first_emitted_order():
    """A clause emitted twice appears once, where it was first emitted.

    AND(x, x) on wires x = 2, out = 3 emits `(-2, -2, 3)`, then `(2, -3)` once
    for each argument, so the second `(2, -3)` is dropped. Threading a second
    function over the same node emits the node's clauses again, and they are
    dropped too: the list grows only by the new node's clauses.
    """
    x = VAR(0)
    twice = AND(x, x)
    clauses, node_labels, variable_labels = twice.tseytin()
    # (1,) pins the constant wire; x is wire 2 and the gate's result wire 3
    assert clauses == [(1,), (-2, -2, 3), (2, -3)]
    assert twice.tseytin_clauses(node_labels) == [(-2, -2, 3), (2, -3)]

    # NOT(twice) takes wire 4: its two clauses follow, and nothing is repeated
    threaded, _, _ = NOT(twice).tseytin(clauses, node_labels, variable_labels)
    assert threaded == [(1,), (-2, -2, 3), (2, -3), (-4, -3), (4, 3)]


def test_sat_calls_leave_nothing_in_pysat_variable_pool():
    """Solving, enumerating and comparing add nothing to pysat's process-wide variable pool.

    A pysat `CNF` records the variables it uses as an interval in
    `Formula._vpool`, a list kept for the whole process and sorted again on
    every addition, so a solver call that built one would cost more with each
    call made before it. The clauses go to the solver as a plain list instead.
    The functions below use different numbers of variables on purpose: equal
    intervals replace one another, so only differing ones accumulate.
    """
    from pysat.formula import Formula

    pool = Formula._vpool[Formula._context]._occupied
    before = list(pool)

    for width in range(2, 9):
        f = XOR(*[AND(VAR(i), VAR(i + 1)) for i in range(width)])
        assert f.sat() is not None
        assert not f.functionally_equivalent(VAR(0))
    assert sum(1 for _ in XOR(VAR(0), VAR(1)).enum_models()) == 2

    assert list(pool) == before
