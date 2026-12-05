"""Delta: importing NumberTheory no longer runs its exploratory search.

Migration guarded: importing FRLab.Tools.AlgClosure.NumberTheory used to start
a 128-bit primitive-polynomial search at module level and never return; that
search now runs only when the module is run as a script. The module's
behavior is specified in spec_tests/Tools/test_number_theory.py, which imports
it; this file only checks that the search's module-level names are gone.

Delete this file once the change is on main.
"""
import FRLab.Tools.AlgClosure.NumberTheory as number_theory


def test_importing_the_module_does_not_run_its_exploratory_search():
    """The search bound `base` and `x` at module level; they must not exist."""
    assert not hasattr(number_theory, "base")
    assert not hasattr(number_theory, "x")
