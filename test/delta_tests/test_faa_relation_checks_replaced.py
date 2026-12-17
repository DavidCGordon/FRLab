"""Delta: the fast algebraic attack fits its linear relation to many states at once.

The offline phase used to fit the multiple's relation to one random state,
then check it against further random states until `RELATION_CHECKS` in a row
satisfied it, combining relations pairwise with `_combine` and checking each
with `_satisfies`, and raising after `MAX_RELATION_STATES` states. It now fits
`RELATION_STATES` states together with the multi-sequence Berlekamp-Massey
and keeps their joint relation. The new behavior is specified in
spec_tests/Cryptanalysis/test_attacks.py (the `_linear_relation` tests) and
spec_tests/Tools/test_berlekamp_massey.py ("Several sequences at once"); this
file only checks that the old names are gone.

Delete this file once the change is on main.
"""
from FRLab.Cryptanalysis.Attacks import fast_algebraic_attack


def test_the_relation_checks_are_gone():
    for name in ("RELATION_CHECKS", "MAX_RELATION_STATES", "_combine", "_satisfies"):
        assert not hasattr(fast_algebraic_attack, name)
