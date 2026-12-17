"""Delta: `BooleanANF.terms` is the list `monomials()` returns, no longer a frozenset kept on the polynomial.

Migration guarded: `terms` used to be a frozenset of frozensets of variables,
built from the bitsets the first time it was read and kept from then on, and
iterating a polynomial read that set, so one read of a large polynomial held
many times its memory for as long as it lived. The first `term in p` on a
large polynomial likewise built a table of its monomials and kept it. `terms`
and iteration now give the tuples of `monomials()`, in graded order, and keep
nothing, and a membership test searches the bitsets; `frozensets()` reads the
set of frozensets, and it and the table are kept only when asked for by name,
with `materialize("frozensets")` and `materialize()`. The new reads are
specified in spec_tests/BooleanLogic/test_boolean_anf.py
(`test_terms_and_iteration_read_what_monomials_lists`,
`test_reading_the_monomials_keeps_nothing_on_the_polynomial`,
`test_materialize_keeps_the_frozensets_that_frozensets_reads` and
`test_membership_is_the_same_whichever_form_is_kept`); this file only checks
that the old form of `terms` and the two things reads used to keep are gone.

Delete this file once the change is on main.
"""
from FRLab.BooleanLogic.BooleanANF import BooleanANF


def test_terms_is_no_longer_a_frozenset_of_frozensets():
    anf = BooleanANF([[0, 1], [2], []])

    assert not isinstance(anf.terms, frozenset)
    assert not any(isinstance(term, frozenset) for term in anf.terms)
    assert not any(isinstance(term, frozenset) for term in anf)


def test_reading_terms_no_longer_builds_the_set_it_used_to_keep():
    anf = BooleanANF([[i, i + 1] for i in range(100)])

    assert len(anf.terms) == 100
    assert anf._terms is None


def test_a_membership_test_no_longer_builds_the_table_it_used_to_keep():
    anf = BooleanANF([[i, i + 1] for i in range(100)])

    assert [3, 4] in anf
    assert anf._members is None
