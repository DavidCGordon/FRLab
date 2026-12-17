"""Polynomials over GF(2) in algebraic normal form, over variables of any hashable type.

A `BooleanANF` reads as its monomials in graded order, each the tuple of its
variables (`monomials()`, and `terms`, which is the same read). It holds each
monomial as a **bitset**, so that the product of two monomials is their OR,
in one of two tiers chosen by the number of monomials:

- up to `SMALL_TERMS` monomials, a frozenset whose sums and products are set
  operations in C, since a compiled kernel costs about a microsecond to call
  from Python, more than a whole operation on a few monomials. Over int
  variables from 0 to `INDEX_LIMIT - 1` (state bits, the common case) it is a
  frozenset of Python ints, variable $`v`$ at bit $`v`$; over any other
  variables it is a frozenset of frozensets of the variables.
- above it, the graded arrays of `BooleanLogic/GradedANF.py`, rows of 64-bit
  words whose arithmetic runs in compiled numba kernels, over a **space** of
  the polynomial's own: bit $`i`$ of a row is the variable whose key is
  `space[i]`, the keys sorted and each used by some monomial. A variable
  equal to an int from 0 to `NAMED_KEYS - 1` has that int as its key; any
  other variable's key is `NAMED_KEYS` plus its index in `_NAMES`, one map
  shared by every ANF in the process. Two polynomials are combined over the union of their spaces,
  in the same compiled call (`spaced_add`, `spaced_multiply`), so a
  polynomial's width is the number of variables it uses, however large the
  variables or however many others the process has seen.

Each polynomial has exactly one of these forms, fixed by its monomials alone
(an operation's result is put in its form), so two ANFs are equal exactly when
their forms are, with no conversion. Reading the monomials decodes the
bitsets each time and keeps nothing, and `term in p` searches them.
`materialize()` is the one call that keeps something, for as long as the
polynomial lives: by default a table of the monomials as Python ints, in which
`term in p` is one hash lookup, and with `"frozensets"` the monomials as a
frozenset of frozensets, which is larger, a little faster to look up in, and
what `frozensets()` then returns without decoding it again.
"""
import json
import sys
import threading
from collections.abc import Hashable, Iterable, Iterator
from itertools import chain, repeat
from typing import Any, Self

import numpy as np

from FRLab import Threads
from FRLab.JSON_Serialization import Serializable

from FRLab.BooleanLogic.BooleanFunction import BooleanFunction
from FRLab.BooleanLogic.FunctionInputs import CONST, VAR
from FRLab.BooleanLogic.Gates import AND, XOR
from FRLab.BooleanLogic.GradedANF import (
    Variables,
    _rows_of,
    integers_of,
    keys_of,
    remap,
    spaced_add,
    spaced_add_rows,
    spaced_find,
    spaced_from_keys,
    spaced_from_rows,
    spaced_multiply,
    spaced_multiply_on_threads,
    spaced_multiply_rows,
)


def _encode_variable(variable: Any) -> Any:
    """Write an ANF variable in JSON-compatible form.

    Variables are hashable, so a JSON list can never be a variable itself; that
    leaves lists free to stand for tuples, which is how tuple variables (such as
    monomials used as variables) are written.

    :param variable: The variable.
    :type variable: Any
    :raises TypeError: If the variable is not a JSON scalar or a tuple of them.
    :return: The variable as a JSON value.
    :rtype: Any
    """
    if isinstance(variable, tuple):
        return [_encode_variable(v) for v in variable]
    if variable is None or isinstance(variable, (bool, int, float, str)):
        return variable
    raise TypeError(
        f"cannot write a BooleanANF variable of type {type(variable).__name__} to JSON: "
        f"variables must be ints, strings, floats, bools, None, or tuples of those"
    )

def _decode_variable(value: Any) -> Any:
    """Inverse of `_encode_variable`: lists are read back as tuples."""
    if isinstance(value, list):
        return tuple(_decode_variable(v) for v in value)
    return value


# An int variable below this is its own bit in a small ANF's bitsets: a
# monomial of such variables is a Python int of at most this many bits.
INDEX_LIMIT = 4096

# A variable equal to an int from 0 to NAMED_KEYS - 1 has that int as its key in
# a space; any other variable's key is NAMED_KEYS plus its index in `_NAMES`,
# so that the keys of int variables sort as the ints do and every key fits an
# int64. The limit is the modulus of Python's numeric hash ($`2^{61} - 1`$):
# below it an int is its own hash, and every number equal to it has that hash,
# so `hash(v) == v` finds the int a variable equals, whatever its type (`_key`).
NAMED_KEYS = sys.hash_info.modulus

# Every variable that equals no int from 0 to NAMED_KEYS - 1, in the order first seen.
_NAMES = Variables()
# Held while a variable is looked up in `_NAMES` and added if it is new: two
# threads that meet a new variable at once would each give it an index, and
# polynomials holding its two keys would not cancel.
_NAMING = threading.Lock()
# Held while a sum that was not yet merged is given its merged form
# (`_settle`), so that of the threads that merged it one gives it the form.
_SETTLING = threading.Lock()

# The bit of each int variable below INDEX_LIMIT, and the key of every
# variable seen so far. Being dicts, they find a variable by equality, as a
# frozenset does: True is the variable 1, and 3.0 the variable 3.
_BIT = {i: 1 << i for i in range(INDEX_LIMIT)}
_KEYS: dict[Hashable, int] = {i: i for i in range(INDEX_LIMIT)}

# The most monomials an ANF holds as a frozenset, and the most pairs a product
# of two such ANFs forms in Python; beyond either, the graded arrays and their
# compiled kernels are faster (docs/architecture/boolean-logic/Graded ANF.md §3).
SMALL_TERMS = 32
SMALL_PAIRS = 128

# A sum whose larger operand has this many monomials is left unmerged
# (`BooleanANF._pending_sum`); below it, merging at once costs less than the
# 1 to 2 µs of keeping and later merging the runs (about 1.4 ns a row).
UNMERGED_FROM = 1024
# The small terms a sum not yet merged notes before summing them in one call
# (`_pending_sum`): the call's fixed cost is then shared among them. Adding
# 100,000 one-monomial terms takes 0.69 µs each at 64, 0.49 µs at 1,024 and
# 0.49 µs at 4,096.
LOOSE_TERMS = 1024

# A product of this many pairs of monomials is cut into sub-products that run
# on threads, when `FRLab.set_num_threads` allows more than one
# (`GradedANF.multiply_on_threads`). It is where two threads save a quarter
# of the time: 65,536 pairs take 2.68 ms on one thread, 1.98 ms on 2 and
# 1.35 ms on 4. Below it threads still gain, but less for the cores they
# take (32,400 pairs: 1.17 ms, 0.97 ms and 0.66 ms), down to a tenth at
# 16,384 pairs (0.71 ms, 0.64 ms and 0.64 ms) and a loss at 10,000 (0.32 ms,
# 0.44 ms and 0.39 ms). A product with a single monomial is never cut: it keeps
# most of the order as it is (`multiply_monomial`), and 283,697 monomials
# times one take 3.9 ms on one thread and 5.1 ms cut for 16.
THREADED_FROM_PAIRS = 1 << 16


def _key(variable: Hashable) -> int:
    """The key of a variable in a space, given the next free index in `_NAMES` if it is new.

    Variables that are equal are one variable, as in a frozenset, so they
    must have one key: `5000`, `5000.0`, `Fraction(5000)` and `np.int64(5000)`
    all have the key 5000, which a list of ints is given without being looked
    up (`_of_term_lists`). Equal numbers have equal hashes and an int below
    `NAMED_KEYS` is its own hash, so the int a variable equals, if any, is its hash.
    """
    key = _KEYS.get(variable)
    if key is None:
        index = hash(variable)
        if 0 <= index < NAMED_KEYS and variable == index:
            key = index
        else:
            with _NAMING:
                key = NAMED_KEYS + _NAMES.index(variable)

        # a second thread that got here with the variable writes the same key
        _KEYS[variable] = key

    return key


def _known_key(variable: Hashable) -> int | None:
    """The key of a variable, as `_key` gives it, or None for a variable that has no key yet.

    A membership test asks with this: a variable no polynomial has had is in
    no monomial, and asking about it must not give it a key.
    """
    key = _KEYS.get(variable)
    if key is None:
        index = hash(variable)
        if 0 <= index < NAMED_KEYS and variable == index:
            return index

    return key


def _keys(variables: list[Hashable]) -> list[int]:
    """The key of each variable, as `_key` gives them."""
    try:
        return list(map(_KEYS.__getitem__, variables))
    except KeyError:
        return [_key(v) for v in variables]


def _variable(key: int) -> Hashable:
    """The variable whose key this is."""
    return key if key < NAMED_KEYS else _NAMES.names[key - NAMED_KEYS]


def _bits(monomial: int) -> list[int]:
    """The indices set in a bitset, in increasing order."""
    bits = []
    while monomial:
        low = monomial & -monomial
        bits.append(low.bit_length() - 1)
        monomial ^= low
    return bits


def _small_product(
    a: frozenset,
    b: frozenset
) -> frozenset:
    """The product of two sums of monomials, each pair joined (bitsets ORed or frozensets united), equal products cancelling in pairs."""
    product = set()
    for x in a:
        for y in b:
            monomial = x | y
            if monomial in product:
                product.remove(monomial)
            else:
                product.add(monomial)

    return frozenset(product)


# The constant 1 as the bitsets of its monomials: the empty monomial, no bit set.
_ONE_BITS = frozenset({0})


def _times(
    product: "frozenset[int] | BooleanANF",
    image: "BooleanANF"
) -> "frozenset[int] | BooleanANF":
    """`product` times `image`, in `BooleanANF.compose`: as bitsets over int variables while both are and their pairs are few enough to multiply in Python, otherwise as a `BooleanANF`."""
    if type(product) is frozenset:
        theirs = image._small
        if theirs is not None and len(product) * len(theirs) <= SMALL_PAIRS:
            return _small_product(product, theirs)
        product = _of_ints(product)
    return product & image


def _split(
    flat: list,
    offsets: list[int]
) -> frozenset[frozenset]:
    """The monomials whose variables are `flat[offsets[r]:offsets[r + 1]]`."""
    return frozenset(map(frozenset, map(flat.__getitem__, map(slice, offsets[:-1], offsets[1:]))))


class _Fallback(Exception):
    """Terms that a fast constructor does not take, built term by term instead."""


# Terms that are iterables of variables, never the constant shortcuts True or 1.
_COLLECTIONS = (list, tuple, set, frozenset)

# `BooleanANF._lead` before the lead term is found (None is the lead of 0).
_NOT_FOUND = object()

# What a sum not yet merged lacks until it is read (`BooleanANF.__getattr__`).
_SETTLED = frozenset({"_small", "_large", "_terms"})


class BooleanANF(Serializable):
    """A polynomial over GF(2) in algebraic normal form: a sum of monomials, each a product of variables.

    The variables may be any hashable objects. The monomials read as
    `monomials()`, tuples of variables in graded order with the constant 1
    the empty tuple, and `terms` and iteration give the same; `term in p`
    tests for one. The polynomial is held as bitsets, as the module docstring
    describes, and no read keeps anything else on it. `frozensets()` gives
    the monomials as a frozenset of frozensets. `materialize()` keeps a table
    that makes `term in p` one hash lookup, and `materialize("frozensets")`
    keeps the frozenset of frozensets, for `in` and for `frozensets()`.
    """
    # The form: a small ANF over int variables holds `_small`; a small ANF
    # over other variables holds only `_terms`; a large ANF holds `_large`,
    # its graded arrays `(terms, starts, space)` as the compiled kernels take
    # and return them. The others are None, except that
    # `materialize("frozensets")` gives an ANF of either bitset form its
    # `_terms` as well.
    _small: frozenset[int] | None
    _large: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    _terms: frozenset[frozenset[Any]] | None
    # A sum not yet merged (`_pending_sum`) holds `(runs, loose, noted)`, the
    # settled ANFs whose sum it is: the large ones in the tuple `runs`, and
    # the `noted` small ones added since in `loose`, a linked list
    # `(term, the earlier ones)` ending in None. It has none of the three
    # attributes above until it is read. The three parts are one attribute
    # so that a thread reads them together, whatever another thread that is
    # reading the sum, and so merging it, does meanwhile.
    _pending: tuple[tuple["BooleanANF", ...], tuple["BooleanANF", Any] | None, int] | None = None
    # The lead term, once `_lead_term` has found it.
    _lead: frozenset[Any] | None | object = _NOT_FOUND
    # Of a large ANF, once `materialize()` has built them (`_members`).
    _members: tuple[frozenset[int], dict[Hashable, int]] | None = None

    @classmethod
    def _convert_iterable_term(cls,
        term: Iterable[Any] | bool | int
    ) -> frozenset[Any] | None:
        """Helper function converts a variety of iterables into a common form (frozensets)

        Any iterable of hashable objects will be converted using a `frozenset()` call. There are
        some checks for specific values which will be interpreted as either logical 1 (represented
        in the BooleanANF class as an empty frozenset) or a logical 0 (represented by returning
        None). These checks enable constructing a BooleanANF in a more flexible and readible way.
        The behaviour of the function is as follows:

        Will return `frozenset()` (logical True) if and only if `term` is:
         - An empty iterable, which converts naturally to an empty frozenset()
         - The bool `True`
         - The int 1

        Will return `None` if and only if `term` is:
         - The bool False
         - The int 0

        Anything else will be cast to frozenset, and an error will be raised if that conversion fails

        :param term: The term to be converted. Any iterable of hashable objects, as well as
            specific int and bool representations for the constant term.
        :type term: Iterable[Any] | bool | int
        :raises TypeError: if term is passed which does not match the special exceptions, and
            which is not able to be converted to frozenset,
        :return: a frozenset representing the term
        :rtype: frozenset[Any] | None
        """
        # exceptions for ease of use:
        if (term == False or term == 0):
            return None
        if (term == True or term == 1):
            return frozenset()

        try:
            # we can ignore type warning because we plan to catch error.
            return frozenset(term) # type: ignore
        except TypeError:
            raise TypeError( # thow better error.
                f"Unable to convert term {term!s} (of type {type(term)})  to frozenset."
            )

    def __init__(self,
        nested_iterable: Any = None,
        fast_init: bool = False
    ):
        """The sum of the given monomials; a monomial given twice cancels.

        :param nested_iterable: The monomials, each an iterable of variables,
            or True / 1 for the constant monomial (False / 0 are skipped);
            None for the zero polynomial.
        :type nested_iterable: Any
        :param fast_init: Whether `nested_iterable` is already a set of
            frozensets with no constant shortcuts, taken as it is.
        :type fast_init: bool
        """
        if nested_iterable is None:
            self._small, self._large, self._terms = _EMPTY, None, None
            return

        if fast_init:
            terms = nested_iterable if isinstance(nested_iterable, frozenset) else frozenset(nested_iterable)
            self._take(_of_terms(terms))
            return

        items = nested_iterable if type(nested_iterable) in (list, tuple) else list(nested_iterable)
        if len(items) > SMALL_TERMS:
            # many monomials: one compiled call (`_of_term_lists`)
            try:
                self._take(_of_term_lists(items))
                return
            except _Fallback:
                pass
        else:
            # a few monomials over int variables: their bitsets, in Python
            monomials = set()
            try:
                for term in items:
                    if type(term) not in _COLLECTIONS:
                        # a constant given as True or 1, or an iterator, which
                        # could not be read again if a later variable is no small int
                        raise _Fallback

                    monomial = 0
                    for v in term:
                        monomial |= _BIT[v]
                    if monomial in monomials:
                        monomials.remove(monomial)
                    else:
                        monomials.add(monomial)
            except (KeyError, TypeError, _Fallback):
                # a variable that is not a small int (or not hashable)
                pass
            else:
                self._small, self._large, self._terms = frozenset(monomials), None, None
                return

        # convert any nested iterable to proper set/frozenset format:
        collected = set()
        for term in items:
            new_term = BooleanANF._convert_iterable_term(term)
            if new_term is not None:
                collected ^= {new_term}
        self._take(_of_terms(frozenset(collected)))

    def _take(self, other: "BooleanANF") -> None:
        """Hold another ANF's form, as `__init__` builds the ANF in place."""
        self._small, self._large, self._terms = other._small, other._large, other._terms

    def _spaced(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The polynomial as graded arrays over a compact space, `(terms, starts, space)`, whichever form it has."""
        large = self._large
        if large is not None:
            return large

        small = self._small
        if small is not None:
            return spaced_from_rows(_rows_of(list(small), None))

        terms = self._terms
        flat = list(chain.from_iterable(terms))
        return spaced_from_keys(np.array(_keys(flat), np.int64), np.array(list(map(len, terms)), np.int64))

    def _numba_parts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What a compiled function holds of the ANF (`BooleanLogic/NumbaANF.py`)."""
        return self._spaced()

    @classmethod
    def _from_numba(cls,
        terms: np.ndarray,
        starts: np.ndarray,
        space: np.ndarray
    ) -> Self:
        """The ANF a compiled function returns, from the parts `_numba_parts` gave."""
        return _of_spaced((terms, starts, space))

    @property
    def terms(self) -> list[tuple[Any, ...]]:
        """The monomials in graded order, each the tuple of its variables: what `monomials()` returns.

        The list is decoded from the bitsets at every read, so code that reads
        it more than once keeps it in a variable.
        """
        return self.monomials()

    def materialize(self,
        form: str = "bitsets"
    ) -> None:
        """Build a form of the monomials to look them up in, and keep it on the polynomial.

        No read keeps anything on a polynomial, and `term in p` on a large
        one searches its rows, a compiled call for every test. Code that
        tests many terms, or reads the monomials as a set many times, asks
        here for one of two forms, which is built once and held for as long
        as the polynomial lives:

        - `"bitsets"`, the default: each monomial as one Python int, in a
          frozenset, with the bit of each variable. `term in p` is then one
          hash lookup. Nothing is built for a small polynomial, which is held
          as a frozenset already, or for one whose frozensets are kept.
        - `"frozensets"`: the monomials as a frozenset of frozensets of
          variables, the constant 1 the empty frozenset. `frozensets()` then
          returns the kept set, and `term in p` looks the term up in it. It
          takes about three times the memory of the bitsets, and is a little
          faster to look up in.

        :param form: Which form to keep, `"bitsets"` or `"frozensets"`.
        :type form: str
        :raises ValueError: `form` is neither of the two.
        """
        if form == "frozensets":
            if self._terms is None:
                self._terms = self.frozensets()
                # `in` reads the frozensets from now on
                self._members = None
            return

        if form != "bitsets":
            raise ValueError(f'form must be "bitsets" or "frozensets", not {form!r}')

        large = self._large
        if large is not None and self._terms is None and self._members is None:
            self._members = _members(large[0], large[2])

    def frozensets(self) -> frozenset[frozenset[Any]]:
        """The monomials as a frozenset of frozensets of variables, the constant 1 the empty frozenset.

        This is the form for set algebra on the monomials: to intersect two
        polynomials' monomials, or to subtract a set of variables from each.
        It is decoded from the bitsets at every call and not kept, unless
        `materialize("frozensets")` has built it, and then the kept set is
        returned.

        :return: The monomials.
        :rtype: frozenset[frozenset[Any]]
        """
        terms = self._terms
        if terms is not None:
            return terms

        small = self._small
        if small is not None:
            return frozenset(frozenset(_bits(m)) for m in small)
        return _decode(self._large[0], self._large[2])

    def monomials(self) -> list[tuple[Any, ...]]:
        """The monomials in graded order, each the tuple of its variables.

        The order is by degree, then, within a degree, a monomial is the
        larger when the highest variable that one has and the other lacks is
        its own. Variables are ordered by their keys: ints as ints, before
        every other variable, and other variables in the order they were first
        seen. Each tuple lists its variables in increasing order, so the
        constant monomial is `()`.

        Over int variables this is the order the Gröbner stores use, and the
        last monomial is `_lead_term()`. Over other variables it is not:
        `_lead_term` orders those as themselves (strings alphabetically), not
        by when they were first seen, so the two can name different monomials.

        :return: The monomials.
        :rtype: list[tuple[Any, ...]]
        """
        lists = self._int_lists()
        if lists is not None:
            return list(map(tuple, lists))

        large = self._large
        if large is not None:
            # the rows are in graded order over their keys already
            keys, offsets = keys_of(large[0], large[2])
            flat, offsets = list(map(_variable, keys.tolist())), offsets.tolist()
            return list(map(tuple, map(flat.__getitem__, map(slice, offsets[:-1], offsets[1:]))))

        keyed =[sorted(map(_key, term)) for term in self._terms]
        # within a degree, comparing the keys from the highest compares by the
        # highest key in which two monomials differ
        keyed.sort(key=lambda keys: (len(keys), keys[::-1]))
        return [tuple(map(_variable, keys)) for keys in keyed]

    def _int_lists(self) -> list[list[int]] | None:
        """Each monomial's variables, increasing, in graded order, when they are all ints; None otherwise."""
        small = self._small
        if small is not None:
            # the graded order of bitsets: by degree, then as integers (Graded ANF.md §1)
            return [_bits(m) for m in sorted(small, key=lambda m: (m.bit_count(), m))]

        large = self._large
        if large is None or large[2][-1] >= NAMED_KEYS:
            return None
        keys, offsets = keys_of(large[0], large[2])
        flat, offsets = keys.tolist(), offsets.tolist()
        return list(map(flat.__getitem__, map(slice, offsets[:-1], offsets[1:])))

    def _lead_term(self) -> frozenset[Any] | None:
        """The leading monomial in the graded order the Gröbner stores use; None for 0.

        The order compares degrees, then the variables sorted in decreasing
        order lexicographically. Over int variables, whose keys sort as the
        ints do, that is the order of the bitsets as `(degree, integer)`
        (docs/architecture/boolean-logic/Graded ANF.md §1), so the lead is
        read off the bitsets. Other variables are compared as themselves, so
        they must be comparable with one another (a polynomial over ints and
        strings together can raise `TypeError`), and the order is then not the
        one `monomials` lists them in. An ANF never changes, so its lead is
        found once and kept.
        """
        if self._lead is _NOT_FOUND:
            self._lead = self._find_lead_term()
        return self._lead

    def _find_lead_term(self) -> frozenset[Any] | None:
        """The leading monomial, as `_lead_term` gives it, found from the monomials."""
        small = self._small
        if small is not None:
            if not small:
                return None
            degree = max(m.bit_count() for m in small)
            return frozenset(_bits(max(m for m in small if m.bit_count() == degree)))

        large = self._large
        if large is None:
            return max(self._terms, key=lambda t: (len(t), sorted(t, reverse=True)), default=None)

        terms, starts, space = large
        if space[-1] < NAMED_KEYS:
            keys, _ = keys_of(terms[-1:], space)
            return frozenset(keys.tolist())
        # named variables sort as themselves: only the monomials of the top degree can lead
        return max(_decode(terms[starts[-2]:], space), key=lambda t: (len(t), sorted(t, reverse=True)))

    def compose(self, inputs: Any) -> "BooleanANF":
        """The polynomial with each variable `v` replaced by the polynomial `inputs[v]`.

        A variable that `inputs` does not hold (indexing it raises
        `LookupError`, or `TypeError`, as a list indexed by a string does)
        stays as it is, as in `BooleanFunction.compose`. A
        monomial is the product of its variables, so its image is the product
        of their images, and the polynomial's image is the sum of its
        monomials' images. The monomials are taken in lexicographic order of
        their variables' keys, so that consecutive monomials share a prefix
        of variables, and the product of a shared prefix is formed once.

        This is how a register's equations are clocked symbolically: if
        `p` gives a state bit at time $`t`$ as a polynomial in the bits at
        time 0, and `update[i]` gives bit $`i`$ at time 1, then
        `p.compose(update)` gives that bit at time $`t + 1`$.

        :param inputs: The image of each variable, indexed by the variable: a
            list or tuple for int variables, or a dict.
        :type inputs: Any
        :return: The composed polynomial.
        :rtype: BooleanANF
        """
        lists = self._int_lists()
        if lists is None:
            keyed = sorted(tuple(sorted(map(_key, term))) for term in self.frozensets())
        else:
            # int variables are their own keys, and each list is increasing already
            keyed = sorted(map(tuple, lists))

        # each variable's image, by key, looked up once
        images: dict[int, BooleanANF] = {}

        # the products of the current monomial's prefixes, one for each
        # variable; a product of few enough pairs is formed in Python and
        # kept as its bitsets (`_times`), and those products are summed as
        # one set, each monomial toggled in or out, the others through `^`
        prefix_keys: list[int] = []
        prefix_products: list[frozenset[int] | BooleanANF] = []
        loose: set[int] = set()
        total = _ZERO

        for term in keyed:
            # the prefix this monomial shares with the one before
            shared = 0
            limit = min(len(term), len(prefix_keys))
            while shared < limit and term[shared] == prefix_keys[shared]:
                shared += 1
            del prefix_keys[shared:], prefix_products[shared:]

            # extend the shared prefix's product by the variables after it
            product = prefix_products[-1] if prefix_products else _ONE_BITS
            for key in term[shared:]:
                image = images.get(key)
                if image is None:
                    variable = _variable(key)
                    try:
                        image = inputs[variable]
                    except (LookupError, TypeError):
                        image = BooleanANF([[variable]])
                    if not isinstance(image, BooleanANF):
                        raise TypeError(
                            f"the image of variable {variable!r} is a {type(image).__name__}, "
                            "not a BooleanANF"
                        )
                    images[key] = image

                product = _times(product, image)
                prefix_keys.append(key)
                prefix_products.append(product)

            if type(product) is frozenset:
                loose ^= product
            else:
                total = total ^ product

        if loose:
            total = total ^ _of_ints(frozenset(loose))
        return total

    def degree(self) -> int:
        """Compute the algebraic degree of the ANF expression.

        The degree is the largest number of variables in a monomial, 0 for a
        constant.

        :return: The algebraic degree of the function
        :rtype: int
        """
        small = self._small
        if small is not None:
            return max((m.bit_count() for m in small), default=0)

        large = self._large
        if large is not None:
            # `starts` has an entry for each degree up to the largest, and one for the end
            return large[1].shape[0] - 2
        return max((len(t) for t in self._terms), default=0)

    # BooleanANF Operations:
    # ADD and XOR
    def __xor__(self, other: "BooleanANF") -> "BooleanANF":
        """Compute the BooleanANF corresponding to the XOR of two BooleanANFs

        This is also equivalent to `__add__(self, other)`: the monomials in
        exactly one of the two.

        :param other: the other BooleanANF involved in the operation
        :type other: BooleanANF
        :return: the XOR of the two BooleanANFs
        :rtype: BooleanANF
        """
        if self._pending is not None or other._pending is not None:
            return self._pending_sum(other)

        mine, theirs = self._small, other._small
        if mine is not None and theirs is not None:
            return _of_ints(mine ^ theirs)
        if self._large is None and other._large is None:
            return _of_terms(self.frozensets() ^ other.frozensets())

        if len(self) >= UNMERGED_FROM or len(other) >= UNMERGED_FROM:
            return self._pending_sum(other)
        return _sum(self, other) if mine is None else _sum(other, self)

    __add__ = __xor__

    def _pending_sum(self, other: "BooleanANF") -> "BooleanANF":
        """The sum, left unmerged: the operands' runs and small terms, merged when the sum is read.

        A sum is held as a stack of settled ANFs, largest at the bottom (its
        runs), and the small ANFs added since. A small term is only noted, at
        the head of a linked list, so that adding one costs the same however
        many there are. Once `LOOSE_TERMS` are noted they are summed in one
        call and pushed onto the runs, as a larger operand is, and then the
        top two runs are merged while the top is at least half the size of
        the one below. A monomial is then merged about log2 of the number of
        monomials times in all, where merging every sum copies all of it each
        time. Everything is merged into one when the sum is read (`_settle`).
        Neither the runs nor the list ever change, so a sum and every sum
        built on it share them.
        """
        pending, term = self._pending, other
        if pending is None:
            pending, term = other._pending, self

        # a small term added to a sum not yet merged is only noted, while fewer
        # than LOOSE_TERMS are
        if (pending is not None and term._pending is None and term._large is None
                and pending[2] < LOOSE_TERMS):
            anf = _new_anf(BooleanANF)
            anf._pending = (pending[0], (term, pending[1]), pending[2] + 1)
            return anf

        # otherwise the smaller operand's runs and small terms go on top of the larger's
        base, top = (self, other) if self._size() >= other._size() else (other, self)
        runs, loose, noted = base._as_runs()
        top_runs, top_loose, top_noted = top._as_runs()
        while top_loose is not None:
            term, top_loose = top_loose
            loose = (term, loose)
        noted += top_noted

        if noted >= LOOSE_TERMS:
            gathered = _gathered(loose)
            if gathered._large is not None:
                runs, loose, noted = _pushed(runs, gathered), None, 0
            else:
                loose, noted = (gathered, None), 1
        if top_runs:
            runs = _pushed(runs, _merged(top_runs))

        if len(runs) == 1 and loose is None:
            return runs[0]
        anf = _new_anf(BooleanANF)
        anf._pending = (runs, loose, noted)
        return anf

    def _size(self) -> int:
        """The number of monomials, or for a sum not yet merged the most it may have."""
        pending = self._pending
        if pending is None:
            return len(self)
        return sum(map(len, pending[0])) + SMALL_TERMS * pending[2]

    def _as_runs(self) -> tuple[tuple["BooleanANF", ...], tuple["BooleanANF", Any] | None, int]:
        """The runs, the linked list of small ANFs and their number, whose sum the polynomial is."""
        pending = self._pending
        if pending is not None:
            return pending
        if self._large is None:
            return (), (self, None), 1
        return (self,), None, 0

    def _settle(self) -> None:
        """Merge the runs and small terms of a sum into the one form every polynomial has.

        Threads that read one sum at the same time may each merge it; the
        first to finish gives the sum its form, and the others' copies, equal
        to it, are dropped.
        """
        pending = self._pending
        if pending is None:
            return

        runs, loose, _ = pending
        settled = _merged(runs)
        if loose is not None:
            settled = _sum(settled, _gathered(loose))

        with _SETTLING:
            if self._pending is not None:
                # the merged state is written before the pending one is
                # dropped, so a reader never sees neither
                self._take(settled)
                del self._pending

    def __getattr__(self, name: str) -> Any:
        # reached only for an attribute the instance lacks: a sum not yet
        # merged lacks its state until it is read, and reading it merges
        if name in _SETTLED:
            self._settle()
            if name in self.__dict__:
                return self.__dict__[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    # MUL and AND (can make an BooleanANF very large, use w/ caution)
    def __and__(self, other: "BooleanANF") -> "BooleanANF":
        """Compute the BooleanANF corresponding to the AND of two BooleanANFs

        This is also equivalent to `__mul__(self, other)`. Every pair of
        monomials multiplies to their union, and products occurring an even
        number of times cancel.

        :param other: the other BooleanANF involved in the operation
        :type other: BooleanANF
        :return: the AND of the two BooleanANFs
        :rtype: BooleanANF
        """
        mine, theirs = self._small, other._small
        if mine is not None and theirs is not None and len(mine) * len(theirs) <= SMALL_PAIRS:
            return _of_ints(_small_product(mine, theirs))
        if self._large is None and other._large is None and len(self) * len(other) <= SMALL_PAIRS:
            return _of_terms(_small_product(self.frozensets(), other.frozensets()))

        # more than one thread allowed and enough pairs: sub-products on the pool
        # (`THREADED_FROM_PAIRS`)
        threads = Threads.get_num_threads()
        if threads > 1 and len(self) * len(other) >= THREADED_FROM_PAIRS and min(len(self), len(other)) > 1:
            (a_terms, _, a_space), (b_terms, _, b_space) = self._spaced(), other._spaced()
            return _of_spaced(spaced_multiply_on_threads(
                a_terms, a_space, b_terms, b_space, Threads.pool(), threads
            ))

        if (
            (theirs is not None and self._large is not None)
            or (mine is not None and other._large is not None)
        ):
            # a few monomials over small ints meet the large one's arrays in one call
            large, few = (self._large, theirs) if theirs is not None else (other._large, mine)
            if few:
                return _of_spaced(spaced_multiply_rows(*large, _rows_of(list(few), None)))
            return _ZERO
        return _of_spaced(spaced_multiply(*self._spaced(), *other._spaced()))

    __mul__ = __and__

    # add an inverter operation
    def __invert__(self) -> "BooleanANF":
        """Invert a BooleanANF by XORing with logical one (empty frozenset)

        :return: The inverted ANF
        :rtype: BooleanANF
        """
        return self ^ _ONE

    # use a pretty print for __str__, generic object for repr:
    def __str__(self) -> str:
        """Convert a booleanANF into a simplified string representation

        Each term is grouped by parentheses, and comma-separated. Terms with
        only one variable omit the parentheses to save space.

        :return: A string representation of the function
        :rtype: str
        """
        string_beginning = ""
        term_strings = []
        for term in self.monomials():
            if len(term) == 0:
                string_beginning = "True,"
            elif len(term) == 1:
                term_strings.append(repr(term[0]) + ",")
            else:
                #if the internal objects have an order, sort terms.
                try:
                    term_strings.append("(" + ",".join(repr(t) for t in sorted(term)) + "),")
                except TypeError:
                    term_strings.append("(" + ",".join(repr(t) for t in term) + "),")

        #sort string terms, and print vaguely by size
        return string_beginning + "".join(sorted(term_strings, key = lambda x: len(x)))[:-1]

    # Generic container methods
    def __len__(self) -> int:
        """Return the number of terms in the BooleanANF

        :return: the number of terms in the BooleanANF
        :rtype: int
        """
        small = self._small
        if small is not None:
            return len(small)

        large = self._large
        if large is not None:
            return large[0].shape[0]
        return len(self._terms)

    def __eq__(self,other: object) -> bool:
        """Determine if two BooleanANFs are equal.

        Each polynomial has one form (module docstring), so two ANFs are equal
        exactly when their forms are. Because ANF is a normal
        form, this also implies that the two BooleanANFs are equivalent as
        functions.

        The parameter is typed `object` because that is the signature the data
        model requires of `__eq__`: Python calls it for any right-hand operand,
        so a BooleanANF compared against an unrelated type must return
        NotImplemented rather than fail on a missing attribute.

        :param other: the other object involved in the operation
        :type other: object
        :return: whether or not the two functions are equal, or NotImplemented
            if `other` is not a BooleanANF.
        :rtype: bool
        """
        if not isinstance(other, BooleanANF):
            return NotImplemented

        small = self._small
        if small is not None:
            return small == other._small

        large = self._large
        if large is not None:
            theirs = other._large
            if theirs is None or large[0].shape != theirs[0].shape:
                return False
            return large[2].tobytes() == theirs[2].tobytes() and large[0].tobytes() == theirs[0].tobytes()
        return other._small is None and other._large is None and self._terms == other._terms

    def __hash__(self) -> int:
        """Return the hash of the form, which agrees with equality.

        :return: The hash of the BooleanANF
        :rtype: int
        """
        small = self._small
        if small is not None:
            return hash(small)

        large = self._large
        if large is not None:
            return hash((large[2].tobytes(), large[0].tobytes()))
        return hash(self._terms)

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        """Iterate over the monomials in graded order, each the tuple of its variables.

        These are the monomials `monomials()` lists, so a loop over the
        polynomial, `sorted(p)` and `list(p)` all read the same tuples.

        :return: An iterator over the monomials.
        :rtype: Iterator[tuple[Any, ...]]
        """
        return iter(self.monomials())

    def __contains__(self, term: Iterable[Any] | int | bool) -> bool:
        """Determines if a term is present in the ANF

        uses `_convert_iterable_term`, which allows the user to pass iterables
        other than frozensets, and also use more conveniet shortcuts for the
        logical one (i.e. the bool True or the int 1). If a term corresponding
        to an empty ANF (i.e. the bool False or the int 0) is passed, True is
        returned by default.

        :param term: The term to check
        :type term: Iterable[Any] | int | bool
        :return: whether or not the term is contained in the BooleanANF
        :rtype: bool
        """
        if type(term) in _COLLECTIONS:
            # never the constant shortcuts, which are bools and ints
            converted_term = term
        else:
            converted_term = self._convert_iterable_term(term)
            if converted_term is None:
                return True

        small = self._small
        if small is not None:
            monomial = 0
            try:
                for v in converted_term:
                    monomial |= _BIT[v]
            except KeyError:
                # a variable that is not a small int is in no monomial of this form
                return False
            return monomial in small

        # the form of a small ANF over other variables, or the frozensets `materialize` built
        terms = self._terms
        if terms is not None:
            return frozenset(converted_term) in terms

        # the bitsets `materialize` built
        members = self._members
        if members is not None:
            rows, bit_of = members
            monomial = 0
            try:
                for v in converted_term:
                    monomial |= bit_of[v]
            except KeyError:
                # a variable the polynomial does not use
                return False
            return monomial in rows

        # nothing is kept: the rows are searched
        keys = []
        for v in converted_term:
            key = _known_key(v)
            if key is None:
                return False
            keys.append(key)

        large = self._large
        return spaced_find(large[0], large[1], large[2], np.array(keys, np.int64))

    # an ANF never changes, so a copy is the ANF itself
    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict) -> Self:
        return self

    def __reduce__(self) -> tuple:
        # `_NAMES`' indices belong to this process, so an ANF travels as its terms
        return (BooleanANF, (self.frozensets(), True))

    # Serialization (the id hook is the Serializable default: an ANF refers to
    # no other serializable object, and since it is immutable and hashes by
    # value, equal ANFs sharing one entry loses nothing)
    def _generate_JSON_entry(self,
        ids: dict[Any, int]
    ) -> dict[str, Any]:
        """Write the terms as lists of variables.

        The constant term is the empty list. Variables within a term, and the
        terms themselves, are written in a fixed order so that equal ANFs are
        always written identically -- the set order in memory is arbitrary.

        :param ids: The map from objects to ids; unused, as an ANF refers to no
            other serializable object.
        :type ids: dict[Any, int]
        :raises TypeError: If a variable cannot be written to JSON (see
            `_encode_variable`).
        :return: The ANF's data.
        :rtype: dict[str, Any]
        """
        terms = self._int_lists()
        if terms is not None:
            # int variables, already in increasing order; json.dumps writes a
            # list of ints as "[a, b, ...]", so the key below is the same one
            terms.sort(key=lambda t: (len(t), "[" + ", ".join(map(str, t)) + "]"))
            return {"terms": terms}

        terms = []
        for term in self.monomials():
            variables = [_encode_variable(v) for v in term]
            try:
                variables.sort()
            except TypeError:
                # variables of mixed types have no natural order
                variables.sort(key=json.dumps)
            terms.append(variables)

        terms.sort(key=lambda t: (len(t), json.dumps(t)))
        return {"terms": terms}

    @classmethod
    def _parse_JSON_entry(cls,
        object_data: dict[str, Any],
        parsed_objects: list[Any]
    ) -> Self:
        """Rebuild an ANF from the terms `_generate_JSON_entry` wrote.

        :param object_data: The data written for this ANF.
        :type object_data: dict[str, Any]
        :param parsed_objects: The objects rebuilt so far; unused.
        :type parsed_objects: list[Any]
        :return: The rebuilt ANF.
        :rtype: Self
        """
        terms = object_data["terms"]
        if all(type(v) is int for v in chain.from_iterable(terms)):
            # int variables: no list among them stands for a tuple
            return cls(terms)
        return cls(frozenset(frozenset(_decode_variable(v) for v in term) for term in terms), fast_init=True)

    # Conversion methods
    @classmethod
    def from_BooleanFunction(cls,
        fn: BooleanFunction
    ) -> "BooleanANF":
        """Convert a `BooleanFunction` to an equivalent `BooleanANF`

        :param fn: the BooleanFunction to convert.
        :type fn: BooleanFunction
        :return: A BooleanANF which matches the ANF of the input function
        :rtype: BooleanANF
        """
        terms = _anf_shaped_terms(fn)
        if terms is not None:
            # a sum of monomials, as `translate_ANF` writes one: its monomials
            # go to the constructor in one call, which cancels repeats in pairs
            return cls(terms)

        # the variables' ANFs, made as they are reached
        variables = _VariableANFs()
        values = {}
        for node in fn.postorder():
            if isinstance(node, CONST):
                # the constants 0 and 1 are the ANFs 0 and 1, as remap_constants maps them
                values[node] = _constant(node.value)
            else:
                values[node] = node._eval_ANF(values, variables)

        return values[fn]

    def to_BooleanFunction(self: "BooleanANF") -> "BooleanFunction":
        """Convert to an equivalent `BooleanFunction`

        Every nonconstant term in the ANF will be converted to an AND (even
        terms with only one variable), in the order `monomials` lists them.
        Constant terms will be converted to CONST inputs. If the BooleanANF is empty, it will be filled with a CONST(0)
        to prevent a gate with no arguments.

        :return: A BooleanFunction which matches the given BooleanANF
        :rtype: BooleanFunction
        """
        # the arguments are collected first: adding them one at a time copies
        # the argument tuple on each, which is quadratic in the number of terms
        args = [AND(*(VAR(i) for i in term)) if term else CONST(1) for term in self.monomials()]

        # don't return empty XORs:
        if not args:
            args.append(CONST(0))

        return XOR(*args)


# ── building ANFs in their form ──────────────────────────────────────────────

_new_anf = BooleanANF.__new__


def _of_ints(monomials: frozenset[int]) -> BooleanANF:
    """The ANF of distinct bitsets over int variables below `INDEX_LIMIT`, bit $`v`$ for variable $`v`$."""
    if len(monomials) <= SMALL_TERMS:
        anf = _new_anf(BooleanANF)
        anf._small, anf._large, anf._terms = monomials, None, None
        return anf
    return _of_spaced(spaced_from_rows(_rows_of(list(monomials), None)))


def _of_spaced(arrays: tuple[np.ndarray, np.ndarray, np.ndarray]) -> BooleanANF:
    """The ANF of graded arrays `(terms, starts, space)` over a compact space, as the kernels return them."""
    anf = _new_anf(BooleanANF)
    terms, _, space = arrays
    if terms.shape[0] > SMALL_TERMS:
        anf._small, anf._large, anf._terms = None, arrays, None
        return anf

    if not space.shape[0] or space[-1] < INDEX_LIMIT:
        # int variables that are their own bits
        rows = remap(terms, space, (int(space[-1]) >> 6) + 1 if space.shape[0] else 1)
        anf._small, anf._large, anf._terms = frozenset(integers_of(rows)), None, None
        return anf

    anf._small, anf._large, anf._terms = None, None, _decode(terms, space)
    return anf


def _of_terms(terms: frozenset[frozenset[Any]]) -> BooleanANF:
    """The ANF of monomials given as frozensets of variables, all distinct."""
    try:
        # within a frozenset no variable repeats, so the bits add as they OR
        return _of_ints(frozenset([sum(map(_BIT.__getitem__, term)) for term in terms]))
    except KeyError:
        pass

    if len(terms) <= SMALL_TERMS:
        anf = _new_anf(BooleanANF)
        anf._small, anf._large, anf._terms = None, None, terms
        return anf

    keys = np.array(_keys(list(chain.from_iterable(terms))), np.int64)
    return _of_spaced(spaced_from_keys(keys, np.array(list(map(len, terms)), np.int64)))


def _of_term_lists(items: list | tuple) -> BooleanANF:
    """The ANF of many monomials given as iterables of variables, built in one compiled call.

    :raises _Fallback: If a monomial is not a sized iterable (a constant given
        as True or 1, or a generator), or a variable is unhashable, for
        `__init__` to build term by term.
    """
    try:
        lengths = np.array(list(map(len, items)), np.int64)
    except TypeError:
        raise _Fallback from None
    flat = list(chain.from_iterable(items))

    # a list of ints is taken as an array at once. Of ints and nothing else: an
    # array reads an instance of a subclass of int as its int value, and such a
    # variable is whatever its own == says it is
    keys = None
    if flat and set(map(type, flat)) == {int}:
        try:
            values = np.fromiter(flat, np.int64, len(flat))
        except OverflowError:
            values = None
        if values is not None and values.min() >= 0 and values.max() < NAMED_KEYS:
            keys = values

    # otherwise each variable's key, looked up (`_keys`)
    if keys is None:
        try:
            keys = np.array(_keys(flat), np.int64)
        except TypeError:
            raise _Fallback from None

    return _of_spaced(spaced_from_keys(keys, lengths))


def _members(
    terms: np.ndarray,
    space: np.ndarray
) -> tuple[frozenset[int], dict[Hashable, int]]:
    """A large ANF's rows as Python ints over its space, to look monomials up in, and the bit of each variable: what `materialize()` keeps.

    A wider row is read as its words' little-endian bytes, which numpy gives
    for every row at once, and `int.from_bytes` turns into the bitset.
    """
    if terms.shape[1] == 1:
        rows = frozenset(terms[:, 0].tolist())
    else:
        data = np.ascontiguousarray(terms, "<u8").view(
            np.dtype((np.void, 8 * terms.shape[1]))
        ).ravel().tolist()
        rows = frozenset(map(int.from_bytes, data, repeat("little")))

    return rows, {_variable(key): 1 << i for i, key in enumerate(space.tolist())}


def _decode(
    terms: np.ndarray,
    space: np.ndarray
) -> frozenset[frozenset[Any]]:
    """The monomials of rows over a space, as frozensets of variables."""
    if space.shape[0] and space[-1] >= NAMED_KEYS:
        variables = [_variable(key) for key in space.tolist()]
        local, offsets = keys_of(terms, np.arange(space.shape[0]))
        flat = list(map(variables.__getitem__, local.tolist()))
    else:
        keys, offsets = keys_of(terms, space)
        flat = keys.tolist()

    return _split(flat, offsets.tolist())


def _sum(
    a: BooleanANF,
    b: BooleanANF
) -> BooleanANF:
    """The sum of two settled ANFs, merged now; a small one is given second."""
    few = b._small
    if few is not None and a._large is not None:
        # a few monomials over small ints join the large one's arrays in one call
        if few:
            return _of_spaced(spaced_add_rows(*a._large, _rows_of(list(few), None)))
        return a
    return _of_spaced(spaced_add(*a._spaced(), *b._spaced()))


def _pushed(
    runs: tuple[BooleanANF, ...],
    run: BooleanANF
) -> tuple[BooleanANF, ...]:
    """The runs with `run` on top, the top two merged while the top is at least half the one below."""
    stack = [*runs, run]
    while len(stack) > 1 and 2 * len(stack[-1]) >= len(stack[-2]):
        top = stack.pop()
        stack[-1] = _sum(stack[-1], top)
    return tuple(stack)


def _gathered(loose: tuple[BooleanANF, Any]) -> BooleanANF:
    """The sum of the small ANFs of a linked list `(term, the earlier ones)`, merged now, in one call."""
    terms = []
    while loose is not None:
        term, loose = loose
        terms.append(term)

    if len(terms) == 1:
        return terms[0]
    if all(term._small is not None for term in terms):
        monomials = list(chain.from_iterable([term._small for term in terms]))
        return _of_spaced(spaced_from_rows(_rows_of(monomials, None)))
    return _of_term_lists(list(chain.from_iterable([term.monomials() for term in terms])))


def _merged(runs: tuple[BooleanANF, ...]) -> BooleanANF:
    """The sum of the runs, merged from the top, the smallest, down."""
    merged = runs[-1]
    for run in reversed(runs[:-1]):
        merged = _sum(run, merged)
    return merged


_EMPTY: frozenset[int] = frozenset()
_ZERO = BooleanANF()
_ONE = BooleanANF([True])


def _anf_shaped_terms(fn: BooleanFunction) -> list[list[Any]] | None:
    """The monomials of a function written as a sum of monomials; None for any other function.

    A sum of monomials is an `XOR` of at least one argument, each an `AND` of
    at least one `VAR`, a `VAR`, or a `CONST` of 0 or 1: the form
    `to_BooleanFunction` writes. Its value is the sum of its arguments over
    GF(2), and an `AND` of variables is their monomial ($`x^2 = x`$), so the
    monomials are the arguments' variables, the constant 1 the empty monomial
    and the constant 0 none.
    """
    if type(fn) is not XOR or not fn.args:
        return None

    terms = []
    for arg in fn.args:
        kind = type(arg)
        if kind is AND:
            variables = arg.args
            if not variables:
                return None
            for v in variables:
                if type(v) is not VAR:
                    return None
            terms.append([v.index for v in variables])
        elif kind is VAR:
            terms.append([arg.index])
        elif kind is CONST:
            value = arg.value
            if type(value) not in (int, bool) or value not in (0, 1):
                return None
            if value:
                terms.append([])
        else:
            return None

    return terms


def _constant(value: Any) -> Any:
    """The ANF a constant stands for: 0 and 1 are the ANFs 0 and 1, anything else stays as it is."""
    try:
        is_zero, is_one = bool(value == 0), bool(value == 1)
    except (TypeError, ValueError):
        # a value with no single truth value, such as an array, is neither
        return value

    if is_zero:
        return _ZERO
    if is_one:
        return _ONE
    return value


class _VariableANFs(dict):
    """The ANF of each variable, `x_i` at key `i`, made the first time it is read."""

    def __missing__(self, index: Any) -> BooleanANF:
        if type(index) is int and 0 <= index < INDEX_LIMIT:
            anf = _of_ints(frozenset((1 << index,)))
        else:
            anf = BooleanANF([[index]])
        self[index] = anf
        return anf


# after loading, add BooleanANF based methods to all boolean functions
def translate_ANF(self: "BooleanFunction") -> "BooleanFunction":
    """Convert a BooleanFunction to its ANF representation

    This function translates a BooleanFunction to another BooleanFunction, but in
    ANF form. This means that it is top level XOR gate, the arguments of which are
    either CONST gates or an AND of VAR nodes. Note that this is the same as
    `BooleanANF.from_BooleanFunction(fn).to_BooleanFunction()`, and that the output
    is not a BooleanANF - This is a "round-trip" back to BooleanFunctions

    :return: A BooleanFunction which models an ANF equation.
    :rtype: BooleanFunction
    """
    return BooleanANF.from_BooleanFunction(self).to_BooleanFunction()
BooleanFunction.translate_ANF = translate_ANF

def from_ANF(cls, nested_iterable: Any) -> "BooleanFunction":
    """Generates a BooleanFunction from either a BooleanANF or a nested iterable.

    If the passed object is a BooleanANF, convert it to a BooleanFunction (equivalent
    to `anf.to_BooleanFunction()`). Otherwise, it is assumed to be a nested iterable,
    which can be converted to BooleanANF via the BooleanANF constructor. Then the
    returned function is equivalent to `BooleanANF(anf).to_BooleanFunction`. This
    enables forming a BooleanFunction from a nested list, or data structure which
    can represent ANF via literals in a convenient way.

    :param nested_iterable: The ANF object to be used to create the function. Because
        there are a variety of types available to be parsed by the BooleanANF constructor,
        the type is annotated as `Any` to avoid downstream type errors.
    :type nested_iterable: Any
    :return: The boolean function corresponding to the input ANF.
    :rtype: BooleanFunction
    """
    if type(nested_iterable) == BooleanANF:
        return nested_iterable.to_BooleanFunction()
    return BooleanANF(nested_iterable).to_BooleanFunction()
BooleanFunction.from_ANF = classmethod(from_ANF) # type: ignore

def anf_str(self):
    """Print a BooleanFunction using the ANF string format

    This is identical to `str(BooleanANF.from_BooleanFunction(fn))`, and is mostly
    included to make the code less verbose. A minor benefit is that it makes it slightly
    easier to reproduce some of the really old experiments

    :return: The string for the BooleanANF of the function
    :rtype: str
    """
    return str(BooleanANF.from_BooleanFunction(self))
BooleanFunction.anf_str = anf_str

def degree(self):
    """Calculate the algebraic degree of the function

    This is implemented by computing the ANF, and then taking the max of the
    degree of each monomial in the ANF. This is equivalent to
    `BooleanANF.from_BooleanFunction(fn).degree()`. As with all methods which
    depend on the ANF, this has the potential to become computationally infeasible
    (but is usually fine).

    :return: The algebraic degree of the function
    :rtype: int
    """
    return BooleanANF.from_BooleanFunction(self).degree()
BooleanFunction.degree = degree

def monomial_count(self, convert = True):
    """Calculate the number of monomials in the ANF of the function

    This is implemented by computing the ANF, and then counting the number of the
    monomials in the ANF. This is equivalent to
    `len(BooleanANF.from_BooleanFunction(fn).terms)`, but is more readible
    and far less verbose. As with all methods which depend on the ANF, this has the
    potential to become computationally infeasible (but is usually fine).

    :param convert: If `False`, the function is taken to be in ANF form already
        (as `translate_ANF` returns it), and the arguments of its top level gate
        are counted without computing the ANF. Defaults to `True`.
    :type convert: bool, optional
    :return: The number of monomials in the ANF of the function
    :rtype: int
    """
    if convert:
        return len(
            BooleanANF.from_BooleanFunction(self)
        )

    return len(self.args)
BooleanFunction.monomial_count = monomial_count

# def anf_optimize(self):
#     # graded list of terms, in frozenset form
#     termlist = sorted(
#         BooleanANF.from_BooleanFunction(self).terms,
#         key = lambda x: len(x)
#     )

#     # map term -> its function
#     # pick divisors to reuse
#     # then sequentially add vars
#     fn_dict = {}
#     for term in termlist:
#         if term == frozenset():
#             fn_dict[term] = CONST(1)
#             continue

#         divisor = max(
#             [t for t in fn_dict.keys() if t <= term],
#             key = lambda x: len(x),
#             default=None
#         )

#         if divisor == None:
#             fn_dict[term] = AND(*(VAR(x) for x in term))
#         else:
#             fn_dict[term] = AND(
#                 fn_dict[divisor],
#                 *(VAR(x) for x in term - divisor)
#             )

#     top_node = XOR(*fn_dict.values())
#     if not top_node.args:
#         top_node.add_arguments(CONST(0))
#     return top_node
# BooleanFunction.anf_optimize = anf_optimize

# register the numba type, so that ANFs pass into numba.njit functions
import FRLab.BooleanLogic.NumbaANF  # noqa: F401
