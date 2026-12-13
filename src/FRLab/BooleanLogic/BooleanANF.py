"""Polynomials over GF(2) in algebraic normal form, over variables of any hashable type.

A `BooleanANF` reads as a set of monomials, each a frozenset of variables
(`terms`). It holds each monomial as a **bitset**, variable $`i`$ at bit $`i`$,
so that the product of two monomials is their OR, in one of two tiers chosen by
the number of monomials alone:

- up to `SMALL_TERMS` monomials, a frozenset of Python ints, whose sums are
  set operations in C: a compiled kernel costs about a microsecond to call
  from Python, more than a whole operation on a few monomials;
- above it, a `GradedANF` (`BooleanLogic/GradedANF.py`), graded arrays of
  64-bit words whose arithmetic runs in compiled numba kernels.

A bitset needs each variable to be an index, so:

- an ANF whose variables are all ints from 0 to `INDEX_LIMIT - 1` (state bits,
  the common case) uses them as the indices themselves;
- any other ANF indexes its variables in `_NAMES`, one map shared by every such
  ANF in the process, so that two of them are always over the same indices.
  A larger int is named too: as its own index, variable 2**40 would need a
  bitset of 2**40 bits.

Each polynomial therefore has exactly one form (an operation whose result has
only such int variables returns the first, and the tier follows from the
size), so two ANFs are equal exactly when their forms are, with no
conversion. `terms` is built from the bitsets the first time it is read.
"""
import json
from collections.abc import Iterable, Iterator
from typing import Any, Self

import numpy as np

from FRLab.JSON_Serialization import Serializable

from FRLab.BooleanLogic.BooleanFunction import BooleanFunction
from FRLab.BooleanLogic.FunctionInputs import CONST, VAR
from FRLab.BooleanLogic.Gates import AND, XOR
from FRLab.BooleanLogic.GradedANF import GradedANF, Variables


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


# Every variable of an ANF whose variables are not all ints below
# `INDEX_LIMIT`, in the order first seen; such ANFs all index their variables here.
_NAMES = Variables()

# An int variable below this is its own bitset index: a monomial of such
# variables takes at most 64 words.
INDEX_LIMIT = 4096

# The most monomials an ANF holds as a frozenset of ints, and the most pairs a
# product of two such ANFs forms in Python; beyond either, the graded arrays
# and their compiled kernels are faster (docs/architecture/boolean-logic/Graded ANF.md §3).
SMALL_TERMS = 32
SMALL_PAIRS = 128


def _is_index(variable: Any) -> bool:
    """Whether a variable is its own bitset index: an int from 0 to `INDEX_LIMIT - 1`."""
    return isinstance(variable, (int, np.integer)) and 0 <= variable < INDEX_LIMIT


class _NotAnIndex(Exception):
    """A variable that is not its own index, so the ANF indexes its variables in `_NAMES`."""


def _index_bitset(term: Iterable[Any]) -> int:
    """The bitset of a monomial whose variables are their own indices."""
    monomial = 0
    for v in term:
        if type(v) is not int and not isinstance(v, np.integer):
            raise _NotAnIndex
        if not 0 <= v < INDEX_LIMIT:
            raise _NotAnIndex
        monomial |= 1 << int(v)
    return monomial


def _bits(monomial: int) -> list[int]:
    """The indices set in a bitset, in increasing order."""
    bits = []
    while monomial:
        low = monomial & -monomial
        bits.append(low.bit_length() - 1)
        monomial ^= low
    return bits


def _small_product(a: frozenset[int], b: frozenset[int]) -> frozenset[int]:
    """The product of two sums of bitset monomials: each pair ORed, equal products cancelling in pairs."""
    product = set()
    for x in a:
        for y in b:
            monomial = x | y
            if monomial in product:
                product.remove(monomial)
            else:
                product.add(monomial)
    return frozenset(product)


class BooleanANF(Serializable):
    """A polynomial over GF(2) in algebraic normal form: a sum of monomials, each a product of variables.

    The variables may be any hashable objects. The monomials read as
    `terms`, a frozenset of frozensets of variables, with the constant 1 the
    empty frozenset; the polynomial is held as bitsets, as the module
    docstring describes.
    """
    _named: bool
    _small: frozenset[int] | None
    _large: GradedANF | None
    _terms: frozenset[frozenset[Any]] | None

    @classmethod
    def _convert_iterable_term(cls,
        term: Iterable[Any] | bool | int
    ) -> frozenset[Any] | None:
        """Helper function converts a variety of iterables into a common from (frozensets)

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
        if fast_init:
            terms = nested_iterable if isinstance(nested_iterable, frozenset) else frozenset(nested_iterable)
        elif nested_iterable is None:
            terms = frozenset()
        else:
            # convert any nested iterable to proper set/frozenset format:
            collected = set()
            for term in nested_iterable:
                new_term = BooleanANF._convert_iterable_term(term)
                if new_term is not None:
                    collected ^= {new_term}
            terms = frozenset(collected)

        # distinct sets of variables are distinct bitsets, so nothing cancels here
        try:
            self._set(frozenset([_index_bitset(term) for term in terms]), named=False)
        except _NotAnIndex:
            self._set(frozenset([sum(1 << _NAMES.index(v) for v in term) for term in terms]), named=True)
        self._terms = terms

    def _set(self, monomials: frozenset[int] | GradedANF, named: bool) -> None:
        """Hold `monomials` in the tier its size chooses."""
        self._named = named
        self._terms = None
        if isinstance(monomials, GradedANF):
            if len(monomials) <= SMALL_TERMS:
                self._small, self._large = frozenset(monomials.integers()), None
            else:
                self._small, self._large = None, monomials
        elif len(monomials) <= SMALL_TERMS:
            self._small, self._large = monomials, None
        else:
            self._small, self._large = None, GradedANF.from_integers(monomials)

    @classmethod
    def _of(cls, monomials: frozenset[int] | GradedANF, named: bool = False) -> Self:
        """The ANF of these bitset monomials, over the variables themselves or, if `named`, `_NAMES`' indices."""
        anf = cls.__new__(cls)
        if not named and type(monomials) is frozenset and len(monomials) <= SMALL_TERMS:
            anf._named, anf._small, anf._large, anf._terms = False, monomials, None, None
            return anf
        anf._set(monomials, named)
        if named:
            # a result whose variables are all ints below INDEX_LIMIT takes
            # the other form, so that each polynomial has only one
            used = anf._used()
            names = _NAMES.names
            if all(_is_index(names[i]) for i in _bits(used)):
                anf._set(frozenset(sum(1 << int(names[i]) for i in _bits(m)) for m in anf._integers()),
                         named=False)
        return anf

    def _used(self) -> int:
        """The bitset of every variable the polynomial uses."""
        if self._large is not None:
            words = np.bitwise_or.reduce(self._large.terms, axis=0) if len(self._large) else ()
            return sum(int(w) << (64 * i) for i, w in enumerate(words))
        used = 0
        for monomial in self._small:
            used |= monomial
        return used

    def _integers(self) -> Iterable[int]:
        """The monomials' bitsets."""
        return self._small if self._small is not None else self._large.integers()

    def _graded(self) -> GradedANF:
        """The polynomial as graded arrays, whichever tier it is in."""
        return self._large if self._large is not None else GradedANF.from_integers(self._small)

    def _numba_parts(self) -> tuple[np.ndarray, np.ndarray, bool]:
        """What a compiled function holds of the ANF (`BooleanLogic/NumbaANF.py`)."""
        graded = self._graded()
        return graded.terms, graded.starts, self._named

    @classmethod
    def _from_numba(cls, terms: np.ndarray, starts: np.ndarray, named: bool) -> Self:
        """The ANF a compiled function returns, from the parts `_numba_parts` gave."""
        return cls._of(GradedANF.from_arrays(terms, starts), bool(named))

    @property
    def terms(self) -> frozenset[frozenset[Any]]:
        """The monomials, each the frozenset of its variables; the constant 1 is the empty frozenset."""
        if self._terms is None:
            if self._named:
                names = _NAMES.names
                self._terms = frozenset(frozenset(names[i] for i in _bits(m)) for m in self._integers())
            else:
                self._terms = frozenset(frozenset(_bits(m)) for m in self._integers())
        return self._terms

    def _named_integers(self) -> frozenset[int]:
        """The monomials' bitsets over `_NAMES`' indices, whichever form the ANF has."""
        if self._named:
            return frozenset(self._integers())
        return frozenset(sum(1 << _NAMES.index(v) for v in term) for term in self.terms)

    def _lead_term(self) -> frozenset[Any] | None:
        """The leading monomial in the graded order the Gröbner stores use; None for 0.

        The order compares degrees, then the variables sorted in decreasing
        order lexicographically. For int variables that is the order of the
        bitsets as `(degree, integer)` (docs/architecture/boolean-logic/Graded ANF.md §1),
        so the lead is read off the bitsets.
        """
        if self._named:
            return max(self.terms, key=lambda t: (len(t), sorted(t, reverse=True)), default=None)
        if self._large is not None:
            return frozenset(_bits(self._large.integers_of_last()))
        if not self._small:
            return None
        return frozenset(_bits(max(self._small, key=lambda m: (m.bit_count(), m))))

    def degree(self) -> int:
        """Compute the algebraic degree of the ANF expression.

        The degree is the largest number of variables in a monomial, 0 for a
        constant.

        :return: The algebraic degree of the function
        :rtype: int
        """
        if self._small is not None:
            return max((m.bit_count() for m in self._small), default=0)
        return self._large.degree()

    # BooleanANF Operations:
    # ADD and XOR
    def __xor__(self, other: "BooleanANF") -> "BooleanANF":
        """Compute the BooleanANF corresponding to the XOR of two BooleanANFs

        This is also equivalent to `__add__(self, other)`: the monomials in
        exactly one of the two.

        :param other: the other BooleanANF involved in the operation
        :type other: "BooleanANF"
        :return: the XOR of the two BooleanANFs
        :rtype: BooleanANF
        """
        if self._named != other._named:
            return BooleanANF._of(self._named_integers() ^ other._named_integers(), named=True)
        if self._small is not None and other._small is not None:
            return BooleanANF._of(self._small ^ other._small, self._named)
        return BooleanANF._of(self._graded() + other._graded(), self._named)

    __add__ = __xor__

    # MUL and AND (can make an BooleanANF very large, use w/ caution)
    def __and__(self, other: "BooleanANF") -> "BooleanANF":
        """Compute the BooleanANF corresponding to the AND of two BooleanANFs

        This is also equivalent to `__mul__(self, other)`. Every pair of
        monomials multiplies to their union, and products occurring an even
        number of times cancel.

        :param other: the other BooleanANF involved in the operation
        :type other: "BooleanANF"
        :return: the AND of the two BooleanANFs
        :rtype: BooleanANF
        """
        if self._named != other._named:
            return BooleanANF._of(_small_product(self._named_integers(), other._named_integers()), named=True)
        if (self._small is not None and other._small is not None
                and len(self._small) * len(other._small) <= SMALL_PAIRS):
            return BooleanANF._of(_small_product(self._small, other._small), self._named)
        return BooleanANF._of(self._graded() * other._graded(), self._named)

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
        for term in self.terms:
            if term == frozenset():
                string_beginning = "True,"
            elif len(term) == 1:
                term_strings.append(repr(tuple(term)[0]) + ",")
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
        return len(self._small) if self._small is not None else len(self._large)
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
        if self._named != other._named:
            return False
        if self._small is not None:
            return self._small == other._small
        return other._large is not None and self._large == other._large
    def __hash__(self) -> int:
        """Return the hash of the bitsets, which agrees with equality.

        :return: The hash of the BooleanANF
        :rtype: int
        """
        return hash((self._named, self._small if self._small is not None else self._large))
    def __iter__(self) -> Iterator[frozenset[Any]]:
        """Expose an iterator to the underlying term set.

        Because frozensets are unordered, there is no guarantee for order in the returned
        iterator. Still, this is convenient because it allows you to loop through terms or
        pass BooleanANFs to `sorted` (or other functions expecting an iterable)
        
        :return: An iterator for the underlying term set.
        :rtype: Iterator[frozenset[Any]]
        """
        return iter(self.terms)
    def __contains__(self, term: Iterable[Any] | int | bool) -> bool:
        """Determines if a term is present in the ANF

        uses `_convert_iterable_term`, which allows the user to pass iterables 
        other than frozensets, and also use more conveniet shortcuts for the
        logical one (i.e. the bool True or the int 1). If a term corresponding 
        to an empty ANF (i.e.) is passed, True is returned by default.

        :param term: The term to check
        :type term: Iterable[Any] | int | bool
        :return: whether or not the term is contained in the BooleanANF
        :rtype: bool
        """
        converted_term = self._convert_iterable_term(term)
        if converted_term is None:
            return True
        if not self._named and all(_is_index(v) for v in converted_term):
            monomial = sum(1 << int(v) for v in converted_term)
            if self._small is not None:
                return monomial in self._small
            return _bits(monomial) in self._large
        return converted_term in self.terms

    # an ANF never changes, so a copy is the ANF itself
    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict) -> Self:
        return self

    def __reduce__(self) -> tuple:
        # `_NAMES`' indices belong to this process, so an ANF travels as its terms
        return (BooleanANF, (self.terms, True))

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
        if not self._named:
            # int variables, already in increasing order; json.dumps writes a
            # list of ints as "[a, b, ...]", so the key below is the same one
            terms = [_bits(monomial) for monomial in self._integers()]
            terms.sort(key=lambda t: (len(t), "[" + ", ".join(map(str, t)) + "]"))
            return {"terms": terms}
        terms = []
        for term in self.terms:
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
        try:
            return cls._of(frozenset([_index_bitset(term) for term in object_data["terms"]]))
        except _NotAnIndex:
            pass
        terms = frozenset(
            frozenset(_decode_variable(v) for v in term)
            for term in object_data["terms"]
        )
        return cls(terms, fast_init=True)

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
        terms with only one variable). Constant terms will be converted to
        CONST inputs. If the BooleanANF is empty, it will be filled with a CONST(0) 
        to prevent a gate with no arguments.

        :return: A BooleanFunction which matches the given BooleanANF
        :rtype: BooleanFunction
        """
        top_node = XOR()
        if not self._named:
            for monomial in self._integers():
                top_node.add_arguments(AND(*(VAR(i) for i in _bits(monomial))) if monomial else CONST(1))
            if not top_node.args:
                top_node.add_arguments(CONST(0))
            return top_node
        for term in self.terms:
            if type(term) == bool or ((not term) and type(term) != bool):
                new_arg = CONST(1)
            else:
                new_arg = AND(*(VAR(i) for i in term))
            top_node.add_arguments(new_arg)

        # don't return empty XORs:
        if not top_node.args:
            top_node.add_arguments(CONST(0))

        return top_node


_ZERO = BooleanANF()
_ONE = BooleanANF([True])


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
            anf = BooleanANF._of(frozenset((1 << index,)))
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
    `BooleanANF.from_BooleanFunction(fn).to_BooleanFunction`, but that the output
    not be confused with BooleanFunction - This is a "round-trip" back to BooleanFunctions
    
    :return: A BooleanFunction which models an ANF equation.
    :rtype: BooleanFunction
    """
    return BooleanANF.from_BooleanFunction(self).to_BooleanFunction()
BooleanFunction.translate_ANF = translate_ANF

def from_ANF(cls, nested_iterable: Any) -> "BooleanFunction":
    """Generates a BooleanFunction from either a BooleanANF or a nested iterable.

    If the passed anf is a BooleanANF, convert it to a BooleanFunction (equivalent
    to `anf.to_BooleanFunction()`). Otherwise, anf is assumed to be a nested iterable,
    which can be converted to BooleanANF via the BooleanANF constructor. Then the
    returned function is equivalent to `BooleanANF(anf).to_BooleanFunction`. This
    enables forming a BooleanFunction from a nested list, or data structure which
    can represent ANF via literals in a convenient way.

    :param anf: The ANF object to be used to create the function. Because there are
        a variety of types available to be parsed by the BooleanANF constructor, the
        type is annotated as `Any` to avoid downstream type errors. 
    :type anf: Any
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
    `len(BooleanANF.from_BooleanFunction(fn).degree().terms)`, but is more readible
    and far less verbose. As with all methods which depend on the ANF, this has the 
    potential to become computationally infeasible (but is usually fine).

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
