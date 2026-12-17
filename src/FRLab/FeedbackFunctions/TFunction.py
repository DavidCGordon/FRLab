# Other libs
import numpy as np

from FRLab.BooleanLogic import AND, CONST, VAR

from FRLab.Compilation.Facts import Fact, Increment

from FRLab.FeedbackFunctions import CMPR, MPR

from FRLab.Tools.RootCounting.JordanSet import JordanSet

# Linear Complexity and Monomial estimation
from FRLab.Tools.RootCounting.MonomialProfile import MonomialProfile
from FRLab.Tools.RootCounting.RootExpression import RootExpression

# Single bit MPR
_M1 = MPR(1,[1,1],[0,1])

class TFunction(CMPR):
    """A triangular feedback function (T-Function)

    A T-function (as defined by Klimov-Shamir) is a state-update map
    F: GF(2)^n -> GF(2)^n in which each bit's update depends only on bits at
    earlier positions in the dependency order. The triangular dependency
    structure makes T-functions a convenient substrate for proving full-period
    guarantees inductively, starting from the bit with no dependencies and
    propagating outward. The class of T-functions is broad.

    The default no-chaining construction realizes a binary counter that increments
    by 1 modulo 2^n on each clock, producing a single orbit of length 2^n. The
    counter is laid out with bit n-1 as the least significant bit — opposite
    the usual numeric convention. This choice is deliberate: it aligns with
    the high-to-low chaining flow used throughout FRLab's CMPR layouts (where
    nonlinear chaining propagates from higher index blocks into lower ones),
    so that the T-function's triangular dependency mirrors a CMPR's
    chaining structure rather than the conventional little-endian carry
    direction.

    :ivar induction_order: A traversal order over bit indices (top-down)
        suitable for inductive reasoning that exploits the triangular
        dependency structure: bit i is reached only after every bit j > i
        has already been processed.
    :vartype induction_order: list[int]
    """

    induction_order: list[int]

    def __init__(self,
        size: int
    ) -> None:
        """Construct an n-bit T-function realizing the default binary counter.

        :param size: The number of bits in the register (and the bit-width of
            the resulting binary counter).
        :type size: int
        """
        super().__init__([_M1.__copy__() for i in range(size)])
        for i in range(self.size-2, -1,-1):
            self.fn_list[i].args[0].add_arguments(
                AND(*(VAR(j) for j in range(self.size-1,i,-1)))
            )

        self.fn_list[-1].add_arguments(CONST(True))
        self.induction_order = list(range(self.size-1,-1,-1))

    def compilation_facts(self) -> list[Fact]:
        """The counter as one addition, bit n-1 its least significant digit; chaining is compiled beside it.

        :return: An `Increment` over the whole state.
        :rtype: list[Fact]
        """
        return [Increment(0, self.size, reversed=True)]

    def monomial_profiles(self, force_default: bool = False) -> list[MonomialProfile]:
        mps = []
        for i in range(self.size):
            # one term for every set of the bits below bit i, each a block of
            # one variable, and one term for bit i alone: row s of the first
            # 2^i takes the blocks at the 1 bits of s
            counts = np.full((2**i + 1, i + 1), -1, np.int64)
            below = (np.arange(2**i)[:, None] >> np.arange(i)[None, :]) & 1
            counts[:-1, :i][below == 1] = 1
            counts[-1, i] = 1

            mps.append(MonomialProfile.from_arrays(range(i + 1), [1] * (i + 1), counts))

        return mps[::-1]

    def root_expressions(self,
        locked_list: list[int] | None = None,
        force_default: bool = False
    ) -> list[RootExpression]:
        # return super().root_expressions(locked_list, force_default)
        res = []
        for i in range(self.size):
            # every Jordan length from 1 to 2^i + 1; the expression reads a
            # range without listing it
            roots = JordanSet({}, range(1, 2**i + 2))
            res.append(RootExpression({():{roots}}))

        return res[::-1]
