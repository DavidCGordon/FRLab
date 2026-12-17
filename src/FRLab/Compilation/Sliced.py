"""Converting states between the byte layout and the bit-sliced layout.

In the byte layout a batch of $`m`$ states of $`n`$ bits is an $`m \\times n`$
`uint8` array, one bit per byte, row $`j`$ holding state $`j`$. In the
bit-sliced layout it is a `uint64` array of shape `(groups, n, words)`: the
states are taken $`64 W`$ at a time, $`W`$ = `words`, and in group $`g`$, block
$`k`$ (`blocks[g, k]`, $`W`$ words) holds bit $`k`$ of each of them, bit
$`r \\bmod 64`$ of word $`\\lfloor r / 64 \\rfloor`$ belonging to state
$`64 W g + r`$. A bit-sliced kernel reads one group's $`n`$ blocks and computes
every one of its $`64 W`$ states with each operation
(docs/architecture/compilation/compilation-design/Layouts and Observation.md).
A last group that is not full is padded with zero states, which are clocked
with the rest and never read back.

A conversion moves each bit with a shift and an OR, one group at a time.
The byte layout is eight times the size of the bits it holds, so converting
is bound by reading and writing it: tiling the bits 8 by 8, which needs
fewer operations, measured no faster. A batch that is clocked many times
should therefore stay bit-sliced in between, and be converted only when it is
read: `SlicedStates` holds a batch that way, and is what a `FeedbackRegister`
seeded with a batch keeps as its state.
"""
from collections.abc import Iterator
from typing import Any, Self

import numpy as np
from numba import njit, types
from numpy.lib.mixins import NDArrayOperatorsMixin

from FRLab.Compilation.Backends.LLVM import slice_words

u8, u64, intp = types.uint8, types.uint64, types.intp


def group_count(
    rows: int,
    words: int
) -> int:
    """The number of groups of `64 * words` states that hold `rows` states.

    :param rows: The number of states.
    :type rows: int
    :param words: The number of 64-bit words in a block.
    :type words: int
    :return: $`\\lceil rows / 64 W \\rceil`$.
    :rtype: int
    """
    return -(-rows // (64 * words))


@njit(inline="always")
def pack_group(states, first, count, blocks):
    """Write states `first` to `first + count - 1` into one group's blocks, `(width, words)`."""
    blocks[:, :] = 0

    for r in range(count):
        # the word and the bit of it that belong to state r
        word = r >> 6
        shift = np.uint64(r & 63)

        row = states[first + r]
        for k in range(blocks.shape[0]):
            blocks[k, word] |= np.uint64(row[k] & 1) << shift


@njit(inline="always")
def unpack_group(blocks, first, count, out):
    """Write one group's blocks, `(width, words)`, into rows `first` to `first + count - 1` of `out`."""
    # few bits per state, such as the one bit of a function's value:
    # a state at a time would pay its loop for a byte or two, so go a block's
    # word at a time, its 64 bits into 64 consecutive states
    if blocks.shape[0] < 8:
        for word in range(blocks.shape[1]):
            # a product, not `word << 6`: with the shift, LLVM leaves the inner
            # loop scalar, six times slower when the value is one bit
            base = 64 * word
            if base >= count:
                break

            n = min(64, count - base)
            for k in range(blocks.shape[0]):
                bits = blocks[k, word]
                for b in range(n):
                    out[first + base + b, k] = np.uint8((bits >> np.uint64(b)) & np.uint64(1))

        return

    # otherwise a state at a time:
    for r in range(count):
        word = r >> 6
        shift = np.uint64(r & 63)

        row = out[first + r]
        for k in range(blocks.shape[0]):
            row[k] = np.uint8((blocks[k, word] >> shift) & np.uint64(1))


# read-only, so that writable states and the read-only matrix of a batch
# register are both accepted
@njit(types.void(types.Array(u8, 2, "A", readonly=True), u64[:, :, ::1]), cache=True)
def _pack(states, blocks):
    lanes = 64 * blocks.shape[2]
    for g in range(blocks.shape[0]):
        first = g * lanes
        pack_group(states, first, min(lanes, states.shape[0] - first), blocks[g])


@njit(types.void(u64[:, :, ::1], u8[:, ::1]), cache=True)
def _unpack(blocks, out):
    lanes = 64 * blocks.shape[2]
    for g in range(blocks.shape[0]):
        first = g * lanes
        unpack_group(blocks[g], first, min(lanes, out.shape[0] - first), out)


def to_blocks(
    states: np.ndarray,
    words: int,
    width: int | None = None
) -> np.ndarray:
    """The bit-sliced layout of a batch of states.

    :param states: An $`m \\times n`$ `uint8` array of bits, one state per row.
    :type states: np.ndarray
    :param words: The number of 64-bit words in a block.
    :type words: int
    :param width: How many of the states' bits to convert, from bit 0; None
        (the default) converts all $`n`$.
    :type width: int | None
    :return: A C-contiguous `uint64` array of shape `(groups, width, words)`.
    :rtype: np.ndarray
    """
    width = states.shape[1] if width is None else width

    blocks = np.empty((group_count(states.shape[0], words), width, words), np.uint64)
    _pack(states[:, :width], blocks)
    return blocks


def from_blocks(
    blocks: np.ndarray,
    rows: int,
    out: np.ndarray | None = None
) -> np.ndarray:
    """The byte layout of a batch of bit-sliced states.

    :param blocks: A C-contiguous `uint64` array of shape `(groups, width, words)`.
    :type blocks: np.ndarray
    :param rows: How many states to read: the rest are padding.
    :type rows: int
    :param out: A C-contiguous $`m \\times`$ `width` `uint8` array to write
        into, instead of a new one.
    :type out: np.ndarray | None
    :return: The $`m \\times`$ `width` array of bits, one state per row.
    :rtype: np.ndarray
    """
    if out is None:
        out = np.empty((rows, blocks.shape[1]), np.uint8)

    _unpack(blocks, out)
    return out


class SlicedStates(NDArrayOperatorsMixin):
    """A batch of $`m`$ states of $`n`$ bits, held bit-sliced, read as an $`m \\times n`$ matrix.

    It holds the blocks, `(groups, n, words)`, and reads like the `uint8`
    matrix with one state per row: indexing, iterating, `len`, `shape`,
    `tolist`, numpy functions and arithmetic operators all see that matrix,
    which is converted from the blocks when first read and kept until the
    blocks change. Writing through indexing (`states[j, i] = 1`) changes the
    blocks. A compiled update or function called on it works on the blocks
    directly, with no conversion (`Compilation.Runtime`), which is what makes
    a batch held this way cheap to clock and evaluate.

    :ivar blocks: The states in the bit-sliced layout.
    :vartype blocks: np.ndarray
    :ivar rows: The number of states $`m`$; the lanes past it are padding.
    :vartype rows: int
    """
    __slots__ = ("_matrix", "blocks", "rows")
    ndim = 2
    dtype = np.dtype(np.uint8)

    def __init__(self,
        blocks: np.ndarray,
        rows: int
    ):
        self.blocks = blocks
        self.rows = rows
        self._matrix: np.ndarray | None = None

    @classmethod
    def from_matrix(cls,
        states: Any,
        words: int | None = None
    ) -> Self:
        """Hold a batch of states bit-sliced.

        :param states: An $`m \\times n`$ array of bits, one state per row.
        :type states: Any
        :param words: The 64-bit words in a block; None (the default) for the
            processor's widest vector, `slice_words()`.
        :type words: int | None
        :return: The states, bit-sliced.
        :rtype: SlicedStates
        """
        matrix = np.ascontiguousarray(states, dtype=np.uint8)
        return cls(to_blocks(matrix, slice_words() if words is None else words), matrix.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.blocks.shape[1])

    @property
    def words(self) -> int:
        return self.blocks.shape[2]

    def matrix(self) -> np.ndarray:
        """The states as a read-only $`m \\times n`$ `uint8` array, converted once per change.

        :return: One state per row.
        :rtype: np.ndarray
        """
        if self._matrix is None:
            self._matrix = from_blocks(self.blocks, self.rows)
            self._matrix.flags.writeable = False
        return self._matrix

    def changed(self) -> None:
        """Note that the blocks were written, so that the matrix is converted again."""
        self._matrix = None

    # ── Reading and writing as the matrix ───────────────────────────────────

    def __array__(self,
        dtype: Any = None,
        copy: bool | None = None
    ) -> np.ndarray:
        matrix = self.matrix()
        if dtype is not None and np.dtype(dtype) != self.dtype:
            return matrix.astype(dtype)
        return matrix.copy() if copy else matrix

    def __array_ufunc__(self,
        ufunc: np.ufunc,
        method: str,
        *inputs: Any,
        **kwargs: Any
    ) -> Any:
        if any(isinstance(x, SlicedStates) for x in kwargs.get("out", ())):
            return NotImplemented

        inputs = tuple(x.matrix() if isinstance(x, SlicedStates) else x for x in inputs)
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __len__(self) -> int:
        return self.rows

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter(self.matrix())

    def __reversed__(self) -> Iterator[np.ndarray]:
        return iter(self.matrix()[::-1])

    def __getitem__(self, key: Any) -> Any:
        return self.matrix()[key]

    def __setitem__(self,
        key: Any,
        value: Any
    ) -> None:
        # through the matrix and back: a write is rare next to a clock
        matrix = self.matrix().copy()
        matrix[key] = value
        _pack(matrix, self.blocks)

        matrix.flags.writeable = False
        self._matrix = matrix

    def __getattr__(self, name: str) -> Any:
        # the rest of the array interface (sum, T, astype, flags, size, ...)
        # is the matrix's; private names are not, so that a slot read before
        # it is set fails as it should
        if name.startswith("_"):
            raise AttributeError(name)

        return getattr(self.matrix(), name)

    def tolist(self) -> list[list[int]]:
        return self.matrix().tolist()

    def copy(self) -> np.ndarray:
        """A writable copy of the matrix, as `ndarray.copy` gives."""
        return self.matrix().copy()

    def __repr__(self) -> str:
        return f"SlicedStates({self.matrix()!r})"

    # ── Copying and pickling ────────────────────────────────────────────────

    def __deepcopy__(self, memo: dict[int, Any]) -> "SlicedStates":
        return SlicedStates(self.blocks.copy(), self.rows)

    def __reduce__(self) -> tuple[Any, tuple]:
        # the blocks' width depends on the processor, so the states travel as
        # the matrix and are sliced again for the one they are loaded on
        return (SlicedStates.from_matrix, (self.matrix().copy(),))
