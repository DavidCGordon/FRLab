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
should therefore stay bit-sliced in between, as a batch `FeedbackRegister`
does, and be converted only when it is read.
"""
import numpy as np
from numba import njit, types

u8, u64, intp = types.uint8, types.uint64, types.intp


def group_count(rows: int, words: int) -> int:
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
        word = r >> 6
        shift = np.uint64(r & 63)
        row = states[first + r]
        for k in range(blocks.shape[0]):
            blocks[k, word] |= np.uint64(row[k] & 1) << shift


@njit(inline="always")
def unpack_group(blocks, first, count, out):
    """Write one group's blocks, `(width, words)`, into rows `first` to `first + count - 1` of `out`."""
    if blocks.shape[0] < 8:
        # few bits per state, such as the one bit of a function's value: a
        # state at a time would pay its loop for a byte or two, so this goes
        # a block's word at a time, its 64 bits into 64 consecutive states
        # (written as a product, not a shift: with `word << 6`, LLVM leaves the
        # inner loop scalar, six times slower when the value is one bit)
        for word in range(blocks.shape[1]):
            base = 64 * word
            if base >= count:
                break
            n = min(64, count - base)
            for k in range(blocks.shape[0]):
                bits = blocks[k, word]
                for b in range(n):
                    out[first + base + b, k] = np.uint8((bits >> np.uint64(b)) & np.uint64(1))
        return
    for r in range(count):
        word = r >> 6
        shift = np.uint64(r & 63)
        row = out[first + r]
        for k in range(blocks.shape[0]):
            row[k] = np.uint8((blocks[k, word] >> shift) & np.uint64(1))


# read-only, so that writable states and those a BatchRegister gives out are both accepted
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


def to_blocks(states: np.ndarray, words: int, width: int | None = None) -> np.ndarray:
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


def from_blocks(blocks: np.ndarray, rows: int, out: np.ndarray | None = None) -> np.ndarray:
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
