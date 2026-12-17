"""The bit-sliced layout of `Compilation.Sliced`.

In groups of $`64 W`$ states, block $`k`$ of group $`g`$ holds bit $`k`$ of
states $`64 W g, \\dots, 64 W g + 64 W - 1`$, state $`64 W g + r`$ at bit
$`r \\bmod 64`$ of word $`\\lfloor r / 64 \\rfloor`$. The batch sizes below
fall on and either side of the boundaries of words and groups.
"""
import copy
import pickle

import numpy as np
import pytest

from FRLab.Compilation import Sliced


@pytest.mark.parametrize("words", [1, 2, 4, 8])
@pytest.mark.parametrize("rows", [1, 63, 64, 65, 511, 512, 513, 1000])
def test_states_go_to_blocks_and_back(words, rows):
    states = np.random.default_rng(rows).integers(0, 2, (rows, 11), dtype=np.uint8)

    blocks = Sliced.to_blocks(states, words)

    assert blocks.shape == (Sliced.group_count(rows, words), 11, words)
    assert np.array_equal(Sliced.from_blocks(blocks, rows), states)


def test_a_state_sits_at_its_bit_of_its_word():
    words = 2
    states = np.zeros((200, 3), np.uint8)
    # state 64*2 + 70 = 198 is in group 1, row 70: word 1, bit 6
    states[198, 2] = 1

    blocks = Sliced.to_blocks(states, words)

    assert blocks.shape == (2, 3, 2)
    assert np.count_nonzero(blocks) == 1
    assert blocks[1, 2, 1] == np.uint64(1) << np.uint64(6)


def test_width_converts_the_first_bits_only():
    # a function of fewer bits than the register reads a prefix of its blocks
    states = np.random.default_rng(1).integers(0, 2, (70, 8), dtype=np.uint8)
    blocks = Sliced.to_blocks(states, 1, width=5)

    assert blocks.shape == (2, 5, 1)
    assert np.array_equal(Sliced.from_blocks(blocks, 70), states[:, :5])


def test_sliced_states_read_as_their_matrix():
    matrix = np.random.default_rng(2).integers(0, 2, (700, 9), dtype=np.uint8)
    states = Sliced.SlicedStates.from_matrix(matrix)

    assert states.shape == (700, 9)
    assert len(states) == 700
    assert states.ndim == 2
    assert np.array_equal(states, matrix)
    assert states[3].tolist() == matrix[3].tolist()
    assert states[4, 5] == matrix[4, 5]
    assert [row.tolist() for row in states] == matrix.tolist()

    # numpy functions, operators and the rest of the array interface see the
    # matrix
    assert np.array_equal(states ^ 1, matrix ^ 1)
    assert (states == matrix).all()
    assert states.sum() == matrix.sum()
    assert states.T.shape == (9, 700)

    # a copy is a plain array, and writing it leaves the states as they were
    copied = states.copy()
    copied[0, 0] ^= 1
    assert type(copied) is np.ndarray
    assert states[0, 0] == matrix[0, 0]


def test_writing_sliced_states_changes_their_blocks():
    matrix = np.zeros((70, 4), np.uint8)
    states = Sliced.SlicedStates.from_matrix(matrix, words=1)

    states[66, 3] = 1

    # state 66 is lane 2 of the second group of 64
    assert states.blocks[1, 3, 0] == np.uint64(1) << np.uint64(2)
    assert np.count_nonzero(states.blocks) == 1
    assert states[66, 3] == 1


def test_sliced_states_copy_and_pickle_with_their_values():
    matrix = np.random.default_rng(3).integers(0, 2, (100, 6), dtype=np.uint8)
    states = Sliced.SlicedStates.from_matrix(matrix)
    for restored in (copy.deepcopy(states), pickle.loads(pickle.dumps(states))):
        assert type(restored) is Sliced.SlicedStates
        assert np.array_equal(restored, matrix)
        assert restored.blocks is not states.blocks
