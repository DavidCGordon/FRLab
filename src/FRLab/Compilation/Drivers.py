"""Drivers: compiled loops that apply a kernel many times, called by address.

A kernel is machine code with a C signature, produced by either backend
(`Backends.LLVM` or `Backends.Numba`), and known to the drivers only by its
address. Each driver is a numba function with a declared signature, compiled
once and cached on disk, that takes that address as an integer and calls the
kernel through it (`_call_into`, `_call_value`). One compiled driver therefore
serves every register, and no driver is recompiled for a new kernel.

Calls from Python into a kernel go through these numba functions rather than
ctypes: in the measurements of
docs/architecture/compilation/compilation-design/Measurements.md (Table 3) a
call through numba cost about 166 ns from Python against about 1.4 µs through
ctypes.

A kernel reads and writes exactly the number of bits it was compiled for, and
checks nothing itself, so every driver takes that number and checks the arrays
it is given against it before the first call: a mismatch raises `ValueError`
instead of reading or writing past the end of an array. That costs one
comparison per call, or one per loop, and makes the drivers safe whatever
calls them.

The period searches are the loops `FeedbackRegister` used before this package,
with the update called by address: an unsafe search for the first repeat of
the starting state, and Brent's cycle detection (`Brent1980`), which also
finds the preperiod (docs/architecture/registers/Compiled Evaluation.md §3).
"""
import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic

from FRLab.Compilation.Sliced import pack_group, unpack_group

u8 = types.uint8
u64 = types.uint64
intp = types.intp
_period_result = types.Optional(types.Tuple([u64, u64]))

# A batch of states a driver only reads may be read-only, as the matrix a
# batch register's states are read as is; both forms are declared, so that
# either matches a signature exactly and the call takes numba's fast path.
_batch = u8[:, ::1]
_read_only_batch = types.Array(u8, 2, "C", readonly=True)


def _for_any_batch(*before, after=()):
    """The two signatures of a driver reading a batch: writable, and read-only."""
    return [types.void(*before, batch, *after) for batch in (_batch, _read_only_batch)]


def emit_kernel_call(
    builder: ir.IRBuilder,
    address: ir.Value,
    data: list[ir.Value],
    returns_bit: bool
) -> ir.Value:
    """Emit a call to the kernel at `address`, an integer, on the given data pointers.

    This is the kernel's C signature, in one place: `void k(const u8 *in, u8 *out)`
    for an update, and `u8 k(const u8 *in)` for a function. The pointers are
    passed as byte pointers whatever the element type of the arrays they point
    into, since a bit-sliced kernel reads the same signature over words.
    """
    byte_pointer = ir.IntType(8).as_pointer()
    result = ir.IntType(8) if returns_bit else ir.VoidType()
    kernel_type = ir.FunctionType(result, [byte_pointer] * len(data))

    kernel = builder.inttoptr(address, kernel_type.as_pointer())
    return builder.call(kernel, [builder.bitcast(pointer, byte_pointer) for pointer in data])


@intrinsic
def _call_into(typingctx, address, source, target):
    """Call an update's kernel at `address`, reading `source` and writing `target`."""
    signature = types.void(address, source, target)

    def codegen(context, builder, sig, args):
        source_data = context.make_array(sig.args[1])(context, builder, value=args[1]).data
        target_data = context.make_array(sig.args[2])(context, builder, value=args[2]).data
        emit_kernel_call(builder, args[0], [source_data, target_data], returns_bit=False)
        return context.get_dummy_value()

    return signature, codegen


@intrinsic
def _call_value(typingctx, address, source):
    """Call a function's kernel at `address` on `source`, and return the bit it computes."""
    signature = types.uint8(address, source)

    def codegen(context, builder, sig, args):
        source_data = context.make_array(sig.args[1])(context, builder, value=args[1]).data
        return emit_kernel_call(builder, args[0], [source_data], returns_bit=True)

    return signature, codegen


@njit(cache=True)
def clock_times(address, state, clocks):
    """Clock a copy of `state` `clocks` times with the kernel at `address`, the two buffers taking turns.

    For timing a kernel as a loop calls it: on bytes, or on the words of the
    packed layout, the kernel's signature being the same.
    """
    current = state.copy()
    spare = np.empty_like(current)
    for _ in range(clocks):
        _call_into(address, current, spare)
        current, spare = spare, current
    return current


@intrinsic
def call_at(typingctx, address, source, target):
    """Call a kernel at `address`, reading memory at the address `source` and writing the array `target`.

    For numba code that holds the memory it reads as an address, such as one
    group of a batch register's blocks (`NumbaRegister.batch_view`).
    """
    signature = types.void(address, source, target)

    def codegen(context, builder, sig, args):
        source_data = builder.inttoptr(args[1], ir.IntType(8).as_pointer())
        target_data = context.make_array(sig.args[2])(context, builder, value=args[2]).data
        emit_kernel_call(builder, args[0], [source_data, target_data], returns_bit=False)
        return context.get_dummy_value()

    return signature, codegen


@intrinsic
def _call_packed_unsafe(typingctx, address, words, limit):
    """Call a packed kernel's `u64 packed_period_unsafe(const u64 *in, u64 limit)` (`Backends.LLVM.packed_ir`)."""
    signature = u64(address, words, limit)

    def codegen(context, builder, sig, args):
        data = context.make_array(sig.args[1])(context, builder, value=args[1]).data
        function_type = ir.FunctionType(ir.IntType(64), [data.type, ir.IntType(64)])
        function = builder.inttoptr(args[0], function_type.as_pointer())
        return builder.call(function, [data, args[2]])

    return signature, codegen


@intrinsic
def _call_packed_safe(typingctx, address, words, limit, out):
    """Call a packed kernel's `u8 packed_period_safe(const u64 *in, u64 limit, u64 *out)`."""
    signature = u8(address, words, limit, out)

    def codegen(context, builder, sig, args):
        data = context.make_array(sig.args[1])(context, builder, value=args[1]).data
        out_data = context.make_array(sig.args[3])(context, builder, value=args[3]).data
        function_type = ir.FunctionType(ir.IntType(8), [data.type, ir.IntType(64), out_data.type])
        function = builder.inttoptr(args[0], function_type.as_pointer())
        return builder.call(function, [data, args[2], out_data])

    return signature, codegen


@njit(types.void(intp, intp, u8[::1], u8[::1]), cache=True)
def step(address, size, state, out):
    """Write the successor of `state` into `out`, which must be a different array."""
    if state.shape[0] != size or out.shape[0] != size:
        raise ValueError("the state's length is not the size the update was compiled for")
    _call_into(address, state, out)


@njit(inline="always")
def overlap(a, b):
    """Whether two arrays share any byte: whether their byte ranges intersect."""
    # compared as unsigned integers of one width: numba compares a mix of
    # signed and unsigned integers as floats
    a_start, b_start = np.uintp(a.ctypes.data), np.uintp(b.ctypes.data)
    return a_start < b_start + np.uintp(b.nbytes) and b_start < a_start + np.uintp(a.nbytes)


@njit(types.void(intp, intp, u8[::1], u8[::1]), cache=True)
def step_into(address, size, state, out):
    """`step` for arrays from a caller: `out` may be any array, and is checked not to overlap `state`."""
    if state.shape[0] != size:
        raise ValueError("the state's length is not the size the update was compiled for")
    if out.shape[0] != size:
        raise ValueError("out does not have the shape of the result")
    if overlap(state, out):
        raise ValueError("out must not overlap the input")

    _call_into(address, state, out)


@njit(u8[::1](intp, intp, u8[::1]), cache=True)
def step_new(address, size, state):
    """The successor of `state` as a new array, after checking its length."""
    if state.shape[0] != size:
        raise ValueError("the state's length is not the size the update was compiled for")

    out = np.empty(size, np.uint8)
    _call_into(address, state, out)
    return out


@njit(u8(intp, intp, u8[::1]), cache=True)
def evaluate(address, width, state):
    """A function's value on `state`, after checking that `state` is long enough."""
    if state.shape[0] < width:
        raise ValueError("the state is shorter than the highest bit the function reads")
    return _call_value(address, state)


@njit(_for_any_batch(intp, intp, after=(u8[:, ::1],)), cache=True)
def step_rows(address, size, states, out):
    """Write the successor of each row of `states` into the same row of `out`."""
    if states.shape[1] != size or out.shape[0] != states.shape[0] or out.shape[1] != size:
        raise ValueError("the states' length is not the size the update was compiled for")

    for row in range(states.shape[0]):
        _call_into(address, states[row], out[row])


@njit(_for_any_batch(intp, intp, after=(u8[::1],)), cache=True)
def evaluate_rows(address, width, states, out):
    """Write a function's value on each row of `states` into `out`."""
    if states.shape[1] < width or out.shape[0] != states.shape[0]:
        raise ValueError("the states are shorter than the highest bit the function reads")

    for row in range(states.shape[0]):
        out[row] = _call_value(address, states[row])


@njit(_for_any_batch(intp, intp, intp, intp, after=(u8[:, ::1],)), cache=True)
def step_sliced(address, words, width, outputs, states, out):
    """Apply a bit-sliced kernel to every row of `states`, writing row by row into `out`.

    The kernel reads `width` input blocks and writes `outputs` output blocks.
    Rows are taken `64 * words` at a time. Bit `k` of row `r` of a group is
    placed in bit `r mod 64` of word `r // 64` of input block `k`; the kernel
    computes every output block at once, and output bit `j` of row `r` is read
    back from the same position of block `j`. Bits of the state from `width`
    on are not read by the kernel and are not transposed.
    """
    rows = states.shape[0]
    if states.shape[1] < width or out.shape[0] != rows or out.shape[1] != outputs:
        raise ValueError("the states or out do not have the shape the kernel was compiled for")

    # one group at a time, so that its bits stay in cache from packing to unpacking
    lanes = 64 * words
    blocks_in = np.zeros((width, words), np.uint64)
    blocks_out = np.zeros((outputs, words), np.uint64)
    for first in range(0, rows, lanes):
        count = min(lanes, rows - first)
        pack_group(states, first, count, blocks_in)
        _call_into(address, blocks_in, blocks_out)
        unpack_group(blocks_out, first, count, out)


@njit(types.void(intp, intp, intp, intp, u64[:, :, ::1], u64[:, :, ::1]), cache=True)
def step_blocks(address, words, width, outputs, blocks, out):
    """Apply a bit-sliced kernel to every group of a batch that is already bit-sliced.

    `blocks` and `out` are in the layout of `Sliced`, `(groups, bits, words)`:
    the kernel reads the first `width` blocks of each group of `blocks`, and
    writes `outputs` blocks into the same group of `out`.
    """
    if (blocks.shape[1] < width or blocks.shape[2] != words or out.shape[0] != blocks.shape[0]
            or out.shape[1] != outputs or out.shape[2] != words):
        raise ValueError("the blocks do not have the shape the kernel was compiled for")

    for g in range(blocks.shape[0]):
        _call_into(address, blocks[g], out[g])


@njit(types.void(u8[::1], u8[::1], intp, intp, types.Optional(u64)), cache=True)
def run(state, prev_state, address, size, limit):
    """A compiled generator: yield, then clock `state` in place, `limit` times or forever.

    The register's arrays are updated in place, so the arrays its caller holds
    as `_state` and `_prev_state` are the current and previous states at every
    yield: the current state is copied into `prev_state`, and the kernel writes
    its successor back into `state`. Resuming a compiled generator costs less
    than a call from Python into a compiled function, which is why `run` is
    this rather than a Python loop over `step`.
    """
    if state.shape[0] != size or prev_state.shape[0] != size:
        raise ValueError("the state's length is not the size the update was compiled for")

    count = 0
    while limit is None or count < limit:
        yield
        prev_state[:] = state
        _call_into(address, prev_state, state)
        count += 1


@njit(types.void(intp, intp, u8[::1], u8[:, ::1], intp), cache=True)
def run_into(address, size, state, states, count):
    """Write `state` and its next `count` successors into the first `count + 1` rows of `states`.

    Row 0 is `state` and row `i + 1` the successor of row `i`, so one call
    from Python computes `count` clocks. A buffered `FeedbackRegister.run`
    hands out rows 0 to `count - 1` and starts its next call from row `count`.
    """
    if state.shape[0] != size or states.shape[1] != size:
        raise ValueError("the state's length is not the size the update was compiled for")
    if count < 0 or states.shape[0] <= count:
        raise ValueError("states does not have a row for every state to write")

    states[0] = state
    for i in range(count):
        _call_into(address, states[i], states[i + 1])


@njit(types.boolean(u8[::1], u8[::1]), cache=True)
def _same_state(a, b):
    """Whether two states are equal, stopping at the first cell that differs.

    `np.all(a == b)` builds a temporary array on every call, which cost more
    than the update itself in the period loops
    (docs/architecture/registers/Compiled Evaluation.md §3).
    """
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


@njit(_period_result(u8[::1], intp, intp, u64), cache=True)
def period_unsafe(state, address, size, limit):
    """The first count of clocks after which the state repeats, searching up to `limit`.

    The result is `(period, 0)`, or None if the starting state does not recur
    within `limit` clocks, which happens for a register that is not a bijection
    even when its period is shorter.
    """
    if state.shape[0] != size:
        raise ValueError("the state's length is not the size the update was compiled for")

    prev_state = np.zeros_like(state)
    init_state = state.copy()
    state = state.copy()

    state, prev_state = prev_state, state
    _call_into(address, prev_state, state)

    for count in range(1, limit + 1):
        if _same_state(state, init_state):
            return (np.uint64(count), np.uint64(0))

        state, prev_state = prev_state, state
        _call_into(address, prev_state, state)

    return None


@njit(_period_result(u8[::1], intp, intp, u64), cache=True)
def period_safe(state, address, size, limit):
    """The period and preperiod of the sequence of states, by Brent's cycle detection.

    The result is `(period, preperiod)`, or None if no repeat is found within
    `limit` clocks of the search's first phase.
    """
    if state.shape[0] != size:
        raise ValueError("the state's length is not the size the update was compiled for")

    slow_state = state.copy()
    fast_state = state.copy()
    slow_prev_state = np.zeros_like(state)
    fast_prev_state = np.zeros_like(state)

    fast_state, fast_prev_state = fast_prev_state, fast_state
    _call_into(address, fast_prev_state, fast_state)

    period = 1
    power = 1

    while not _same_state(slow_state, fast_state):
        # time to start a new power of two
        if power == period:
            slow_state = fast_state.copy()
            period = 0
            power *= 2

        fast_state, fast_prev_state = fast_prev_state, fast_state
        _call_into(address, fast_prev_state, fast_state)
        period += 1

        if period > limit:
            return None

    # the first repeat: start both at the beginning, the fast one `period` ahead
    slow_state = state.copy()
    fast_state = state.copy()
    for _ in range(period):
        fast_state, fast_prev_state = fast_prev_state, fast_state
        _call_into(address, fast_prev_state, fast_state)

    preperiod = 0
    while not _same_state(slow_state, fast_state):
        slow_state, slow_prev_state = slow_prev_state, slow_state
        _call_into(address, slow_prev_state, slow_state)
        fast_state, fast_prev_state = fast_prev_state, fast_state
        _call_into(address, fast_prev_state, fast_state)
        preperiod += 1

    return (np.uint64(period), np.uint64(preperiod))


@njit(_period_result(u8[::1], intp, intp, intp, u64, types.boolean), cache=True)
def period_packed(state, address, size, words, limit, safe):
    """The period from `state` on the packed layout, by the search the kernel at `address` inlines.

    The state, one cell per byte, is packed into `words` 64-bit words, cell
    `i` at bit `i mod 64` of word `i // 64`, and the search of
    `Backends.LLVM.packed_ir` runs on it: Brent's when `safe`, which gives
    `(period, preperiod)`, or the search for the first return, which gives
    `(period, 0)`. None if it gave up at `limit`, as `period_safe` and
    `period_unsafe` do.
    """
    if state.shape[0] != size or words * 64 < size:
        raise ValueError("the state's length is not the size the update was compiled for")

    packed = np.zeros(words, np.uint64)
    for i in range(size):
        if state[i]:
            packed[i >> 6] |= np.uint64(1) << np.uint64(i & 63)

    if not safe:
        count = _call_packed_unsafe(address, packed, limit)
        if count == 0:
            return None
        return (count, np.uint64(0))

    out = np.zeros(2, np.uint64)
    if _call_packed_safe(address, packed, limit, out) == 0:
        return None
    return (out[0], out[1])


# ── Periods of a batch held bit-sliced ──────────────────────────────────────
#
# A batch's sequence of states is the sequence of the tuple of its states, so
# its period is the least common multiple of theirs, the first count of clocks
# after which every state has recurred together, and its preperiod the largest
# of theirs. Brent's search finds both on the tuple, exactly as on one state,
# with every lane of the blocks clocked by one kernel call per group.


@njit(inline="always")
def _step_groups(address, source, target):
    for g in range(source.shape[0]):
        _call_into(address, source[g], target[g])


@njit(cache=True)
def same_blocks(a, b, rows):
    """Whether two batches of bit-sliced states are equal in their first `rows` lanes.

    The lanes past `rows` in the last group are padding: zero states that are
    clocked with the rest, whose own cycle must not count.
    """
    # every group but the last: all lanes are states
    groups, width, words = a.shape
    for g in range(groups - 1):
        for k in range(width):
            for w in range(words):
                if a[g, k, w] != b[g, k, w]:
                    return False

    # the last group: only its first `lanes` lanes are states
    last = groups - 1
    lanes = rows - 64 * words * last
    for w in range(words):
        valid = min(64, max(0, lanes - 64 * w))
        if valid == 0:
            break

        mask = (
            np.uint64(0xFFFFFFFFFFFFFFFF) if valid == 64
            else (np.uint64(1) << np.uint64(valid)) - np.uint64(1)
        )
        for k in range(width):
            if (a[last, k, w] ^ b[last, k, w]) & mask:
                return False

    return True


_batch_blocks = u64[:, :, ::1]


@njit(_period_result(_batch_blocks, intp, intp, intp, intp, u64), cache=True)
def period_blocks_unsafe(blocks, rows, address, words, size, limit):
    """The first count of clocks after which every state of the batch has recurred together.

    As `period_unsafe`, for the tuple of states: `(period, 0)`, or None if the
    batch does not return to its start within `limit` clocks.
    """
    if blocks.shape[1] != size or blocks.shape[2] != words:
        raise ValueError("the blocks do not have the shape the kernel was compiled for")

    start = blocks.copy()
    state = blocks.copy()
    spare = np.empty_like(blocks)
    for count in range(1, limit + 1):
        _step_groups(address, state, spare)
        state, spare = spare, state
        if same_blocks(state, start, rows):
            return (np.uint64(count), np.uint64(0))

    return None


@njit(_period_result(_batch_blocks, intp, intp, intp, intp, u64), cache=True)
def period_blocks_safe(blocks, rows, address, words, size, limit):
    """The period and preperiod of a batch's sequence of states, by Brent's cycle detection.

    As `period_safe`, for the tuple of states: `(period, preperiod)`, the
    least common multiple of the states' periods and the largest of their
    preperiods, or None if no repeat is found within `limit` clocks of the
    search's first phase.
    """
    if blocks.shape[1] != size or blocks.shape[2] != words:
        raise ValueError("the blocks do not have the shape the kernel was compiled for")

    slow = blocks.copy()
    fast = np.empty_like(blocks)
    spare = np.empty_like(blocks)
    _step_groups(address, blocks, fast)

    period = 1
    power = 1
    while not same_blocks(slow, fast, rows):
        # time to start a new power of two
        if power == period:
            slow[:] = fast
            period = 0
            power *= 2

        _step_groups(address, fast, spare)
        fast, spare = spare, fast
        period += 1

        if period > limit:
            return None

    # the first repeat: start both at the beginning, the fast one `period` ahead
    slow[:] = blocks
    fast[:] = blocks
    for _ in range(period):
        _step_groups(address, fast, spare)
        fast, spare = spare, fast

    preperiod = 0
    slow_spare = np.empty_like(blocks)
    while not same_blocks(slow, fast, rows):
        _step_groups(address, slow, slow_spare)
        slow, slow_spare = slow_spare, slow
        _step_groups(address, fast, spare)
        fast, spare = spare, fast
        preperiod += 1

    return (np.uint64(period), np.uint64(preperiod))
