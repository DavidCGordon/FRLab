# Linear Complexity and Monomial estimation
import numba

# Other libs
import numpy as np
from numba.core import types as nb_types

from FRLab.Tools.RootCounting.JordanSet import JordanSet
from FRLab.Tools.RootCounting.MonomialProfile import MonomialProfile, TermSet
from FRLab.Tools.RootCounting.RootExpression import RootExpression

i32 = nb_types.int32

# use the iterator and convert output to a RE
def re_compute_single_mesh(
    sizes,
    degrees,
    locked_list: list | None = None
):
    deg_arr = np.array(degrees, dtype='int32')
    size_arr = np.array(sizes, dtype='int32')
    if not locked_list:
        locked_arr = np.ones_like(size_arr)
    else:
        locked_arr = np.array(locked_list, dtype = 'int32')
        assert (len(sizes) == len(locked_arr))

    # every yielded vector in one compiled call, read back as Python ints; the
    # iterator zeroes the size of a locked block in place, so the sizes are
    # read after it has run
    outputs = _re_mesh_outputs(size_arr,deg_arr,locked_arr).tolist()
    block_sizes = size_arr.tolist()

    root_table = {}
    for output in outputs:
        # convert tuple to jset
        field = []
        counts = []
        for size, count in zip(block_sizes,output):
            # a locked block (size zeroed) contributes no field
            if count != 0 and size != 0:
                field.append(size)
                counts.append(count)

        # a vector whose weight lies only in locked blocks has no roots: an
        # empty field here would otherwise read as the root 1, which only a
        # constant in the chaining can supply (added by the caller)
        if not field:
            continue

        field_tuple = tuple(sorted(field))
        js = JordanSet({k:min(k,v) for k,v, in zip(field,counts)}, {1})

        # add to the table
        if field_tuple in root_table:
            root_table[field_tuple].add(js)
        else:
            root_table[field_tuple] = {js}

    return RootExpression(root_table)


# use the iterator and convert output to a MP
def mp_compute_single_mesh(sizes,degrees):
    deg_arr = np.array(degrees, dtype='int32')
    size_arr = np.array(sizes, dtype='int32')
    locked_arr = np.ones_like(size_arr)

    outputs = _re_mesh_outputs(size_arr,deg_arr,locked_arr).tolist()
    block_sizes = size_arr.tolist()

    ts_set = set()
    for output in outputs:
        # convert tuple to termset
        totals = {}
        counts = {}
        for block_id, (size, count) in enumerate(zip(block_sizes,output)):
            if count != 0:
                totals[block_id] = size
                counts[block_id] = min(size,count)
        ts_set.add(TermSet(totals,counts))

    return MonomialProfile(ts_set)


# return arrays representing all the JordanSets
# (no declared signature: one would fix the return type to the yielded array's,
# and a generator returns None when it ends; _re_mesh_outputs, which has one,
# compiles it at import)
@numba.njit
def _re_mesh_iterator(sizes, degrees, locked_list):
    sizes *= locked_list

    # create the values matrix:
    values = degrees.copy()
    for i in range(1,len(values)):
        values[i] = degrees[i] * values[i-1]

    arr = np.zeros((len(degrees),len(degrees)),dtype='int32')
    arr[0][len(degrees)-1] = 1

    depth = 0

    yield arr[depth]
    while depth >= 0:
        block = (len(degrees)-1)-depth

        # return condition
        max_depth_reached = (depth == len(degrees)-1)
        no_more_trades = (arr[depth][block] == 0)
        # end_saturated = np.all((arr[depth] > sizes)[:block])
        # or end_saturated:
        if max_depth_reached or no_more_trades:
            depth -= 1
            continue

        # update using the given trades
        num_traded = max(1, arr[depth][block] - sizes[block])
        arr[depth][block] -= num_traded
        arr[depth][block-1] += num_traded * degrees[block]

        # yield before moving down tree (pre-order)
        row = arr[depth]

        # ensure uniqueness in the assignments to the saturated field by only
        # yielding assignments where all extra is in the leftmost saturated field
        # (a block is saturated when its weight is at least its size)
        leftmost_assignment = True
        first_idx_already_found = False
        for i in range(len(degrees)):
            if row[i] >= sizes[i]:
                if first_idx_already_found:
                    if (row[i] > sizes[i]):
                        leftmost_assignment = False
                        break
                else:
                    first_idx_already_found = True

        # check additionally, that any partially filled field can't be incremented further.
        # if it can, then that assignment is strictly better, so don't yield this one.
        # The excess sum(max(0, k_j - s_j) * values[j]) is worth excess / values[p]
        # units at a partially filled block p (0 < k_p < s_p); the rule fires when
        # that is at least 1. Scalar loops, so a step allocates nothing.
        fillable_space = False
        if leftmost_assignment:
            excess = 0
            for i in range(len(degrees)):
                if row[i] > sizes[i]:
                    excess += (row[i] - sizes[i]) * values[i]
            for p in range(len(degrees)):
                if 0 < row[p] and row[p] < sizes[p]:
                    # the quotient as a float, as an array division would give it:
                    # by 0 it is inf when the excess is positive and nan at 0
                    if values[p] == 0:
                        worth_a_unit = excess > 0
                    else:
                        worth_a_unit = excess / values[p] >= 1
                    if worth_a_unit:
                        fillable_space = True
                        break

        if leftmost_assignment and not fillable_space:
            yield row

        # recurse down tree
        arr[depth + 1] = arr[depth]
        depth += 1


# every vector the iterator yields, in order, one per row
@numba.njit(i32[:, :](i32[:],i32[:],i32[:]))
def _re_mesh_outputs(sizes, degrees, locked_list):
    # the iterator yields a view of its working row, which the next step
    # changes, so each vector is copied as it is collected
    rows = []
    for row in _re_mesh_iterator(sizes, degrees, locked_list):
        rows.append(row.copy())

    outputs = np.empty((len(rows), len(degrees)), dtype=np.int32)
    for k in range(len(rows)):
        outputs[k] = rows[k]
    return outputs
