"""Which compiled objects were compiled from which nodes.

A `FeedbackFunction` or `BooleanFunction` that is compiled holds machine code
built from the nodes of its DAG as they stood at `compile()`. Nodes are shared
and mutable: a gate can sit in several functions, and `add_arguments` or an
`in_place` method changes it where it stands. Machine code cannot follow such
a change, so the compiled object is discarded instead, and a register that
clocks it afterwards is told to recompile rather than running the old update.

The record is kept here, outside the nodes, so that nodes carry no extra
attributes (copies, serialization and equality see none of it) and so that
it holds nothing alive: every entry is weak, and disappears with its node,
its owner or the machine code it was recorded for.

An owner is any object with a `_compiled` attribute and an `_invalidate()`
method that discards it.
"""

from collections.abc import Iterable
from typing import Any
from weakref import WeakKeyDictionary, ref

# node -> the (owner, compiled) pairs compiled from it, both held weakly
_compiled_from: WeakKeyDictionary[Any, list[tuple[ref, ref]]] = WeakKeyDictionary()


def track_compiled(
    owner: Any,
    compiled: Any,
    roots: Iterable[Any]
) -> None:
    """Record that `owner` compiled `compiled` from every node under `roots`.

    :param owner: The object holding the compiled code as `_compiled`.
    :type owner: Any
    :param compiled: The compiled handle `owner` now holds.
    :type compiled: Any
    :param roots: The root nodes compiled, and any other object whose change
        should discard the compiled code (such as a token standing for the
        list of roots). A root with a `postorder` method is recorded with
        every node under it; any other object is recorded alone, and must be
        hashable and weakly referenceable.
    :type roots: Iterable[Any]
    """
    entry = (ref(owner), ref(compiled))
    seen: set[Any] = set()

    for root in roots:
        if hasattr(root, "postorder"):
            # roots share nodes, so each is walked only below what is recorded
            nodes = list(root.postorder(stop=seen.__contains__))
        else:
            nodes = [root]

        for node in nodes:
            seen.add(node)
            if node in _compiled_from:
                # drop what earlier compiles left, so recompiling in a loop
                # does not grow the record
                entries = [e for e in _compiled_from[node] if _owner_holding(e) is not None]
                entries.append(entry)
                _compiled_from[node] = entries
            else:
                _compiled_from[node] = [entry]


def invalidate_compiled(nodes: Iterable[Any]) -> None:
    """Discard the compiled code of every owner that compiled one of `nodes`.

    Call it before changing the nodes, with every node changed. An owner is
    only told if it still holds the code recorded with the node: one that has
    since recompiled from other nodes keeps its new code.

    :param nodes: The nodes being changed. Iterated only if anything at all
        is compiled, so a lazy walk such as `fn.postorder()` costs nothing
        while nothing is.
    :type nodes: Iterable[Any]
    """
    if not _compiled_from:
        return

    for node in nodes:
        if node not in _compiled_from:
            continue
        for entry in _compiled_from.pop(node):
            owner = _owner_holding(entry)
            if owner is not None:
                owner._invalidate()


def _owner_holding(entry: tuple[ref, ref]) -> Any:
    """The entry's owner, if it is alive and still holds the entry's compiled code."""
    owner_ref, compiled_ref = entry
    owner = owner_ref()
    compiled = compiled_ref()
    if owner is None or compiled is None or getattr(owner, "_compiled", None) is not compiled:
        return None
    return owner
