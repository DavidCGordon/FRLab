"""The threads one FRLab operation may use.

The compiled kernels of `BooleanLogic/GradedANF.py` release the GIL, so
operations on different polynomials already run at once on a caller's own
threads. One operation uses one thread unless `set_num_threads` allows it
more: the product of two large `BooleanANF` polynomials is then cut into
sub-products that run on a pool of that many threads
(docs/architecture/boolean-logic/Graded ANF.md §2, "Products on threads").
"""
import os
import threading
from concurrent.futures import ThreadPoolExecutor

_count = 1
_pool: ThreadPoolExecutor | None = None
# held while the count and the pool are read or changed together, so the
# pool is always one of the current count's
_lock = threading.Lock()


def get_num_threads() -> int:
    """The number of threads one operation may use.

    :return: The number set by `set_num_threads`; 1 if none was.
    :rtype: int
    """
    return _count


def set_num_threads(count: int) -> None:
    """Set the number of threads one operation may use.

    With 1, the default, FRLab starts no thread. The results of every
    operation are the same for any number.

    :param count: The number of threads, at least 1.
    :type count: int
    :raises ValueError: If `count` is not an int of at least 1.
    """
    global _count, _pool
    if type(count) is not int or count < 1:
        raise ValueError(f"the number of threads is an int of at least 1, not {count!r}")

    with _lock:
        if count != _count:
            # an operation running on the old pool keeps it until it
            # finishes; the pool's threads end when nothing holds it
            _pool = None
        _count = count


def pool() -> ThreadPoolExecutor:
    """The pool of `get_num_threads()` threads, started when first asked for.

    It is for FRLab's own operations, none of which runs another on it: a
    task on the pool that waited for a second task on it could wait forever,
    every thread being taken by tasks that wait.

    :return: The pool.
    :rtype: ThreadPoolExecutor
    """
    global _pool
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(_count, thread_name_prefix="FRLab")
        return _pool


def _start_afresh() -> None:
    """Forget the pool and the lock, in a child process made by `fork`.

    A fork copies the pool but none of its threads, and copies the lock as
    it was, held or not: work given to that pool would never run. The child
    keeps the number of threads and starts a pool of its own when it first
    needs one.
    """
    global _pool, _lock
    _pool = None
    _lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_start_afresh)
