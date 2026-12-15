"""Tests for FRLab.Threads: the number of threads one operation may use."""
import os
import random
import signal
import sys
import time

import pytest

import FRLab
from FRLab import Threads

from FRLab.BooleanLogic import BooleanANF


def test_one_operation_uses_one_thread_unless_more_are_allowed():
    assert FRLab.get_num_threads() == 1

    FRLab.set_num_threads(3)
    try:
        assert FRLab.get_num_threads() == 3
        pool = Threads.pool()
        assert pool._max_workers == 3
        assert Threads.pool() is pool

        # a different number is a different pool, of that many threads
        FRLab.set_num_threads(2)
        assert Threads.pool() is not pool
        assert Threads.pool()._max_workers == 2

        # the pool an operation already holds still runs what it is given
        assert pool.submit(sum, [1, 2]).result() == 3
    finally:
        FRLab.set_num_threads(1)

    assert FRLab.get_num_threads() == 1


@pytest.mark.parametrize("count", [0, -2, 2.0, True, "4", None])
def test_the_number_of_threads_is_an_int_of_at_least_one(count):
    with pytest.raises(ValueError, match="an int of at least 1"):
        FRLab.set_num_threads(count)
    assert FRLab.get_num_threads() == 1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the platform has no fork")
def test_a_forked_child_multiplies_on_threads_of_its_own(monkeypatch):
    # a fork copies the pool but none of its threads, so a product the child
    # gave to the copied pool would wait forever: the child starts its own
    monkeypatch.setattr(sys.modules["FRLab.BooleanLogic.BooleanANF"], "THREADED_FROM_PAIRS", 2000)

    random.seed(5)
    f = BooleanANF([random.sample(range(100), random.randint(1, 3)) for _ in range(200)])
    g = BooleanANF([random.sample(range(100), random.randint(1, 3)) for _ in range(200)])
    product = f & g

    FRLab.set_num_threads(2)
    try:
        # the parent's pool has run a product, so its threads are started
        assert f & g == product

        child = os.fork()
        if child == 0:
            # the child leaves here whatever happens, never into the rest
            # of the test run
            status = 1
            try:
                assert FRLab.get_num_threads() == 2
                status = 0 if f & g == product else 1
            finally:
                os._exit(status)

        # wait up to a minute for the child, then kill it
        deadline = time.monotonic() + 60
        ended, status = os.waitpid(child, os.WNOHANG)
        while ended == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
            ended, status = os.waitpid(child, os.WNOHANG)
        if ended == 0:
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)

        assert ended == child, "the child's product never finished"
        assert os.waitstatus_to_exitcode(status) == 0

        # the parent's pool is as it was
        assert f & g == product
    finally:
        FRLab.set_num_threads(1)
