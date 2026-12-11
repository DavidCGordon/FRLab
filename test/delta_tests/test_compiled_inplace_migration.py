"""Delta: the compiled update is one handle, `_compiled`, with no `_compiled_inplace`.

Migration guarded: `FeedbackFunction.compile` used to build two numba
dispatchers, `_compiled(state)` and `_compiled_inplace(state, buffer)`, and
`FeedbackRegister` clocked through the second. It now builds one
`CompiledUpdate` handle, `_compiled`, called as `F(state, out=buffer)` where
`_compiled_inplace` was used, and `FeedbackRegister` calls the kernel through
`FRLab.Compilation.Drivers`. The handle's behavior is specified in
spec_tests/Compilation/test_compilation.py; this file only checks that the old
attribute, and the numba loops in `FeedbackRegister` that took it, are gone.

Delete this file once the change is on main.
"""
import FRLab.FeedbackRegister as register_module
from FRLab.FeedbackFunctions import Fibonacci


def test_compile_no_longer_sets_compiled_inplace():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    assert not hasattr(fn, "_compiled_inplace")


def test_feedback_register_no_longer_defines_numba_loops():
    for name in ("_period_compiled_unsafe_", "_period_compiled_safe_", "_run_compiled_", "update_type"):
        assert not hasattr(register_module, name)
