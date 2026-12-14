"""Delta: the list-based clock-controlled generators of `FRLab.Tools.ClockControlled` are gone.

Removal guarded: `Tools/ClockControlled.py` held `shrinking_generator`,
`self_shrinking_generator` and `alternating_step_generator`, which combined
bit lists. The module is removed; the generators are to return as registers
(feedback functions), which no spec test specifies yet. The linear-complexity
values the removed tests asserted are recorded as measurements in
docs/theory/sequence-operations/Interleaving and Clock-Controlled Registers.md.
This file only checks that the module is gone.

Delete this file once the change is on main.
"""
import importlib

import pytest


def test_the_list_based_generators_module_is_gone():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("FRLab.Tools.ClockControlled")
