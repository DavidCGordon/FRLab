"""Compilation of Boolean functions and feedback-function updates to machine code.

`FeedbackFunction.compile` and `BooleanFunction.compile` are built on
`compile_update` and `compile_function`, which return a handle
(`CompiledUpdate`, `CompiledFunction`) callable on one state or on a batch of
states. `FeedbackRegister` runs its compiled clock, run and period loops
through the drivers in `Drivers`, which take a kernel's address.

The design, and what is still to come, is in
docs/architecture/compilation/Compilation Design.md.
"""
from FRLab.Compilation.Runtime import (
    BACKENDS,
    CompiledFunction,
    CompiledUpdate,
    compile_function,
    compile_update,
)

# registers the handles' numba types, so that numba.njit functions accept them
from FRLab.Compilation import NumbaTypes

# njit is numba.njit with NumbaPipeline, which compiles generator expressions
# as loops; importing the module also teaches numba's array comprehensions
# the length of a register's run
from FRLab.Compilation.NumbaComprehensions import NumbaPipeline, njit
