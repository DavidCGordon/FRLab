"""Backends: turn a lowered `Program`, or generated Python, into machine code with a C ABI.

`LLVM` emits LLVM IR for a `Program` and compiles it with llvmlite; `Numba`
compiles the Python that `generate_python` writes, for nodes `Lowering` cannot
lower. Both return the address of a kernel the drivers in `Drivers` call.
"""
