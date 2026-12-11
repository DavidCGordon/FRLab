"""The LLVM backend: a `Program` to machine code in this process, through llvmlite.

Every call into llvmlite goes through this module, so that a change in
llvmlite's API between releases is met in one place
(docs/architecture/compilation/Compilation Design.md, Risks).

A program is written as LLVM IR text over a lane type, optimized at the
requested level with LLVM's new pass manager, and compiled for the host
processor by MCJIT. Two lane types exist:

- the byte layout, `i8`: one state bit per byte, so a kernel reads and writes
  `uint8` arrays as `FeedbackRegister` holds them;
- the bit-sliced layout, `<W x i64>` (or `i64` when `W = 1`): bit `k` of
  `64 W` independent states held in one block of `W` words, so each operation
  acts on every state at once. `W` is the widest vector the processor has
  registers for (`slice_words`).

On both, complement is XOR with the all-ones value of the lane, so a program
means the same on every layout
(docs/architecture/compilation/compilation-design/Layouts and Observation.md).
"""
from typing import Any

import llvmlite.binding as llvm

from FRLab.Compilation import IR

_state: dict[str, Any] = {}


def _initialize() -> None:
    if "triple" not in _state:
        llvm.initialize_native_target()
        llvm.initialize_native_asmprinter()
        _state["triple"] = llvm.get_process_triple()
        _state["cpu"] = llvm.get_host_cpu_name()
        try:
            features = llvm.get_host_cpu_features()
            _state["features"] = dict(features)
            _state["feature_string"] = features.flatten()
        except RuntimeError:
            # not every platform reports its features; compile for the base CPU
            _state["features"] = {}
            _state["feature_string"] = ""


def _machine(opt_level: int) -> Any:
    """A new target machine for the host processor.

    Each compilation gets its own: the execution engine takes ownership of the
    machine it is given and frees it with itself, so a machine shared between
    engines would be used after it is freed.
    """
    _initialize()
    target = llvm.Target.from_triple(_state["triple"])
    return target.create_target_machine(cpu=_state["cpu"], features=_state["feature_string"], opt=opt_level)


def _data_layout() -> str:
    """The host's data layout, from a machine kept only for this and never given to an engine."""
    _initialize()
    if "layout" not in _state:
        _state["layout"] = str(_machine(0).target_data)
    return _state["layout"]


def slice_words() -> int:
    """The number of 64-bit words in one bit-sliced block on this processor.

    :return: 8 with AVX-512, 4 with AVX2, 2 with SSE2 or NEON, else 1.
    :rtype: int
    """
    _initialize()
    features = _state["features"]
    if features.get("avx512f"):
        return 8
    if features.get("avx2"):
        return 4
    if features.get("sse2") or features.get("neon"):
        return 2
    return 1


def _body(program: IR.Program, lane: str, ones: str, zero: str) -> tuple[list[str], list[str]]:
    """The instructions computing a program's values, and the name of each output.

    Inputs are loaded from `%in`, block `k` for bit `k`. A constant is written
    as an LLVM constant in place, not computed.
    """
    lines: list[str] = []
    names: list[str] = []
    for i, op in enumerate(program.operations):
        kind = op[0]
        name = f"%v{i}"
        if kind == IR.INPUT:
            lines.append(f"  %p{i} = getelementptr {lane}, ptr %in, i64 {op[1]}")
            lines.append(f"  {name} = load {lane}, ptr %p{i}, align 1" if lane == "i8"
                         else f"  {name} = load {lane}, ptr %p{i}, align 8")
        elif kind == IR.CONST:
            name = ones if op[1] else zero
        elif kind == IR.NOT:
            lines.append(f"  {name} = xor {lane} {names[op[1]]}, {ones}")
        else:
            lines.append(f"  {name} = {kind} {lane} {names[op[1]]}, {names[op[2]]}")
        names.append(name)
    return lines, [names[v] for v in program.outputs]


def _header() -> str:
    _initialize()
    data_layout = _data_layout()
    return f'target triple = "{_state["triple"]}"\ntarget datalayout = "{data_layout}"\n'


def update_ir(program: IR.Program, name: str) -> str:
    """LLVM IR for `void name(const u8 *in, u8 *out)`: one clock on the byte layout.

    Output `j` is written to `out[j]`. The two arrays must not overlap: outputs
    are written as soon as they are computed, before every input has been read.

    :param program: The update.
    :type program: IR.Program
    :param name: The function's symbol.
    :type name: str
    :return: The IR text of the function.
    :rtype: str
    """
    lines, outputs = _body(program, "i8", "1", "0")
    for j, value in enumerate(outputs):
        lines.append(f"  %o{j} = getelementptr i8, ptr %out, i64 {j}")
        lines.append(f"  store i8 {value}, ptr %o{j}, align 1")
    return (f"define void @{name}(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) {{\n"
            + "\n".join(lines) + "\n  ret void\n}\n")


def function_ir(program: IR.Program, name: str) -> str:
    """LLVM IR for `u8 name(const u8 *in)`: one function's value on the byte layout.

    :param program: A program with one output.
    :type program: IR.Program
    :param name: The function's symbol.
    :type name: str
    :return: The IR text of the function.
    :rtype: str
    """
    lines, outputs = _body(program, "i8", "1", "0")
    return (f"define i8 @{name}(ptr noalias nocapture readonly %in) {{\n"
            + "\n".join(lines) + f"\n  ret i8 {outputs[0]}\n}}\n")


def sliced_ir(program: IR.Program, name: str, words: int) -> str:
    """LLVM IR for `void name(const u64 *in, u64 *out)` on the bit-sliced layout.

    `in` holds one block of `words` 64-bit words per input bit, block `k` for
    bit `k`; `out` one block per output. Lane `l` of every block belongs to
    the same state, so the call computes the program on `64 * words` states.

    :param program: The update or function.
    :type program: IR.Program
    :param name: The function's symbol.
    :type name: str
    :param words: The number of 64-bit words in a block.
    :type words: int
    :return: The IR text of the function.
    :rtype: str
    """
    if words == 1:
        lane, ones, zero = "i64", "-1", "0"
    else:
        lane = f"<{words} x i64>"
        ones = "<" + ", ".join(["i64 -1"] * words) + ">"
        zero = "zeroinitializer"
    lines, outputs = _body(program, lane, ones, zero)
    for j, value in enumerate(outputs):
        lines.append(f"  %o{j} = getelementptr {lane}, ptr %out, i64 {j}")
        lines.append(f"  store {lane} {value}, ptr %o{j}, align 8")
    return (f"define void @{name}(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) {{\n"
            + "\n".join(lines) + "\n  ret void\n}\n")


def compile_ir(functions_ir: list[str], names: list[str], opt_level: int) -> tuple[Any, dict[str, int]]:
    """Compile IR functions to machine code, and return their addresses.

    :param functions_ir: The text of each function, as the `*_ir` functions give it.
    :type functions_ir: list[str]
    :param names: The symbols whose addresses are wanted.
    :type names: list[str]
    :param opt_level: 0 to 3: the optimization passes run and the code
        generator's level. 0 runs no passes and compiles fastest.
    :type opt_level: int
    :return: The execution engine, which owns the machine code and must be kept
        alive for as long as an address is used, and the address of each name.
    :rtype: tuple[Any, dict[str, int]]
    """
    machine = _machine(opt_level)
    module = llvm.parse_assembly(_header() + "\n".join(functions_ir))
    module.verify()
    if opt_level > 0:
        builder = llvm.create_pass_builder(machine, llvm.create_pipeline_tuning_options(speed_level=opt_level))
        builder.getModulePassManager().run(module, builder)
    engine = llvm.create_mcjit_compiler(module, machine)
    engine.finalize_object()
    return engine, {name: engine.get_function_address(name) for name in names}
