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
from FRLab.Compilation.Facts import Word
from FRLab.Compilation.Packed import PackedProgram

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


def _body(
    program: IR.Program,
    lane: str,
    ones: str,
    zero: str
) -> tuple[list[str], list[str]]:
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
            lines.append(
                f"  {name} = load {lane}, ptr %p{i}, align 1" if lane == "i8"
                else f"  {name} = load {lane}, ptr %p{i}, align 8"
            )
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


def update_ir(
    program: IR.Program,
    name: str
) -> str:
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

    return (
        f"define void @{name}(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) {{\n"
        + "\n".join(lines) + "\n  ret void\n}\n"
    )


def function_ir(
    program: IR.Program,
    name: str
) -> str:
    """LLVM IR for `u8 name(const u8 *in)`: one function's value on the byte layout.

    :param program: A program with one output.
    :type program: IR.Program
    :param name: The function's symbol.
    :type name: str
    :return: The IR text of the function.
    :rtype: str
    """
    lines, outputs = _body(program, "i8", "1", "0")
    return (
        f"define i8 @{name}(ptr noalias nocapture readonly %in) {{\n"
        + "\n".join(lines) + f"\n  ret i8 {outputs[0]}\n}}\n"
    )


def sliced_ir(
    program: IR.Program,
    name: str,
    words: int
) -> str:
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

    return (
        f"define void @{name}(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) {{\n"
        + "\n".join(lines) + "\n  ret void\n}\n"
    )


def packed_function_ir(
    program: IR.Program,
    name: str
) -> str:
    """LLVM IR for `u8 name(const u64 *in)`: one function's value on the packed layout.

    The state is read as words, cell `k` at bit `k mod 64` of word `k // 64`
    (`packed_ir`), each input bit shifted out of its word, and the gates are
    computed on single bits (`i1`).

    :param program: A program with one output.
    :type program: IR.Program
    :param name: The function's symbol.
    :type name: str
    :return: The IR text of the function.
    :rtype: str
    """
    lines: list[str] = []
    bits: list[str] = []
    for i, op in enumerate(program.operations):
        value = f"%v{i}"
        if op[0] == IR.INPUT:
            word, place = divmod(op[1], 64)
            lines.append(f"  %p{i} = getelementptr i64, ptr %in, i64 {word}")
            lines.append(f"  %w{i} = load i64, ptr %p{i}, align 8")
            lines.append(f"  %s{i} = lshr i64 %w{i}, {place}")
            lines.append(f"  {value} = trunc i64 %s{i} to i1")
        elif op[0] == IR.CONST:
            value = "true" if op[1] else "false"
        elif op[0] == IR.NOT:
            lines.append(f"  {value} = xor i1 {bits[op[1]]}, true")
        else:
            lines.append(f"  {value} = {op[0]} i1 {bits[op[1]]}, {bits[op[2]]}")
        bits.append(value)

    lines.append(f"  %result = zext i1 {bits[program.outputs[0]]} to i8")
    return (
        f"define i8 @{name}(ptr noalias nocapture readonly %in) {{\n"
        + "\n".join(lines) + "\n  ret i8 %result\n}\n"
    )


class _LLVMWords:
    """A builder that writes a fact's word program as LLVM instructions on `i{bits}`."""

    def __init__(self,
        bits: int,
        lines: list[str],
        intrinsics: set[str],
        prefix: str
    ) -> None:
        self.bits = bits
        self.type = f"i{bits}"
        self.lines = lines
        self.intrinsics = intrinsics
        self._prefix = prefix
        self._count = 0

    def _name(self) -> str:
        self._count += 1
        return f"%{self._prefix}{self._count}"

    def literal(self, value: int) -> str:
        """`value` modulo 2^bits as an LLVM integer literal, negative from 2^(bits-1) up."""
        value &= (1 << self.bits) - 1
        return str(value - (1 << self.bits) if value >> (self.bits - 1) else value)

    def constant(self, value: int) -> Word:
        return Word(self, self.literal(value))

    def binary(self,
        op: str,
        a: Word,
        b: Word
    ) -> Word:
        name = self._name()
        self.lines.append(f"  {name} = {op} {self.type} {a.value}, {b.value}")
        return Word(self, name)

    def shift(self,
        op: str,
        a: Word,
        places: int
    ) -> Word:
        if places >= self.bits:
            return self.constant(0)
        if places == 0:
            return a

        name = self._name()
        self.lines.append(f"  {name} = {op} {self.type} {a.value}, {places}")
        return Word(self, name)

    def _intrinsic(self,
        kind: str,
        a: Word
    ) -> Word:
        function = f"llvm.{kind}.{self.type}"
        self.intrinsics.add(f"declare {self.type} @{function}({self.type})")
        name = self._name()
        self.lines.append(f"  {name} = call {self.type} @{function}({self.type} {a.value})")
        return Word(self, name)

    def parity(self, a: Word) -> Word:
        return self._intrinsic("ctpop", a) & 1

    def reverse(self,
        a: Word,
        width: int
    ) -> Word:
        return self._intrinsic("bitreverse", a) >> (self.bits - width)

    def highest_bit(self, a: Word) -> Word:
        function = f"llvm.ctlz.{self.type}"
        self.intrinsics.add(f"declare {self.type} @{function}({self.type}, i1)")
        zeros, place, name = self._name(), self._name(), self._name()

        # the word is nonzero, so its count of leading zeros is below `bits`
        self.lines.append(f"  {zeros} = call {self.type} @{function}({self.type} {a.value}, i1 true)")
        self.lines.append(f"  {place} = sub {self.type} {self.bits - 1}, {zeros}")
        self.lines.append(f"  {name} = shl {self.type} 1, {place}")
        return Word(self, name)


# a packed update with more residue gates than this is not forced inline into
# the drivers: the period search calls it from five places, and compiling five
# copies of a large residue took 100 ms for cmpr_61 against 16 ms for one
INLINE_RESIDUE_GATES = 16


def _packed_update(
    packed: PackedProgram,
    name: str,
    intrinsics: set[str]
) -> str:
    """`i{bits} name(i{bits} state)`: one clock on the packed layout, for inlining into the drivers.

    Each fact reads its block from the state and its result is placed back at
    the block's position; each residue output is computed on single bits
    (`i1`) read out of the state and XORed into its bit.
    """
    lines: list[str] = []
    words = _LLVMWords(packed.bits, lines, intrinsics, "w")
    state = Word(words, "%state")

    # each fact's block, stepped and put back in its place
    result = words.constant(0)
    for fact in packed.facts:
        mask = (1 << fact.width) - 1
        block = (state >> fact.low) & mask
        result = result ^ ((fact.step(block) & mask) << fact.low)

    # the residue's gates, one bit each
    kind = words.type
    bits: list[str] = []
    for i, op in enumerate(packed.residue.operations):
        value = f"%r{i}"
        if op[0] == IR.INPUT:
            shifted = (state >> op[1]).value
            lines.append(f"  {value} = trunc {kind} {shifted} to i1")
        elif op[0] == IR.CONST:
            value = "true" if op[1] else "false"
        elif op[0] == IR.NOT:
            lines.append(f"  {value} = xor i1 {bits[op[1]]}, true")
        else:
            lines.append(f"  {value} = {op[0]} i1 {bits[op[1]]}, {bits[op[2]]}")
        bits.append(value)

    # each residue output XORed into its bit
    for j, bit in enumerate(packed.residue_bits):
        extended = f"%e{j}"
        lines.append(f"  {extended} = zext i1 {bits[packed.residue.outputs[j]]} to {kind}")
        result = result ^ (Word(words, extended) << bit)

    inline = "alwaysinline" if packed.residue.gate_count <= INLINE_RESIDUE_GATES else ""
    return (
        f"define internal {kind} @{name}({kind} %state) {inline} {{\n"
        + "\n".join(lines) + f"\n  ret {kind} {result.value}\n}}\n"
    )


def packed_ir(packed: PackedProgram) -> str:
    """LLVM IR for the packed kernel and the drivers that inline it.

    A state is `words` 64-bit words in memory, cell `i` at bit `i mod 64` of
    word `i // 64`, loaded as one integer of `bits` bits (the bits past the
    state's are zero). The functions:

    - `void packed_step(const u64 *in, u64 *out)`: one clock;
    - `u64 packed_period_unsafe(const u64 *in, u64 limit)`: the first count of
      clocks, up to `limit`, after which the state is the starting one again,
      or 0;
    - `u8 packed_period_safe(const u64 *in, u64 limit, u64 *out)`: Brent's
      cycle detection, as `Drivers.period_safe`, writing the period and the
      preperiod to `out[0]` and `out[1]` and returning 1, or returning 0 when
      no repeat is found within `limit` clocks of the first phase.

    :param packed: The update.
    :type packed: PackedProgram
    :return: The IR text.
    :rtype: str
    """
    intrinsics: set[str] = set()
    update = _packed_update(packed, "packed_update", intrinsics)
    t = f"i{packed.bits}"
    storage = f"i{64 * packed.words}"

    def load(
        pointer: str,
        name: str
    ) -> str:
        if storage == t:
            return f"  {name} = load {t}, ptr {pointer}, align 8"
        return f"  {name}.s = load {storage}, ptr {pointer}, align 8\n  {name} = zext {storage} {name}.s to {t}"

    def store(
        value: str,
        pointer: str
    ) -> str:
        if storage == t:
            return f"  store {t} {value}, ptr {pointer}, align 8"
        return f"  {value}.t = trunc {t} {value} to {storage}\n  store {storage} {value}.t, ptr {pointer}, align 8"

    step = f"""define void @packed_step(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) {{
{load("%in", "%s")}
  %t = call {t} @packed_update({t} %s)
{store("%t", "%out")}
  ret void
}}
"""
    unsafe = f"""define i64 @packed_period_unsafe(ptr nocapture readonly %in, i64 %limit) {{
entry:
{load("%in", "%start")}
  %first = call {t} @packed_update({t} %start)
  br label %loop
loop:
  %count = phi i64 [1, %entry], [%next_count, %clock]
  %state = phi {t} [%first, %entry], [%next, %clock]
  %over = icmp ugt i64 %count, %limit
  br i1 %over, label %fail, label %compare
compare:
  %same = icmp eq {t} %state, %start
  br i1 %same, label %found, label %clock
clock:
  %next = call {t} @packed_update({t} %state)
  %next_count = add i64 %count, 1
  br label %loop
found:
  ret i64 %count
fail:
  ret i64 0
}}
"""
    safe = f"""define i8 @packed_period_safe(ptr nocapture readonly %in, i64 %limit, ptr nocapture %out) {{
entry:
{load("%in", "%start")}
  %first = call {t} @packed_update({t} %start)
  br label %search
search:
  %slow = phi {t} [%start, %entry], [%slow_next, %advance]
  %fast = phi {t} [%first, %entry], [%fast_next, %advance]
  %period = phi i64 [1, %entry], [%period_next, %advance]
  %power = phi i64 [1, %entry], [%power_next, %advance]
  %met = icmp eq {t} %slow, %fast
  br i1 %met, label %rewind, label %restart
restart:
  %new_power = icmp eq i64 %power, %period
  %slow_next = select i1 %new_power, {t} %fast, {t} %slow
  %period_base = select i1 %new_power, i64 0, i64 %period
  %power_doubled = shl i64 %power, 1
  %power_next = select i1 %new_power, i64 %power_doubled, i64 %power
  br label %advance
advance:
  %fast_next = call {t} @packed_update({t} %fast)
  %period_next = add i64 %period_base, 1
  %over = icmp ugt i64 %period_next, %limit
  br i1 %over, label %fail, label %search
rewind:
  br label %ahead
ahead:
  %ahead_count = phi i64 [0, %rewind], [%ahead_count_next, %ahead_step]
  %ahead_state = phi {t} [%start, %rewind], [%ahead_state_next, %ahead_step]
  %ahead_done = icmp eq i64 %ahead_count, %period
  br i1 %ahead_done, label %together, label %ahead_step
ahead_step:
  %ahead_state_next = call {t} @packed_update({t} %ahead_state)
  %ahead_count_next = add i64 %ahead_count, 1
  br label %ahead
together:
  %lead = phi {t} [%ahead_state, %ahead], [%lead_next, %together_step]
  %trail = phi {t} [%start, %ahead], [%trail_next, %together_step]
  %preperiod = phi i64 [0, %ahead], [%preperiod_next, %together_step]
  %joined = icmp eq {t} %lead, %trail
  br i1 %joined, label %found, label %together_step
together_step:
  %lead_next = call {t} @packed_update({t} %lead)
  %trail_next = call {t} @packed_update({t} %trail)
  %preperiod_next = add i64 %preperiod, 1
  br label %together
found:
  store i64 %period, ptr %out, align 8
  %out_pre = getelementptr i64, ptr %out, i64 1
  store i64 %preperiod, ptr %out_pre, align 8
  ret i8 1
fail:
  ret i8 0
}}
"""
    return "\n".join(sorted(intrinsics)) + "\n" + update + step + unsafe + safe


def compile_ir(
    functions_ir: list[str],
    names: list[str],
    opt_level: int
) -> tuple[Any, dict[str, int]]:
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
        builder = llvm.create_pass_builder(
            machine, llvm.create_pipeline_tuning_options(speed_level=opt_level)
        )
        builder.getModulePassManager().run(module, builder)

    engine = llvm.create_mcjit_compiler(module, machine)
    engine.finalize_object()
    return engine, {name: engine.get_function_address(name) for name in names}
