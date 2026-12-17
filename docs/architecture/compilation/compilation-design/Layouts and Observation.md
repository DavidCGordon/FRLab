# Layouts and Observation

This part of [Compilation Design](../Compilation%20Design.md) defines the
three ways a kernel can hold a state, the conversions between them, and the
rule that decides which of them a driver may use when the caller sees the state
at every clock. The terms *kernel*, *driver*, *strategy* and *planner* are
defined in the overview's [Terms](../Compilation%20Design.md#terms).

## The state as `FeedbackRegister` holds it

A register of $`n`$ bits has $`n`$ **cells**, one per bit of its state. A
`FeedbackRegister` keeps the state in two numpy arrays, `_state` and
`_prev_state`, of `n` elements of type `uint8`, element $`i`$ holding cell
$`i`$ as 0 or 1, and swaps them at each clock so that the update reads one and
writes the other ([Compiled Evaluation](../../registers/Compiled%20Evaluation.md)
§2). For a register holding one state this design leaves both arrays as they
are: whatever layout a kernel uses inside, `_state` is in this form whenever
the caller can see it. A register holding a batch of $`m`$ states holds them
bit-sliced, as a `SlicedStates` that reads as an $`m \times n`$ matrix, one
state per row in the same form
([Interface Changes](Interface%20Changes.md#a-register-holding-a-batch)).

## Three layouts

Write $`v_0, \ldots, v_{n-1}`$ for the cells.

**Byte per bit.** Element $`i`$ of a `uint8` array holds $`v_i`$. This is the
form of `_state`, so a kernel in this layout needs no conversion. The gates act
on 0/1 bytes directly: AND, OR and XOR of two bytes that are 0 or 1 give 0 or
1, and NOT is $`1 - x`$, as `generate_python` writes it, or $`x \oplus 1`$.

**Packed.** The state occupies $`\lceil n/64 \rceil`$ 64-bit words, cell $`i`$ in
bit $`i \bmod 64`$ of word $`\lfloor i/64 \rfloor`$. For $`n \le 64`$ that is the
single word

```math
w = \sum_{i=0}^{n-1} v_i \, 2^i .
```

The family strategies work in this layout: a shift of the whole word moves every
cell at once, and an arithmetic or carry-less multiplication acts on all of them
together ([Strategies for Linear Registers](Strategies%20for%20Linear%20Registers.md)).
As implemented (`src/FRLab/Compilation/Packed.py`), `period()` and a register
inside a user's numba code use it; no product is a carry-less multiplication
yet.

**Bit-sliced.** With $`L`$ lanes ($`L = 64`$ for 64-bit words, 128, 256 or 512
for SIMD vectors), the states of $`L`$ independent registers occupy $`n`$ words of
$`L`$ bits: bit $`j`$ of word $`i`$ is cell $`i`$ of register $`j`$. A bitwise
instruction acts on each bit position separately, so applying a gate to words
$`i`$ and $`k`$ applies it to cells $`i`$ and $`k`$ of every register at once, and
one pass through an update's gate program clocks all $`L`$ registers. Each
two-input AND, OR or XOR becomes exactly one instruction.

The gates that need care are the complements: NOT, and XNOR, NAND and NOR,
which complement an XOR, AND or OR. On a word a complement must be
$`x \oplus (2^L - 1)`$. The byte form $`1 - x`$, which `generate_python` writes
for all four, is integer subtraction, and it borrows across lanes. For $`L = 2`$
and $`x = 10_2`$ (lane 0 holds 0, lane 1 holds 1), the complement is $`01_2`$,
while $`1 - 2 = -1`$ is $`11_2`$ in two's complement, wrong in lane 1. This is the
change [Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §4 names
for bit-slicing the generated code. The LLVM backend writes every complement
as XOR with the all-ones value of the lane, on the byte layout as on the
bit-sliced one (`src/FRLab/Compilation/Backends/LLVM.py`).

## Conversions

Each layout holds the same information as the others: packing places each of
the $`n`$ bits in a fixed bit position of the words, and bit-slicing places bit
$`i`$ of register $`j`$ at a fixed position too, so each conversion is a
bijection and loses nothing.

**Byte and packed.** Packing gathers bit 0 of each byte into one bit of a word;
unpacking spreads the bits of a word into bytes of value 0 or 1. Two instruction
sets do this in few instructions. The counts below are read from the
instruction-set definitions; none was measured here.

- With AVX-512BW, `VPTESTMB` given the same 64-byte vector twice ANDs each byte
  with itself and sets bit $`j`$ of a 64-bit mask exactly when byte $`j`$ is
  nonzero, which packs 64 cells in one instruction. In the other direction, a
  byte move under that mask, from a vector holding 1 in every byte and with
  zeros written where the mask bit is clear, writes 64 bytes of 0/1 in one
  instruction.
- With BMI2, `PEXT` and `PDEP` gather and scatter bits under a mask. With the
  mask `0x0101010101010101`, which selects bit 0 of each byte of a 64-bit word,
  `PEXT` gathers 8 bytes into 8 bits and `PDEP` spreads 8 bits into 8 bytes, so
  64 cells take 8 of each. On AMD processors before Zen 3 these two
  instructions are microcoded and slow.

As implemented, neither instruction is chosen explicitly: from Python a state
is packed with numpy's `packbits` (`Runtime.PackedKernel.pack`), and a
register passed into numba is packed and unpacked by code emitted for it
(`src/FRLab/Compilation/NumbaRegister.py`).

**Byte and bit-sliced.** Converting $`L`$ states into sliced form, and back, is
the transpose of a bit matrix: $`L`$ rows of $`n`$ bits become $`n`$ rows of
$`L`$ bits. Transposition can be done by halving, from the block identity

```math
\begin{pmatrix} A & B \\ C & D \end{pmatrix}^{\mathsf T}
= \begin{pmatrix} A^{\mathsf T} & C^{\mathsf T} \\ B^{\mathsf T} & D^{\mathsf T} \end{pmatrix} :
```

exchanging the two off-diagonal blocks and then transposing each of the four
blocks recursively transposes the whole. For a $`64 \times 64`$ block the
recursion has $`\log_2 64 = 6`$ levels, and at each level the exchanges for all
blocks of that size are done together, by masked shifts across the 64 words.
GFNI's affine instruction, which applies an $`8 \times 8`$ bit matrix to bytes
([the instructions](Strategies%20for%20Linear%20Registers.md#the-instructions)),
can be used to transpose $`8 \times 8`$ blocks of bits; that use is unverified
here.

**As implemented** (`src/FRLab/Compilation/Sliced.py`), the states are taken in
groups of $`L = 64 W`$, $`W`$ the 64-bit words of the widest vector, as an array
of shape `(groups, n, W)`: block $`k`$ of group $`g`$ holds cell $`k`$ of states
$`L g`$ to $`L g + L - 1`$, state $`L g + r`$ at bit $`r \bmod 64`$ of word
$`\lfloor r / 64 \rfloor`$, and the unused lanes of the last group hold the
all-zero state. Each bit is moved by its own shift and mask, which numba's
LLVM vectorizes. Measured on 65,536 states on an AMD Zen 5, this took 0.22 ns
per bit into the layout and 0.15 ns per bit out. Two alternatives were
measured and were slower: numpy's `packbits` and `unpackbits` with a
transpose, at 0.62 and 0.28, and $`8 \times 8`$ tiles transposed by halving
in a 64-bit word, at 0.19 and 0.37. Each figure moves a byte in memory per
bit, so the conversion is bound by memory traffic rather than instructions.
A clock of a batch already in the layout costs 0.04 to 0.15 ns per state for
the registers measured, so a conversion costs several clocks. That is why
a register holding a batch keeps its states in the layout between clocks, as a
`SlicedStates` (`src/FRLab/Compilation/Sliced.py`), the blocks read as the
byte matrix only when something reads them. Unpacking fewer than 8 cells per state, such as a
function's one output bit, goes a word at a time instead of a state at a time,
at 0.047 ns per bit against 1.0.

## Strategies that keep the cells exact

A strategy is **cell-exact** when, after every clock, its internal state
determines every cell of the register by a fixed conversion, the same at every
clock. Every strategy that holds the cells in one of the three layouts, or in a
fixed rearrangement of one, is cell-exact, since the conversions above and the
rearrangement are bijections: the generic gate-by-gate strategy in any layout,
the packed Galois and Fibonacci LFSRs, the MPR by carry-less multiplication, the
CMPR split, and the TFunction counter by addition, which may keep its packed
word in reversed bit order. Of these, the gate-by-gate strategy on the byte
and bit-sliced layouts and the packed strategy of facts and residue are
implemented; the packed strategy covers the LFSRs, the MPR product (without
carry-less multiplication), the CMPR split and the counter, which keeps its
word in cell order.

The FCSR strategy on the numerator is not. It holds the integer $`p`$, the
numerator of the fraction whose expansion the register emits, and distinct cell
states can have the same numerator, so $`p`$ does not determine the cells
([Strategies for Arithmetic Registers](Strategies%20for%20Arithmetic%20Registers.md#what-the-numerator-does-not-give)).

## What each method exposes

| Method | When the caller sees the cells |
|---|---|
| `clock()` | after every call, which Python makes once per clock |
| `run(n)`, and `run(n, buffer=K)` ([Interface Changes](Interface%20Changes.md#buffered-run)) | at every state it yields; buffered, also every state written to the buffer |
| `period()` | never between start and end: it compares states inside the driver and returns `(period, preperiod)`; the loops work on copies and leave `_state` as it was |
| calls on an $`m \times n`$ array, `F(states)` and `f(states)` ([Interface Changes](Interface%20Changes.md#calls-by-array-shape)) | the input states and the output states or bits only |

## The observation rule

The planner takes the observation pattern of the workload as an input. With
no planner built, the code follows the rule by construction: only `period()`,
which exposes nothing until it ends, runs on the packed layout from Python,
and `clock()`, `run()` and calls on arrays use the byte layout, or a batch's
bit-sliced blocks; a register held packed inside a user's numba code reads
its cells from the packed words, and is unpacked into `_state` when the
user's function returns.

- A driver that exposes the state at every clock must leave `_state` holding the
  exact cell values after each clock. It therefore uses the byte layout, or a
  cell-exact strategy whose conversion into `_state` runs after every clock.
- A driver that exposes nothing between its start and its end converts once at
  the start and once at the end, never per clock.
- A strategy that is not cell-exact is excluded whenever cells are exposed or
  compared. `period()` compares cell states, so the FCSR numerator strategy is
  excluded there too; it serves only workloads that want output bits.

Converting at every clock is affordable for the methods that need it, by
comparison with what they already cost. `run` measured 50 to 66 ns per state
with an empty loop body, and `clock()` 220 to 235 ns, a Python call per clock
([Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §2), while a
conversion of up to 64 cells is a few instructions by the counts above. That
comparison is an inference from those instruction counts, not a measurement.

## A run-into-buffer driver

`Drivers.run_into(address, size, state, states, count)` writes `state` into
row 0 of the array `states` and the successor of row $`i`$ into row
$`i + 1`$, for `count` clocks, in one call: it returns to Python once per
`count` clocks instead of once per clock. It is the mechanism behind the
opt-in buffered `run(n, buffer=K)`
([Interface Changes](Interface%20Changes.md#buffered-run)). It writes states,
one cell per byte, which requires a cell-exact strategy, by the rule above. A
driver that writes only the output bits would not require one, and is not
built.
