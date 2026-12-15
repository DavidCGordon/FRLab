# Strategies for Arithmetic Registers

This part of [Compilation Design](../Compilation%20Design.md) states the
identities behind two strategies that replace a register's gates with integer
arithmetic: the TFunction counter as one addition, and the FCSR computed on its
numerator. The rules of
[Strategies for Linear Registers](Strategies%20for%20Linear%20Registers.md)
apply here as well: each identity is written down, each strategy gets a spec
test against the uncompiled evaluation on random states, the author reviews
the mathematics, and the facts a strategy relies on are checked against
`fn_list` when `compile()` runs
([Facts, and the residue](Strategies%20for%20Linear%20Registers.md#facts-and-the-residue)).
The TFunction counter is implemented (`Facts.Increment`); the FCSR strategy is
not.

## TFunction: the counter as one addition

`TFunction(n)` starts each bit as a one-bit MPR with $`P = 1 + x`$ and $`U = x`$,
whose update keeps its bit, since $`x \equiv 1 \pmod{1 + x}`$. The constructor
then adds the product of all higher bits to each bit below the top, and the
constant 1 to the top bit:

```math
v_{n-1}' = v_{n-1} \oplus 1, \qquad v_i' = v_i \oplus \prod_{j=i+1}^{n-1} v_j \quad (0 \le i < n-1).
```

[T-Functions](../../registers/TFunctions.md#the-default-construction) shows that
this adds 1 modulo $`2^n`$ to the integer

```math
N = \sum_{i=0}^{n-1} v_i \, 2^{\,n-1-i},
```

in which bit $`n-1`$ is the least significant: bit $`i`$ flips exactly when every
bit of higher index is 1, which is the carry rule.

**Packed.** In the packed word $`w = \sum_i v_i 2^i`$ cell $`i`$ sits at bit $`i`$,
and in $`N`$ at bit $`n-1-i`$. Write $`\operatorname{rev}_n`$ for the map that moves
bit $`i`$ of an $`n`$-bit word to bit $`n - 1 - i`$. Then $`N = \operatorname{rev}_n(w)`$,
and since $`\operatorname{rev}_n`$ is its own inverse, one clock is

```math
w' = \operatorname{rev}_n\bigl( (\operatorname{rev}_n(w) + 1) \bmod 2^n \bigr).
```

With a 64-bit bit reversal, $`\operatorname{rev}_n(w) = \operatorname{bitreverse}_{64}(w) \gg (64 - n)`$
for $`w < 2^n`$: bit $`i`$ goes to bit $`63 - i`$, then down to $`n - 1 - i`$. There
are two ways to use this. Reverse on every clock, as written; or keep the
internal word as $`N`$ itself, so that a clock is one addition and a mask
($`N' = (N + 1) \bmod 2^n`$, the mask unneeded at $`n = 64`$), and apply
$`\operatorname{rev}_n`$ only when converting to and from `_state`. Either way
the strategy is cell-exact, since $`\operatorname{rev}_n`$ is a bijection. For
$`n > 64`$ the addition carries across words.

**As implemented**, neither: a bit reversal has no instruction on x86, and with
two per clock the counter's period search measured 4.1 ns a clock. Adding 1 with
bit $`n-1`$ least significant turns the run of ones at the top of $`w`$ to zeros
and the highest zero below them to one, so every bit from the highest zero of
$`w`$ up flips. With $`z = (\lnot w \wedge (2^n - 1)) \vee 1`$ and $`h`$ the
highest set bit of $`z`$ (a count of leading zeros and a shift),

```math
w' = w \oplus \bigl(-h \wedge (2^n - 1)\bigr),
```

$`-h`$ having every bit from $`h`$'s up set. The $`\vee 1`$ changes $`h`$ only
when $`w`$ is all ones, which must flip every bit (to 0), or when its only zero
is bit 0, which flips every bit too. This measured 1.06 ns a clock on
`tfunction_24`
([Measurements](Measurements.md#the-period-on-the-packed-layout)).

**Example.** $`n = 3`$ and state `[0,1,1]`: $`w = 110_2`$, $`N = \operatorname{rev}_3(w) = 011_2 = 3`$,
$`N + 1 = 4 = 100_2`$, and $`w' = \operatorname{rev}_3(100_2) = 001_2`$, the state
`[1,0,0]`, which is the step from `[0,1,1]` that
[T-Functions](../../registers/TFunctions.md#the-default-construction) works
through by the bit rules.

**The fact and its residue.** A `TFunction` can receive chaining after
construction, or become a component of a larger `CMPR`, and then it is no longer
the counter. The ANF of each bit is compared with the two terms above, and the
difference is compiled beside the counter as a residue.

**General T-functions.** T-functions in the sense of Klimov and Shamir
([KlimovShamir2002](../../../theory/Bibliography.md#klimovshamir2002)) are often
written with word operations such as addition, multiplication and bitwise
logic, each of which is triangular in the bit order with the least significant
bit first: bitwise operations act on each position alone, and the carries of
addition and multiplication move only toward more significant bits.
Recognizing such operations in an arbitrary gate DAG is not part of this design.
A class that knows its own construction can report it as a fact, as `TFunction`
does for the counter; no other class in the library does so yet.

**Batches.** In the bit-sliced layout the counter is a ripple of carries. With
carry $`c_{n-1} = 1`$ into the least significant bit,

```math
v_i' = v_i \oplus c_i, \qquad c_{i-1} = v_i \wedge c_i ,
```

which reproduces the update because $`c_i = \prod_{j > i} v_j`$: the recurrence
multiplies in one more factor $`v_i`$ at each step down. It costs $`2n - 2`$
operations: $`n`$ XORs, the first of them a complement, and $`n - 2`$ ANDs, since
$`c_{n-2} = v_{n-1} \wedge 1 = v_{n-1}`$ needs none. For $`n = 32`$ that is 62, the
count the logic optimizer already reaches for TFunction(32)
([Logic Optimization](../../boolean-logic/Logic%20Optimization.md) §7).

## FCSR: arithmetic on the numerator

### One clock

[The State as a Numerator](../../registers/fcsr-implementation/The%20State%20as%20a%20Numerator.md)
reads an FCSR state as an integer $`r`$: $`r = a + 2c`$ with the loop closed, and
$`r = a + 2c - 2^d v_{d-1}`$ with it open, where $`a`$ is the word of the $`d`$ value
cells and $`c`$ that of the $`d - 1`$ carry cells. It proves that the register
emits the 2-adic expansion of $`p/q`$ with $`p = -r`$, where $`q`$ is the connection
integer, and that one clock acts on the numerator as the map

```math
\sigma(p) = \frac{p - s q}{2}, \qquad s = p \bmod 2,
```

emitting $`s`$, which is cell 0. This is the shift on numerators of
[Expansions and Rationality](../../../theory/2-adic-sequences/Expansions%20and%20Rationality.md#reading-off-the-expansion),
from the identity $`p/q = s + 2\,\sigma(p)/q`$, whose low bits
$`p, \sigma(p), \sigma^2(p), \ldots`$ are the expansion. On the integer $`p`$, one
clock is a parity, a conditional subtraction and a shift, whatever the number of
cells.

### Many clocks at once

**Claim.** For $`k \ge 1`$, the first $`k`$ output bits $`s_0, \ldots, s_{k-1}`$, read
as $`A = \sum_{t<k} s_t 2^t`$, satisfy

```math
A = p\, q^{-1} \bmod 2^k, \qquad \sigma^k(p) = \frac{p - A q}{2^k}.
```

*Proof.* First, by induction on $`k`$,

```math
\frac{p}{q} = \sum_{t<k} s_t 2^t + 2^k\, \frac{\sigma^k(p)}{q}.
```

The case $`k = 1`$ is the identity above. For the step, $`s_k`$ is the low bit of
$`\sigma^k(p)`$, so the same identity applied to the numerator $`\sigma^k(p)`$
gives $`\sigma^k(p)/q = s_k + 2\,\sigma^{k+1}(p)/q`$; substituting it gives the case
$`k + 1`$. Multiplying by $`q`$ gives the integer equation
$`p = A q + 2^k \sigma^k(p)`$, which is the second formula. Reduced modulo $`2^k`$
it gives $`p \equiv A q`$, and $`q`$ is odd, so it has an inverse modulo $`2^k`$
([Expansions and Rationality](../../../theory/2-adic-sequences/Expansions%20and%20Rationality.md#the-2-adic-integers)
builds it bit by bit), and $`A \equiv p q^{-1} \pmod{2^k}`$. As
$`0 \le A < 2^k`$, $`A`$ is that residue. $`\square`$

For the register, with $`p = -r`$, this reads $`A = (-r)\, q^{-1} \bmod 2^k`$ and
$`r_k = (r + A q)/2^k`$, the reading after $`k`$ clocks. At $`k = 1`$, $`q^{-1}`$ and
$`-1`$ are both 1 modulo 2, so $`A = r \bmod 2`$ and $`r_1 = (r + A q)/2`$, the
one-clock identity of
[The State as a Numerator](../../registers/fcsr-implementation/The%20State%20as%20a%20Numerator.md#one-clock-as-an-integer-identity).

**Example.** For $`5/7`$, the example of
[Expansions and Rationality](../../../theory/2-adic-sequences/Expansions%20and%20Rationality.md#reading-off-the-expansion),
take $`k = 3`$: $`7 \cdot 7 = 49 \equiv 1 \pmod 8`$, so $`q^{-1} \equiv 7`$, and
$`A = 5 \cdot 7 \bmod 8 = 3 = 011_2`$, the bits $`1, 1, 0`$ low bit first; and
$`\sigma^3(5) = (5 - 21)/8 = -2`$. Both agree with that page's table. On a
register: `FCSR(3, 7)` in state `[1,0,0,0,0]` has $`r = 1`$, so $`p = -1`$;
$`A = (-1) \cdot 7 \bmod 8 = 1`$, the bits $`1, 0, 0`$, and $`r_3 = (1 + 7)/8 = 1`$, so
the numerator has returned to $`-1`$ after 3 clocks, as the output
$`1, 0, 0, 1, 0, 0, \ldots`$ of that state requires.

### In 64-bit words

At $`k = 64`$, with $`q^{-1} \bmod 2^{64}`$ computed once, 64 output bits take two
multiplications: $`A = p\, q^{-1} \bmod 2^{64}`$, a 64-bit product of which only the
low half is kept, and $`A q`$, a full 64 × 64 → 128-bit product. By the claim the
low 64 bits of $`p - A q`$ are zero, and its high 64 bits are $`\sigma^{64}(p)`$.

The operands stay in range when $`\max(|p|, q) < 2^{63}`$. The bound
$`|\sigma(p)| \le (|p| + q)/2`$ of
[Expansions and Rationality](../../../theory/2-adic-sequences/Expansions%20and%20Rationality.md#which-sequences-are-rational)
shows that if $`|p| \le M`$ and $`q \le M`$ then $`|\sigma(p)| \le M`$, so every
later numerator stays within $`\max(|p|, q)`$ and fits a signed 64-bit word.
And $`0 \le A q \le (2^{64} - 1)(2^{63} - 1) = 2^{127} - 2^{64} - 2^{63} + 1`$
while $`|p| \le 2^{63} - 1`$, so $`|p - A q| \le 2^{127} - 2^{64}`$, inside the
range of a signed 128-bit integer. For a register with $`d`$ value cells, every admissible $`q`$ and
every numerator a state can hold are at most $`2^{d+1} - 3`$ in absolute value
([Register Structure](../../registers/fcsr-implementation/Register%20Structure.md#closed-and-open-loop)
for $`q`$; for $`p`$, the closed-loop range of
[The State as a Numerator](../../registers/fcsr-implementation/The%20State%20as%20a%20Numerator.md#the-representable-range),
and its open-loop range, whose largest magnitude is $`3 \cdot 2^{d-1} - 3`$), so the
condition holds for every register with $`d \le 62`$.

### What the numerator does not give

**The cells.** The map from states to readings is many-to-one: in `FCSR(2, 3)`
the states `[0,1,0]` and `[0,0,1]` both read $`r = 2`$
([The State as a Numerator](../../registers/fcsr-implementation/The%20State%20as%20a%20Numerator.md#the-representable-range)).
After any number of clocks on the numerator, the cells cannot be recovered from
it. The strategy is therefore not cell-exact, and by the
[observation rule](Layouts%20and%20Observation.md#the-observation-rule) it is
excluded wherever cells are exposed or compared, `period()` included. It serves
workloads that want output bits: keystreams, and the run-into-buffer driver
writing output bits only.

**The cell state's preperiod.** The same example shows that the cells and the
numerator can enter their cycles at different times. The State as a Numerator
shows that at least one of the two states is on a transient of the register. Both carry the
numerator $`-2`$, which lies in the periodic core $`[-3, 0]`$, where $`\sigma`$ is a
permutation ([Purely Periodic Sequences](../../../theory/2-adic-sequences/Purely%20Periodic%20Sequences.md#the-numerators-with-no-transient)),
so the numerator sequence has no transient. Whether the cell state and the
numerator have the same period once both are on their cycles is not
established here, and nothing in this design depends on it.

**Batches.** For many independent states the bit-sliced gate program, the half
and full adders of
[Register Structure](../../registers/fcsr-implementation/Register%20Structure.md#what-each-cell-computes),
serves and is cell-exact. A vectorized numerator step is not designed here.
