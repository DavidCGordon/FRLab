# Strategies for Linear Registers

This part of [Compilation Design](../Compilation%20Design.md) states the
identities behind the strategies for Galois and Fibonacci LFSRs, MPRs and
CMPRs, each against the bit order FRLab's constructors use, and the hardware
instructions they map to. The packed and bit-sliced layouts are those of
[Layouts and Observation](Layouts%20and%20Observation.md).

**Status.** The packed Galois and Fibonacci LFSRs, the MPR product (by shifts
and folding, or by columns; not yet by CLMUL) and the CMPR split are
implemented, as facts the families report (`src/FRLab/Compilation/Facts.py`)
compiled with a residue (`src/FRLab/Compilation/Packed.py`), and `period()`
runs on them
([Measurements](Measurements.md#the-period-on-the-packed-layout)). Jump-ahead,
many output bits per step and the GFNI forms are not implemented.

Every strategy follows three rules. Its identity is written down here. It gets
a spec test comparing it with the uncompiled evaluation, `fn_list[i].eval`, on
random states. And the author reviews its mathematics before it is merged,
since it is algorithm logic in the sense of `CLAUDE.md`.

## Facts, and the residue

A family strategy uses facts about the update that the DAG does not state
directly: an MPR's polynomials $`U`$ and $`P`$, a Galois LFSR's polynomial.
The family class reports them, in a form defined by
[the architecture](Architecture.md#facts-from-the-register-families). But
`fn_list` can change after construction: `add_arguments` on any of its
functions, `CMPR.generate_chaining`, `CMPR.update_MPR`,
`FeedbackFunction.__setitem__`, `flip`, and `invert` all replace or extend it.
A fact is therefore a claim about `fn_list` as it is when `compile()` runs, and
nothing is compiled on its word alone.

A fact on the block of bits $`[\ell, \ell + w)`$ gives, besides the word program
that computes the block's next value, the ANF $`a_i`$ that this program gives
each bit $`i`$ of the block. `Packed.plan` computes the ANF $`f_i`$ of each bit's
function in `fn_list` and compiles

```math
v_i' = \underbrace{a_i(v)}_{\text{the fact's word program}} \oplus \underbrace{(f_i \oplus a_i)(v)}_{\text{the residue, gate by gate}} ,
```

with $`a_i = 0`$ for a bit no fact covers. Since $`a_i \oplus (f_i \oplus a_i) = f_i`$
in $`\mathbb{F}_2[v]/(v_j^2 - v_j)`$, and a Boolean function has one ANF, the
kernel computes $`f_i`$ exactly, whatever the fact claims. A fact that does not
match costs gates in the residue, and the plan is dropped when the residue
costs more than the byte kernel (its gate count plus one per cell, for the
loads and stores the packed layout saves), never correctness. When the fact
matches exactly, the residue of every bit it covers is empty, and a test
(`test_a_family_without_chaining_is_its_facts_alone`) checks that the
library's unchained families are their facts alone.

The residue serves on purpose where a family knows only part of its update: a
CMPR reports a product per MPR block, and its chaining is the residue; a
CrossJoin reports the Fibonacci LFSR it starts from, and its nonlinear terms
are the residue; a Fibonacci register whose top function was replaced keeps
its shift as a fact and its new top function as the residue. The ANF of a
linear fact is read from its columns, by running the word program on Python
integers (`Facts.PythonWords`) for each unit vector; a nonlinear fact, such as
the counter, states its ANF itself.

## The packed word as a polynomial

A packed word $`w = \sum_i v_i 2^i`$ ([the packed layout](Layouts%20and%20Observation.md#three-layouts))
is read throughout as the polynomial

```math
s(x) = \sum_{i=0}^{n-1} v_i x^i \in \mathbb{F}_2[x],
```

bit $`i`$ of the word being the coefficient of $`x^i`$. A polynomial such as $`U`$
or $`P`$ is stored the same way, as the word of its coefficient list
$`[a_0, a_1, \ldots]`$ ([Notation and Terminology](../../../theory/conventions/Notation%20and%20Terminology.md#coefficient-lists)).

The **carry-less product** $`a \otimes b`$ of two words is the word of the
product $`a(x)\,b(x)`$ in $`\mathbb{F}_2[x]`$: its bit $`k`$ is
$`\bigoplus_{i + j = k} a_i b_j`$. Integer multiplication sums the same terms
$`a_i b_j 2^{i+j}`$ with carries; the carry-less product drops the carries. For
example $`11_2 \otimes 11_2 = (1 + x)^2 = 1 + x^2 = 101_2`$, while
$`3 \cdot 3 = 9 = 1001_2`$.

## The instructions

| Instruction | What it computes | Used for |
|---|---|---|
| CLMUL: `PCLMULQDQ` (x86), `PMULL` (64-bit ARM) | $`a \otimes b`$ for two 64-bit words: two polynomials of degree below 64, product of degree at most 126, in 128 bits | the MPR clock and its reduction |
| `POPCNT` | the number of 1 bits in a word; its parity, the XOR of all the bits, is that number modulo 2 | the Fibonacci feedback |
| `PEXT`, `PDEP` (BMI2) | `PEXT(x, m)` packs the bits of `x` at the positions set in `m` into the low bits of the result; `PDEP` puts low bits back at those positions | conversions, the CMPR chaining |
| `GF2P8AFFINEQB` (GFNI) | applies one $`8 \times 8`$ matrix over $`\mathbb{F}_2`$, given as a 64-bit operand, to every byte of a vector, then XORs a constant byte | linear maps in $`8 \times 8`$ blocks; $`8 \times 8`$ transposes |
| `GF2P8MULB` (GFNI) | multiplies bytes as elements of $`\mathbb{F}_{2^8}`$ modulo the fixed polynomial $`x^8 + x^4 + x^3 + x + 1`$ | nothing here: the modulus is fixed, so it does not serve other fields |
| `AESENC` and the other AES round instructions | the steps of an AES round | nothing here: the steps are specific to AES |
| bit reversal (`llvm.bitreverse`) | reverses the order of a word's bits | the TFunction counter |

GFNI is on recent Intel and AMD processors; `PDEP` and `PEXT` are slow on AMD
processors before Zen 3. The descriptions are the instructions' documented
behavior as summarized for this design; they were not re-checked against the
vendors' references for this page, and the prototype executed none of these
instructions. Each is reached from LLVM IR through an intrinsic (`llvm.ctpop`
and `llvm.bitreverse` are generic, the others specific to the processor), and
in the design the backend chooses among them from the features the processor
reports. As implemented, the backend emits only the generic `llvm.ctpop`,
`llvm.bitreverse` and `llvm.ctlz`, for a fact's parity, reversal and highest
bit, and leaves the instruction to LLVM; CLMUL, `PEXT`, `PDEP` and the GFNI
instructions are not used. Step 3 of the overview's order of work confirms
each one's exact semantics, bit order included, through the strategy's spec
test; for the word operations used so far,
`test_every_word_operation_means_the_same_in_llvm_and_python` does.

## Galois LFSR, packed

Let $`P = \sum_{i=0}^{n} P_i x^i`$ be the constructor's polynomial, with
$`P_n = 1`$. `Galois._fn_from_poly` builds the shift toward index 0 and adds the
departing bit $`v_0`$ to bit $`i`$ whenever $`P_{i+1} \neq 0`$; the top bit has no
shifted-in bit and receives only that tap:

```math
v_i' = v_{i+1} \oplus P_{i+1} v_0 \quad (0 \le i < n-1), \qquad v_{n-1}' = P_n v_0 .
```

With the **tap word** $`T = \sum_{i=0}^{n-1} P_{i+1} 2^i`$, one clock on the packed
word is

```math
w' = (w \gg 1) \oplus \bigl(T \wedge m\bigr), \qquad m = -(w \wedge 1) \bmod 2^{64}.
```

Bit $`i`$ of $`w \gg 1`$ is $`v_{i+1}`$ for $`i < n-1`$ and 0 for $`i = n-1`$, since
$`w < 2^n`$. In two's complement $`-1`$ is the word of all ones, so $`m`$ is all
ones when $`v_0 = 1`$ and zero otherwise, and bit $`i`$ of $`T \wedge m`$ is
$`P_{i+1} v_0`$. XORing the two gives the update bit by bit, with no branch.

**The same clock as a multiplication.** When $`P_0 = 1`$, so that $`x`$ is
invertible modulo $`P`$, this clock is $`s \mapsto x^{-1} s`$ in
$`\mathbb{F}_2[x]/P`$. Indeed
$`x \sum_{i=0}^{n-1} P_{i+1} x^i = P - P_0 = P - 1 \equiv 1`$, so
$`x^{-1} \equiv \sum_{i=0}^{n-1} P_{i+1} x^i`$, the polynomial whose word is $`T`$.
Writing $`s = v_0 + x \sum_{i=0}^{n-2} v_{i+1} x^i`$,

```math
x^{-1} s = v_0\, x^{-1} + \sum_{i=0}^{n-2} v_{i+1} x^i
\equiv \sum_{i=0}^{n-2} v_{i+1} x^i + v_0 \sum_{i=0}^{n-1} P_{i+1} x^i ,
```

whose coefficient of $`x^i`$ is the $`v_i'`$ above. This agrees with
[Polynomial Conventions](../../../theory/conventions/Polynomial%20Conventions.md#galois-lfsr),
which says that the library's Galois LFSR multiplies by $`x^{-1}`$, and with its
§MPR-Galois LFSR equivalence, which shows that `P[1:]` represents $`x^{-1}`$. The shift
form above needs no multiplication, so it is the one the strategy uses; the
multiplicative form is what jump-ahead uses (below).

**Example.** $`n = 3`$, $`P = 1 + x + x^3`$, so $`T = P_1 + 2P_2 + 4P_3 = 101_2`$.
From $`w = 011_2`$ ($`v_0 = v_1 = 1`$, $`v_2 = 0`$): $`w \gg 1 = 001_2`$, $`m`$ is all
ones, and $`w' = 001_2 \oplus 101_2 = 100_2`$. From the update directly:
$`v_0' = v_1 \oplus v_0 = 0`$, $`v_1' = v_2 = 0`$, $`v_2' = v_0 = 1`$. As a
multiplication, $`s = 1 + x`$ and $`x^{-1} \equiv 1 + x^2`$ (check:
$`x + x^3 \equiv x + x + 1 = 1`$), so $`x^{-1} s = x^{-1} + 1 \equiv x^2`$, the word
$`100_2`$.

A Galois register after `invert()` has a different `fn_list`
(`_inverted_from_poly`). As implemented, `Galois.compilation_facts` reports
no fact for it, so it has no packed form and is compiled gate by gate.

**Batches.** In the bit-sliced layout the gate program already serves: the shift
is a renaming of words, and each tap is one XOR.

## Fibonacci LFSR, packed

`Fibonacci._from_poly` shifts toward index 0 and computes the top bit as the XOR
of a set $`J`$ of state bits:

```math
v_i' = v_{i+1} \quad (0 \le i < n-1), \qquad v_{n-1}' = \bigoplus_{j \in J} v_j .
```

The constructor sends each $`k`$ with $`P_k = 1`$ to index $`n - k`$ and drops the
first of them; when $`P_0 = 1`$, as for a primitive polynomial, the one dropped is
$`k = 0`$, and $`J = \{\, n - k : 1 \le k \le n,\ P_k = 1 \,\}`$. The design
read $`J`$ from the ANF of `fn_list[n-1]` rather than from the polynomial, so
that the check against `fn_list` and the fact were the same computation. As
implemented, `Fibonacci.compilation_facts` reads it from the polynomial
(`feedback_word`), as the constructor does, and the residue makes up any
difference between that fact and `fn_list[n-1]`
([Facts, and the residue](#facts-and-the-residue)); an inverted register
reports no fact.

With $`T_J = \sum_{j \in J} 2^j`$, one clock is

```math
w' = (w \gg 1) \oplus \bigl(\operatorname{parity}(w \wedge T_J) \ll (n-1)\bigr),
\qquad \operatorname{parity}(y) = \operatorname{popcount}(y) \bmod 2 .
```

The bits of $`w \wedge T_J`$ are $`v_j`$ for $`j \in J`$ and 0 elsewhere, so their
parity is $`\bigoplus_{j \in J} v_j`$; bit $`n-1`$ of $`w \gg 1`$ is 0, so the XOR
places it there.

**Example.** $`n = 3`$, $`P = 1 + x + x^3`$: the indices $`3 - 1 = 2`$ and
$`3 - 3 = 0`$ give $`J = \{0, 2\}`$, $`T_J = 101_2`$. From $`w = 011_2`$:
$`\operatorname{parity}(011_2 \wedge 101_2) = \operatorname{parity}(001_2) = 1`$, so
$`w' = 001_2 \oplus 100_2 = 101_2`$. Directly: $`v_0' = v_1 = 1`$, $`v_1' = v_2 = 0`$,
$`v_2' = v_2 \oplus v_0 = 1`$.

The shift part holds for any register of this shape, including the nonlinear
ones `Fibonacci.from_seq(..., nonlinear=True)` returns; the parity holds when the
top function is linear. For a nonlinear top function, the top bit is evaluated
by the generic gate program on bits read from the packed word.

## MPR by carry-less multiplication

### The clock as a product

`MPR.__init__` builds the update in two steps. For each state bit $`i`$ and each
power $`p`$ with $`U_p = 1`$ it adds $`v_i`$ to position $`i + p`$, which forms the
product $`U \cdot s`$ in $`\mathbb{F}_2[x]`$, of degree at most $`2n - 2`$. Then, for
each position $`j`$ from $`2n - 1`$ down to $`n`$, it XORs that position's contents
into positions $`j - n + p`$ for each $`p < n`$ with $`P_p = 1`$. That rewrites
$`x^j = x^{j-n} x^n`$ as $`x^{j-n} \sum_{p<n} P_p x^p`$, which is congruent to it
modulo $`P`$ because $`x^n \equiv \sum_{p<n} P_p x^p \pmod P`$; going from the top
down, every position is complete before it is rewritten, since rewriting only
writes to lower positions. Bit $`i`$ of the next state is therefore the
coefficient of $`x^i`$ in $`U s \bmod P`$, and on packed words

```math
w' = (w \otimes U) \bmod P .
```

For $`n \le 64`$ the product $`A = w \otimes U`$ is one CLMUL. The rest of this
section reduces $`A`$ modulo $`P`$. Larger $`n`$ is not designed here.

**As implemented** (`Facts.Product`), no CLMUL is used yet. The product by the
fixed $`U`$ is the XOR of $`w \ll j`$ over the bits $`j`$ of $`U`$, on words wide
enough for any $`n`$ (LLVM legalizes `i128` and wider integers into 64-bit
operations), and it is reduced by folding (below), a high part of one bit
being added as $`P' \wedge -h`$. When the folds would take more than $`4n`$
operations, as for a dense $`U`$ and a dense $`P`$, the map is applied by its
columns instead: $`w' = \bigoplus_j \bigl(C_j \wedge -((w \gg j) \wedge 1)\bigr)`$,
$`C_j = x^j U \bmod P`$, three operations a column. The default $`U = x`$
costs one shift and one masked XOR.

### Reduction by a precomputed quotient

This is Barrett's method of reduction carried over to polynomials, and the
derivation below is complete without it. Precompute

```math
\mu = \left\lfloor \frac{x^{2n}}{P} \right\rfloor, \qquad x^{2n} = \mu P + \rho, \quad \deg \rho < n ,
```

the quotient and remainder of polynomial division; $`\deg \mu = n`$. Split the
product as $`A = A_{\mathrm{hi}} x^n + A_{\mathrm{lo}}`$ with
$`\deg A_{\mathrm{lo}} < n`$, and let $`A = QP + R`$ with $`\deg R < n`$ be the
division the reduction must find.

**Claim.** $`Q = \lfloor A_{\mathrm{hi}}\, \mu / x^n \rfloor`$.

*Proof.* Multiply the definition of $`\mu`$ by $`A_{\mathrm{hi}}`$ and use
$`A_{\mathrm{hi}} x^{2n} = (A - A_{\mathrm{lo}}) x^n = (QP + R - A_{\mathrm{lo}}) x^n`$:

```math
A_{\mathrm{hi}}\, \mu\, P = A_{\mathrm{hi}} x^{2n} - A_{\mathrm{hi}} \rho
= Q x^n P + \underbrace{(R - A_{\mathrm{lo}})\, x^n - A_{\mathrm{hi}} \rho}_{E},
```

so $`P\,(A_{\mathrm{hi}} \mu - Q x^n) = E`$. Both terms of $`E`$ have degree below
$`2n`$: the first because $`\deg(R - A_{\mathrm{lo}}) < n`$, the second because
$`\deg(A_{\mathrm{hi}} \rho) \le (\deg A - n) + (n - 1) \le 2n - 3`$. Since $`P`$
has degree $`n`$ and leading coefficient 1, $`\deg(P X) = n + \deg X`$ for every
nonzero $`X`$, so $`\deg(A_{\mathrm{hi}} \mu - Q x^n) < n`$. That is,
$`A_{\mathrm{hi}} \mu = Q x^n + (\text{terms of degree below } n)`$, and dividing by
$`x^n`$ and dropping the remainder leaves $`Q`$. $`\square`$

The quotient is exact, with no correction step. The remainder then follows from
the low bits alone: $`R = A - QP`$ has degree below $`n`$, so

```math
R = A_{\mathrm{lo}} \oplus (QP \bmod x^n).
```

**Fitting 64-bit operands.** $`\mu`$ and $`P`$ have degree $`n`$, one bit more than
a 64-bit operand holds when $`n = 64`$. Write $`\mu = x^n + \mu'`$ and
$`P = x^n + P'`$, both remainders of degree below $`n`$. Taking the part of degree
at least $`n`$ and shifting it down is linear, and $`A_{\mathrm{hi}} x^n`$ lies
entirely in that part, so

```math
Q = A_{\mathrm{hi}} \oplus \lfloor A_{\mathrm{hi}} \otimes \mu' / x^n \rfloor,
\qquad QP \bmod x^n = (Q \otimes P') \bmod x^n ,
```

the second because $`Q x^n \equiv 0 \pmod{x^n}`$. One clock is then three
carry-less products ($`w \otimes U`$, $`A_{\mathrm{hi}} \otimes \mu'`$,
$`Q \otimes P'`$), each of two operands below 64 bits, and shifts, masks and XORs.

### Reduction by folding, for sparse $`P`$

From $`x^n \equiv P' \pmod P`$, $`A \equiv A_{\mathrm{hi}} P' + A_{\mathrm{lo}}`$: one
**fold**. If $`\deg P' = k`$, a fold takes a polynomial of degree $`D \ge n`$ to one
of degree at most $`\max(D - n + k,\ n - 1)`$, the second term being
$`A_{\mathrm{lo}}`$'s. From $`D \le 2n - 2`$, the first fold leaves degree at most
$`\max(n - 2 + k,\ n - 1)`$, and if that is still $`n`$ or more, a second leaves at
most $`\max(2k - 2,\ n - 1)`$, which is below $`n`$ when $`k \le (n+1)/2`$. So
when $`\deg P' \le (n+1)/2`$, two folds finish the reduction. Each fold
multiplies by $`P'`$, and when $`P'`$ has $`t`$ terms that product is $`t`$ shifts
of $`A_{\mathrm{hi}}`$ XORed together, with no multiplication: a trinomial
$`P = x^n + x^k + 1`$ has $`P' = x^k + 1`$ and $`t = 2`$. This is the same relation
the constructor applies term by term.

### Example

$`n = 3`$, $`P = 1 + x + x^3`$ ($`1011_2`$), $`U = x + x^2`$ ($`110_2`$),
$`w = 101_2`$ ($`s = 1 + x^2`$).

- Product: $`A = (1 + x^2)(x + x^2) = x + x^2 + x^3 + x^4`$, the word $`11110_2`$.
- Directly: $`x^3 \equiv 1 + x`$ and $`x^4 \equiv x + x^2`$, so
  $`A \equiv x + x^2 + (1 + x) + (x + x^2) = 1 + x`$, the word $`011_2`$.
- Precomputation: $`P^2 = 1 + x^2 + x^6`$ (squaring is additive in characteristic
  2), so $`x^6 = P \cdot P + (1 + x^2)`$: $`\mu = P`$, $`\mu' = 1 + x`$, and
  $`P' = 1 + x`$.
- Reduction: $`A_{\mathrm{hi}} = 1 + x`$ and $`A_{\mathrm{lo}} = x + x^2`$.
  $`A_{\mathrm{hi}} \otimes \mu' = (1+x)^2 = 1 + x^2`$, which has nothing at
  $`x^3`$ or above, so $`Q = A_{\mathrm{hi}} = 1 + x`$. Then
  $`Q \otimes P' = 1 + x^2`$, and $`R = (x + x^2) \oplus (1 + x^2) = 1 + x`$, the
  word $`011_2`$, as directly.

### Cost, and batches

The number of instructions for one clock does not depend on $`U`$: three CLMULs
with Barrett's reduction, or one CLMUL and two folds of $`t`$ shift-XORs each.
The gate program for the same clock costs about one XOR for every 1 in the
matrix of multiplication by $`U`$ beyond the first in each row, before the
logic optimizer shares any, and that count grows with how dense the matrix is.
How long either takes on any processor was not measured.

In a batch, the bit-sliced gate program serves, after the optimizer's XOR
sharing, which is Paar's greedy algorithm
([Logic Optimization](../../boolean-logic/Logic%20Optimization.md) §4).

## Jump-ahead

Not implemented; this section and the next are design.

For a linear update with matrix $`A`$ over $`\mathbb{F}_2`$ (next state $`= A`$ times
current state), $`k`$ clocks are $`A^k`$, which can be computed once by repeated
squaring: about $`\log_2 k`$ squarings and at most as many further products of
$`n \times n`$ matrices. For the families above $`A^k`$ has a smaller form.

- **MPR.** $`k`$ clocks of $`s \mapsto U s \bmod P`$ give $`U^k s \bmod P`$, so
  precomputing $`U^k \bmod P`$ (by repeated squaring of polynomials) makes any
  jump one multiplication and one reduction.
- **Galois LFSR** with $`P_0 = 1`$: $`k`$ clocks are multiplication by
  $`x^{-k} \bmod P`$, the $`k`$-th power of $`\sum_{i<n} P_{i+1} x^i`$.
- **Fibonacci LFSR**: the $`k`$-th power of the one-clock matrix, applied to a
  packed word as $`n`$ row parities (bit $`i`$ of $`A^k w`$ is the parity of row
  $`i`$ of $`A^k`$ ANDed with $`w`$), or by tables (next section).

### Computing the power by square-and-multiply

For an MPR, $`U^k \bmod P`$ is computed from the binary digits of $`k`$, read from
the most significant. Starting from $`U^1`$, each further digit takes the
exponent $`r`$ reached so far to $`2r`$ or $`2r + 1`$:

```math
U^{2r} = \bigl(U^{r}\bigr)^2 \bmod P, \qquad U^{2r+1} = U \cdot \bigl(U^{r}\bigr)^2 \bmod P .
```

Reducing at every step gives the same result as reducing once at the end,
because reduction modulo $`P`$ respects products: if $`a = a' + \alpha P`$ and
$`b = b' + \beta P`$, then $`ab = a'b' + (a'\beta + \alpha b' + \alpha\beta P)P`$,
so $`ab \equiv a'b' \pmod P`$. The number $`k`$ has $`\lfloor \log_2 k \rfloor + 1`$
digits, so this is $`\lfloor \log_2 k \rfloor`$ squarings and one multiplication by
$`U`$ for each digit 1 after the leading one, $`\operatorname{popcount}(k) - 1`$
of them. For $`n \le 64`$ each squaring and each multiplication is one CLMUL and
one reduction (above). For $`k = 10^9`$, which has 30 binary digits of which 13
are 1, that is 29 squarings and 12 multiplications, 41 in all.

**Example.** The MPR of the [example above](#example), $`P = 1 + x + x^3`$ and
$`U = x + x^2`$, with $`k = 5 = 101_2`$: two digits after the leading one, so two
squarings and one multiplication. Digit 0: $`U^2 = x^2 + x^4 \equiv x^2 + (x + x^2) = x`$,
using $`x^4 \equiv x + x^2`$. Digit 1: $`(U^2)^2 = x^2`$, then
$`U \cdot x^2 = x^3 + x^4 \equiv (1 + x) + (x + x^2) = 1 + x^2`$. So
$`U^5 \equiv 1 + x^2`$, the word $`101_2`$. As a check by another route,
$`U^3 = U^2 \cdot U = x^2 + x^3 \equiv 1 + x + x^2`$, and
$`U^3 \cdot U^2 = x + x^2 + x^3 \equiv 1 + x^2`$.

### What a jump is for

A jump does not make consecutive clocking faster: each clock of an MPR is
already one multiplication by $`U`$, and a jump of one clock is that same
multiplication. It helps when not every state is wanted.

- **Skipping ahead.** Initialization rounds that are clocked and discarded, or
  a run that starts at an offset $`k`$ from a given state, cost one
  multiplication by the precomputed $`U^k`$ instead of $`k`$ clocks.
- **Decimation.** Decimation by $`k`$ keeps every $`k`$-th term of a sequence,
  $`s'_t = s_{kt}`$
  ([Decimation, Expansion, and Linear Complexity](../../../theory/sequence-operations/Decimation%20Expansion%20and%20Linear%20Complexity.md#decimation)).
  For an MPR's states, $`s_{k(t+1)} = U^k s_{kt} \bmod P`$, so each state of the
  decimated sequence is one multiplication by the precomputed $`U^k \bmod P`$
  and one reduction: the same cost per state as a consecutive clock by
  carry-less multiplication. Put another way, the decimated states are the
  states of the MPR with update polynomial $`U^k \bmod P`$ and the same $`P`$, and
  the MPR strategy above applies to that register as it stands.
- **One long run as a batch.** To produce $`s_0, \ldots, s_{Lm-1}`$ with $`L`$
  lanes, lane $`j`$ starts at $`s_{jm} = A^{jm} s_0`$ and runs $`m`$ clocks. The
  starting states take one jump each, $`s_{(j+1)m} = A^m s_{jm}`$ with $`A^m`$
  computed once ($`U^m \bmod P`$ for an MPR). They are converted into the
  bit-sliced layout ([Conversions](Layouts%20and%20Observation.md#conversions)),
  and all $`L`$ lanes are clocked together by the sliced gate program, which
  needs no linearity: only the starting states use the jump. One linear
  register's long run then proceeds at the speed of a batch, less the cost of
  the jumps and the conversions; that speed-up was not measured. Lane $`j`$'s
  output is the stretch $`s_{jm}, \ldots, s_{jm+m-1}`$, so a caller that wants
  the states in order reads the lanes one after another.

**Limits.** Only a linear update has a jump of this kind. A CMPR with chaining
is not linear as a whole, but a block with no chaining into it evolves by its
own MPR update alone, and its state can jump by $`U_b^k \bmod P_b`$; the other
blocks cannot. The class docstring of `CMPR` states that chaining runs from
higher-index blocks to lower ones, which leaves block 0, the highest-index
block, as the one with no chaining into it. A Galois LFSR jumps by a power of
$`x^{-1}`$ and a Fibonacci LFSR by a power of its one-clock matrix, each computed
by the same square-and-multiply. For them decimation is not free as it is for
the MPR: one clock of either is a shift and an XOR or a parity, while a jump is
a multiplication modulo $`P`$ or $`n`$ row parities.

## Many output bits per step

For a linear update, the state after $`t`$ clocks is $`A^t w`$, so its bit 0 is
$`e_0^{\mathsf T} A^t w`$, where $`e_0`$ is the first unit vector. The next $`k`$
bits of output from bit 0 are therefore a linear function of $`w`$, the matrix
with rows $`e_0^{\mathsf T} A^t`$ for $`t < k`$, and the state $`k`$ clocks on is
another, $`A^k`$. Both are applications of a fixed linear map $`\Lambda`$ to a
packed word, which can be done two ways.

**By tables.** Write $`\beta_b(w)`$ for byte $`b`$ of $`w`$, so that
$`w = \bigoplus_b \beta_b(w)\, 2^{8b}`$; the bytes occupy disjoint bits, so this
sum is an XOR. By linearity,

```math
\Lambda(w) = \bigoplus_b T_b\bigl[\beta_b(w)\bigr], \qquad T_b[v] = \Lambda\bigl(v \cdot 2^{8b}\bigr) \quad (0 \le v < 256).
```

That is $`\lceil n/8 \rceil`$ table lookups and XORs per application. For
$`n = 64`$ with 64-bit results the tables take $`8 \cdot 256 \cdot 8`$ bytes,
16 KiB.

**In $`8 \times 8`$ blocks.** Cutting the matrix of $`\Lambda`$ into $`8 \times 8`$
blocks $`B_{ij}`$, byte $`i`$ of the result is $`\bigoplus_j B_{ij} \beta_j(w)`$, the
block form of a matrix-vector product. GFNI's affine instruction applies one
$`8 \times 8`$ block to bytes; how the blocks are arranged across its lanes is to
be settled at implementation.

## CMPR: linear blocks and chaining

A CMPR built from MPRs (`CMPR([MPR, …])`) and chained by `generate_chaining`
has, for each bit $`i`$, `fn_list[i] = XOR(c_i, h_1, …, h_r)`: the constructor
wraps the MPR's function for that bit, moved to the block's offset, in an XOR,
and `generate_chaining` adds each chaining term to that XOR's arguments. The
class exposes the two parts as `component_feedback[i]`, which is $`c_i`$, the
first argument, and `chaining_feedback[i]`, which is
$`N_i = h_1 \oplus \cdots \oplus h_r`$, or `CONST(0)` when there are no chaining
terms. XOR is associative, so the update splits exactly:

```math
F(s) = L(s) \oplus N(s), \qquad L = (c_0, \ldots, c_{n-1}), \quad N = (N_0, \ldots, N_{n-1}) .
```

When each $`c_i`$ is its MPR's function, $`L`$ acts on each block separately: on
the block occupying bits $`[\ell, \ell + n_b)`$, read as the polynomial
$`s_b = \sum_{i < n_b} v_{\ell + i} x^i`$, it is $`s_b \mapsto U_b s_b \bmod P_b`$,
the MPR identity above, with $`U_b`$ and $`P_b`$ the block's entries of
`update_polynomials` and `primitive_polynomials`. The designed strategy computes $`L`$ by
CLMUL block by block, computes $`N`$ by the generic gate program over the few
bits it reads (gathered by shifts, or all at once by `PEXT`), places its result
bits (by shifts or `PDEP`), and XORs the two.

The split needs each $`c_i`$ to be linear, which the check against `fn_list`
confirms. It holds by construction for the CMPRs described above, and not for
every subclass: `TFunction.__init__` adds its carry products to `args[0]` of
each bit's XOR, inside $`c_i`$, so a T-function's component feedback is not
linear. A first component that is not an MPR (its `primitive_polynomials` entry
is `None`) is evaluated gate by gate.

**When it pays.** With $`U_b = x`$ the block needs no multiplication:
$`x s_b = \sum_i v_{\ell+i} x^{i+1}`$, and its one term of degree $`n_b`$ is
$`v_{\ell + n_b - 1} x^{n_b} \equiv v_{\ell + n_b - 1} P_b'`$, so the block clocks by a
shift and an XOR of $`P_b'`$ selected by its top bit, as the Galois LFSR does in
the other direction. CLMUL buys nothing there. Its advantage is for dense
$`U_b`$, where its cost stays fixed and the gate program's grows.

**As implemented**, `CMPR.compilation_facts` reports a `Product` for each MPR
block, and the chaining is the residue of [Facts, and the residue](#facts-and-the-residue),
computed gate by gate on bits read out of the packed word. The split needs no
assumption about where the chaining was added, so a T-function's carry
products inside $`c_i`$, or chaining added by any other means, are residue as
well. On `cmpr_23` the period search on the packed layout took about half the
time of the gate kernel's
([Measurements](Measurements.md#the-period-on-the-packed-layout)); the residue's
gates, each on a bit extracted from the word, are most of its cost.
