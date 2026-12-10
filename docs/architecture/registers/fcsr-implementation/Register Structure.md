# Register Structure

## Why the carries are cells

An LFSR's feedback is a XOR of taps, which is addition in $`\mathbb{F}_2`$ and
discards carries. An FCSR adds *with* carry, so a carry produced at one clock
must survive to the next. It is state, and it has to live somewhere.

There are two places to put it, mirroring the LFSR situation.

- **Fibonacci form** sums all tapped bits at once: at each clock it forms
  $`\Sigma = m + \sum_{\text{taps}} v_i`$, emits $`\Sigma \bmod 2`$, and retains
  $`m' = \lfloor \Sigma/2 \rfloor`$ as the memory for the next clock. With $`k`$
  taps, $`m \leq k-1`$ is invariant — $`m' \leq \lfloor (k+m)/2 \rfloor \leq \lfloor (2k-1)/2 \rfloor = k-1`$ — so the memory ranges over $`0, \ldots, k-1`$
  and holding it takes a carry *register* of $`\lceil \log_2 k \rceil`$ bits,
  feeding back into itself. The form uses one multi-bit adder, whose size grows
  with the number of taps.
- **Galois form** distributes the addition. Each tapped position gets its own
  one-bit full adder and its own one-bit carry cell, with the output bit
  broadcast to all of them. No adder is wider than one bit, and each carry path
  is local to its position.

This implementation is the Galois form. The interleaved layout is what that
buys: a carry is stored next to the position that produced it.

## Layout

A register with $`d`$ value cells occupies $`2d - 1`$ cells in all, interleaved:

```text
index:   0       1       2       3       4      ...   2d-2
        val_0   car_0   val_1   car_1   val_2         val_{d-1}
```

**Even indices hold value bits, odd indices hold carry bits.** There are $`d`$
values and $`d-1`$ carries — the top value cell has no carry, because nothing is
added past it. `size` is $`2d-1`$, and the `values` and `carries` properties
expose the paired positions.

Bit $`0`$ is the output, as elsewhere in the library, and the register shifts
toward index $`0`$.

**2-adic complexity** here means the value-cell count $`d`$ — the
`diadic_complexity` parameter of `FCSR.__init__`. The size of the fraction,
$`\Phi(p,q) = \max(|p|,|q|)`$, is a different quantity and is written $`\Phi`$
throughout. `FCSR_size` computes a $`d`$ from a fraction, but it returns a cell
count *sufficient* for `state_from_frac`'s encoding rather than the least one
possible. At the single input $`p = q = 1`$ the logarithmic sizing would give
$`1`$ where $`2`$ is required, and both `FCSR_size` and `state_from_frac`
special-case it to $`2`$ — §The two special cases of
[Encoding a Fraction](Encoding%20a%20Fraction.md) works through why. See
[Two Measures of Size](../../../theory/2-adic-sequences/Two%20Measures%20of%20Size.md)
§Two measures of size, which shows that reducing a fraction minimizes $`\Phi`$
and `FCSR_size` together, while across *different* sequences the two can order
fractions oppositely.

## Which positions are tapped

The taps are the binary digits of $`(q+1)/2`$, low bit first: position $`i`$ is
tapped when bit $`i`$ of $`(q+1)/2`$ is set. That $`q`$ is odd is what makes
$`(q+1)/2`$ an integer.

This is reading tap positions off a coefficient list, with the list stored as
the digits of an integer rather than as coefficients. Since $`q`$ is odd, $`q+1`$ is even and its binary expansion has no
constant term, so it can be written $`q + 1 = \sum_{i \geq 1} q_i 2^i`$ — which
both defines a coefficient list $`(q_1, q_2, \ldots)`$ and presents the connection
integer as $`q = -1 + \sum_{i \geq 1} q_i 2^i`$. Bit $`i`$ of $`(q+1)/2`$ is bit $`i+1`$
of $`q+1`$, so cell $`i`$ is tapped exactly when $`q_{i+1} = 1`$. That is the same
index offset a Galois LFSR uses: with constructor polynomial $`P`$, "bit $`i`$
receives the departing bit's value iff $`P_{i+1} \neq 0`$"
([Polynomial Conventions](../../../theory/conventions/Polynomial%20Conventions.md), §Galois
LFSR). The correspondence is between the coefficient list $`(P_i)`$ of the LFSR's
polynomial and the base-2 digits $`(q_i)`$ of $`q+1`$, with the polynomial's
constant term corresponding to the $`-1`$ in $`q = -1 + \sum_{i \geq 1} q_i 2^i`$;
halving $`q+1`$ is how the implementation strips that offset and recovers the
list.

The top position, $`i = d-1`$, is special: there is no cell above it to add, so if
it is tapped its value cell simply receives the output bit. That is the feedback
closing the loop. Whether it is tapped at all is the subject of
§Closed and open loop below.

## What each cell computes

Position $`i`$ takes the value above it and its own carry. Untapped, that is a
**half adder**; tapped, the output bit joins as a third input and it becomes a
**full adder**. Writing $`\text{out}`$ for the output bit:

| | value cell $`2i`$ | carry cell $`2i+1`$ |
|---|---|---|
| untapped | $`v_{i+1} \oplus c_i`$ | $`v_{i+1} \wedge c_i`$ |
| tapped | $`v_{i+1} \oplus c_i \oplus \text{out}`$ | $`\mathrm{maj}(v_{i+1},\, c_i,\, \text{out})`$ |

The carry cell is exactly the carry-out of the adder whose sum is the value cell
beside it — `AND` for the half adder, majority for the full adder. That is the
whole mechanism.

`FCSR(3, 7)` has $`(q+1)/2 = 4 = 100_2`$, so only the top position is tapped:

```text
[0] value: XOR(VAR(2), VAR(1))          [1] carry: AND(VAR(2), VAR(1))
[2] value: XOR(VAR(4), VAR(3))          [3] carry: AND(VAR(4), VAR(3))
[4] value: VAR(0)
```

`FCSR(3, 5)` has $`(q+1)/2 = 3 = 11_2`$, tapping positions 0 and 1, so both are
full adders:

```text
[0] value: XOR(VAR(2), VAR(1), VAR(0))
[1] carry: XOR(AND(VAR(2),VAR(1)), AND(VAR(2),VAR(0)), AND(VAR(1),VAR(0)))
[2] value: XOR(VAR(4), VAR(3), VAR(0))
[3] carry: XOR(AND(VAR(4),VAR(3)), AND(VAR(4),VAR(0)), AND(VAR(3),VAR(0)))
```

## Closed and open loop

Whether the feedback reaches the top cell is decided by how $`q`$ sits against
$`d`$, and the first thing that decides is whether the register exists at all. A
tap at index $`i`$ needs a value cell at index $`i`$, and there are only $`d`$ of
them, indices $`0`$ through $`d-1`$. So every set bit of $`(q+1)/2`$ must sit below
index $`d`$, i.e. $`(q+1)/2 < 2^d`$, i.e. $`q + 1 < 2^{d+1}`$; since $`q+1`$ is even
this is

```math
q \leq 2^{d+1} - 3.
```

Past that bound `FCSR(d, q)` raises `IndexError` — the constructor writes
`fn_list[2*i]` for every tap index $`i`$, and the list has only $`2d-1`$ entries.
The admissible denominators are therefore the odd $`q`$ with
$`1 \leq q \leq 2^{d+1} - 3`$, and this bound is what the rest of the document
assumes.

Inside that range no bit of $`(q+1)/2`$ sits above index $`d-1`$, so the inequality
$`(q+1)/2 \geq 2^{d-1}`$ can only be carried by bit $`d-1`$ itself. The top position
is therefore tapped if and only if $`(q+1)/2 \geq 2^{d-1}`$, i.e. if and only if

```math
q \geq 2^d - 1.
```

The upper bound is what makes this an equivalence rather than a one-way
implication: with a set bit above index $`d-1`$ the inequality would hold while
bit $`d-1`$ stayed clear.

- **Closed loop, $`q \geq 2^d - 1`$.** The top value cell receives the output bit,
  and the register is the shift-with-carry described above.
- **Open loop, $`q < 2^d - 1`$.** The tap indices stop short of the top, and that
  cell holds its own value — a self-loop. `FCSR(3, 5)` above is such a case: its
  top cell reads `VAR(4)`, itself.

These are two regimes, not a correct case and a broken one. They read their
states differently, which is the subject of
[The State as a Numerator](The%20State%20as%20a%20Numerator.md).
