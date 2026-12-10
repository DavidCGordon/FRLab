# Linear Registers

This page uses `fn` and `big` from the earlier pages: the 4-bit register with
feedback $`s_0 s_1 \oplus s_2`$, and the 16-bit register of
[Compiling the Update](Compiling%20the%20Update.md).

A feedback function is *linear* when every new bit is an XOR of old bits, with
no products and no constant. `big` is linear; `fn` is not, because of the
product $`s_0 s_1`$:

```python
print(fn.is_linear(), big.is_linear())
# False True
```

A linear shift register is determined by a single polynomial, and the
polynomial and the starting state together determine its period. FRLab has
classes that build these registers from the polynomial.

## A linear shift register by hand

Replacing the product in `fn` by $`s_0 \oplus s_1`$ makes it linear:

```python
lin = FeedbackFunction([VAR(1), VAR(2), VAR(3), XOR(VAR(0), VAR(1))])
out = [int(r[0]) for r in FeedbackRegister(1, lin).run(30, compiled=False)]
print(out[:15])
# [1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1]
print(FeedbackRegister(1, lin).period(compiled=False))
# (15, 0)
```

`out` is the sequence of values of bit 0, the register's *output*. At time
$`t + 1`$ the feedback puts $`s_0 \oplus s_1`$ of the state at time $`t`$ into
bit 3, and three more clocks shift it down to bit 0. Bits 0 and 1 at time
$`t`$ are the outputs $`a_t`$ and $`a_{t+1}`$, so

```math
a_{t+4} = a_t \oplus a_{t+1}.
```

Moving every term to one side, each output XORed with the outputs 3 and 4 steps
before it is 0:

```python
print(all(out[t] ^ out[t - 3] ^ out[t - 4] == 0 for t in range(4, len(out))))
# True
```

The polynomial $`1 + x^3 + x^4`$ records that rule: a term $`x^k`$ stands for
the output $`k`$ steps back. Its coefficients, lowest power first, are
`[1, 0, 0, 1, 1]`.

## With FRLab

[`Fibonacci`](../../../src/FRLab/FeedbackFunctions/Fibonacci.py) builds the
shift register from that coefficient list. Its update is the one written by
hand above:

```python
from FRLab.FeedbackFunctions import Fibonacci, Galois, MPR

fib = Fibonacci(4, [1, 0, 0, 1, 1])
print("\n".join(fib.generate_python()))
# next_state[3] = ((curr_state[1]) ^ (curr_state[0]))
# next_state[2] = ((curr_state[3]))
# next_state[1] = ((curr_state[2]))
# next_state[0] = ((curr_state[1]))
```

A polynomial of degree $`n`$ gives an $`n`$-bit register, and each term
$`x^k`$ with $`k \geq 1`$ taps bit $`n - k`$. The taps 0, 2, 3 and 5 of `big` therefore come from
$`1 + x^{11} + x^{13} + x^{14} + x^{16}`$, and `Fibonacci` builds the same
register from it:

```python
coefficients = [0] * 17
for k in (0, 11, 13, 14, 16):
    coefficients[k] = 1
fib16 = Fibonacci(16, coefficients)
print([int(r) for r in FeedbackRegister(1, fib16).run(300, compiled=False)]
      == [int(r) for r in FeedbackRegister(1, big).run(300, compiled=False)])
# True
```

Which way round a polynomial is read is a convention, and FRLab's is set out in
[Polynomial Conventions](../../theory/conventions/Polynomial%20Conventions.md).

Polynomials are often written as hexadecimal strings, and `Fibonacci`,
`Galois`, `MPR` and `CrossJoin` accept them. Write the hex number in binary with $`n`$ digits and read the
digits from left to right as the coefficients of $`1, x, \ldots, x^{n-1}`$; the
coefficient of $`x^n`$ is always 1 and is left out. For $`n = 5`$, `"12"` is
`10010`, which is $`1 + x^3`$, plus $`x^5`$:

```python
print(Fibonacci(5, "12").primitive_polynomial)
# [1, 0, 0, 1, 0, 1]
```

## The period

A linear register sends the all-zero state to itself, so the best it can do is
a single cycle through the other $`2^n - 1`$ states. `lin` does that, with
period 15, and `big` does with period 65535. A linear shift register reaches
this maximum when its polynomial is *primitive*
([Polynomial Types](../../theory/foundations/Polynomial%20Types.md#primitive-polynomial)
defines the term). Tables of primitive polynomials list them by degree;
$`1 + x^3 + x^4`$ and $`1 + x^3 + x^5`$ are primitive, so `Fibonacci(5, "12")`
has period 31:

```python
print(FeedbackRegister(1, Fibonacci(5, "12")).period(compiled=False))
# (31, 0)
```

Published tables write polynomials in hexadecimal too, but not always in this
order. Koopman's tables of maximal-length LFSRs read the binary digits from left
to right as the coefficients of $`x^n, \ldots, x`$ and leave out the constant 1,
so his `12` is $`x^5 + x^2 + 1`$. Given his string, FRLab builds the reciprocal
$`x^n K(1/x)`$ of his polynomial $`K`$. The reciprocal of a primitive
polynomial is primitive
([Polynomial Types](../../theory/foundations/Polynomial%20Types.md#primitive-polynomial)),
so an entry from his tables still gives a register of period $`2^n - 1`$.

[Roots and the Algebraic Closure](../../theory/foundations/Roots%20and%20the%20Algebraic%20Closure.md)
develops the theory, which describes a register through the roots of its
polynomial.

## Galois registers

[`Galois`](../../../src/FRLab/FeedbackFunctions/Galois.py) takes the same
polynomial but spreads the XORs through the register, so no bit needs more than
one:

```python
gal = Galois(4, [1, 0, 0, 1, 1])
print("\n".join(gal.generate_python()))
# next_state[3] = ((curr_state[0]))
# next_state[2] = ((curr_state[3]) ^ (curr_state[0]))
# next_state[1] = ((curr_state[2]))
# next_state[0] = ((curr_state[1]))
```

Its states are different, but its output obeys the same rule, and the 15
sequences it outputs from the 15 nonzero starting states are the 15 that `fib`
outputs:

```python
fib_outputs = {tuple(int(r[0]) for r in FeedbackRegister(s, fib).run(15, compiled=False)) for s in range(1, 16)}
gal_outputs = {tuple(int(r[0]) for r in FeedbackRegister(s, gal).run(15, compiled=False)) for s in range(1, 16)}
print(fib_outputs == gal_outputs)
# True
```

## Multiplication registers

A state can also be read as a polynomial: bit $`i`$ is the coefficient of
$`x^i`$, so the 5-bit state 13, `[1, 0, 1, 1, 0]`, is $`1 + x^2 + x^3`$. An
MPR (Mersenne product register) clocks by multiplying that polynomial by $`x`$
and taking the remainder modulo a primitive polynomial $`P`$ of degree $`n`$,
the register's size.

Multiplying by $`x`$ moves every coefficient up one place, so the new bit
$`i`$ is the old bit $`i - 1`$. The old top bit, the coefficient of
$`x^{n-1}`$, becomes a coefficient of $`x^n`$, which is not a bit of the
register. Since $`P = 0`$ modulo $`P`$, and $`-1 = 1`$ for bits, $`x^n`$ equals
$`P - x^n`$, the terms of $`P`$ below $`x^n`$. So the old top bit is XORed into
every new bit $`i`$ where $`P`$ has the term $`x^i`$. That is a feedback
function, built from `VAR` and `XOR` like the others:

```python
def times_x(P):
    n = len(P) - 1
    top = VAR(n - 1)
    return FeedbackFunction([top] + [XOR(VAR(i - 1), top) if P[i] else VAR(i - 1) for i in range(1, n)])
```

`P` is the coefficient list, lowest power first, and its constant term is 1,
so the new bit 0 is the old top bit. For $`P = 1 + x^3 + x^5`$, the new bit 3
is the old bit 2 XOR the old bit 4. Starting from $`1`$, the states are the
powers of $`x`$ until the first remainder:

```python
by_hand = times_x([1, 0, 0, 1, 0, 1])
print([int(r) for r in FeedbackRegister(1, by_hand).run(8, compiled=False)])
# [1, 2, 4, 8, 16, 9, 18, 13]
```

After 16, which is $`x^4`$, comes $`x^5 = 1 + x^3`$ modulo $`P`$, which is 9.
[`MPR`](../../../src/FRLab/FeedbackFunctions/MPR.py) builds the same register
from $`P`$:

```python
mpr = MPR(5, [1, 0, 0, 1, 0, 1])
print([int(r) for r in FeedbackRegister(1, mpr).run(8, compiled=False)])
# [1, 2, 4, 8, 16, 9, 18, 13]
print(FeedbackRegister(1, mpr).period(compiled=False))
# (31, 0)
```

`MPR(5, [1, 0, 0, 1, 0, 1], update)` multiplies by another polynomial in place
of $`x`$; the update is given as a list of 5 coefficients. MPRs are the blocks
that the chained registers of [Chaining Registers](Chaining%20Registers.md) are
built from.

Next: [Recovering a Register](Recovering%20a%20Register.md) finds the
polynomial from the output.
