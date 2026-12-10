# Equations from a Register

This series assumes the [basics](../basics/Boolean%20Functions.md) and uses
`bits` and `g` from [Boolean Functions](../basics/Boolean%20Functions.md), `fn`
from [A Register by Hand](../basics/A%20Register%20by%20Hand.md), and `lin`
from [Linear Registers](../basics/Linear%20Registers.md).

## The problem

A *filter generator* produces a keystream for a stream cipher: a register
starts in a secret state, and on every clock a fixed function of the state,
the *filter*, outputs one bit. Here the register is `lin`, the 4-bit linear
shift register, and the filter is `g`, read on the bits 0, 1 and 2:

```python
secret = FeedbackRegister(0b1011, lin)
keystream = [int(g.eval(r)) for r in secret.copy().run(15, compiled=False)]
print(keystream)
# [1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1]
```

`secret.copy()` runs a copy, so `secret` keeps the starting state. An attacker
knows `lin`, `g` and the keystream, and wants the starting state. With 4 bits
they could try all 16 states, but a register with 128 bits has $`2^{128}`$,
which no computer can try. An algebraic attack instead writes the keystream as
equations in the unknown bits and solves them.

## Writing the equations

Call the unknown starting bits $`x_0, \ldots, x_3`$. At $`t = 0`$, bit $`i`$ of
the state is $`x_i`$, which `VAR(i)` can stand for. Clocking a list of such
functions instead of a list of bits gives each state bit at a later time as a
function of the $`x_i`$. `f.compose(state)` replaces each `VAR(i)` in `f` with
`state[i]`, and `translate_ANF` puts the result in algebraic normal form:

```python
state = [VAR(i) for i in range(4)]
state = [f.compose(state).translate_ANF() for f in lin.fn_list]
print([s.anf_str() for s in state])
# ['1', '2', '3', '1,0']
```

This is `clock_by_hand` from [A Register by Hand](../basics/A%20Register%20by%20Hand.md)
with `compose` in place of `eval`: each update function is applied to the
state, but the state holds functions of the $`x_i`$ instead of bits. After one
clock, bit 3 is $`x_0 \oplus x_1`$ and the others are shifted, as the update
says. Applying `g` to the state at time $`t`$ gives the keystream bit
$`z_t`$ as a function of the $`x_i`$, one equation per bit:

```python
state = [VAR(i) for i in range(4)]
equations = []
for t in range(15):
    equations.append(g.compose(state).translate_ANF())
    state = [f.compose(state).translate_ANF() for f in lin.fn_list]
for z in equations[:4]:
    print(z.anf_str())
# 2,(0,1)
# 3,(1,2)
# 1,0,(2,3)
# 2,1,(1,3),(0,3)
```

From here on, `VAR(i)` in an equation means $`x_i`$, the unknown bit, not the
current state bit. The first line says $`z_0 = x_2 \oplus x_0 x_1`$, which is
`g` on the starting state. The third says
$`z_2 = x_1 \oplus x_0 \oplus x_2 x_3`$.

The secret state, `0b1011`, is `[1, 1, 0, 1]`, and it satisfies every equation:

```python
print([z.eval(bits(0b1011, 4)) for z in equations] == keystream)
# True
```

## Why the register matters

Every state bit of `lin` is an XOR of the $`x_i`$, because the register is
linear, so every equation has degree at most 2, the degree of `g`. The
nonlinear register `fn` multiplies the unknowns together as it clocks, and the
degree of its equations grows:

```python
state = [VAR(i) for i in range(4)]
degrees = []
for t in range(8):
    degrees.append(g.compose(state).translate_ANF().degree())
    state = [f.compose(state).translate_ANF() for f in fn.fn_list]
print(degrees)
# [2, 2, 2, 3, 3, 3, 4, 3]
```

The method on the next page needs about one equation, and so one keystream
bit, for every distinct product of unknowns that appears in the equations.
Equations of degree at most $`d`$ in $`n`$ unknowns can contain at most
$`\sum_{k=1}^{d} \binom{n}{k}`$ products of one or more unknowns (a constant
term is known, so it is not counted), a number that grows quickly with
$`d`$. [Algebraic Attacks](../../theory/attacks/Algebraic%20Attacks.md#naa--direct-approach)
gives the bound for a linear update, and shows why a nonlinear update breaks
it.

Next: [Solving by Linearization](Solving%20by%20Linearization.md) solves the
equations for `lin`.
