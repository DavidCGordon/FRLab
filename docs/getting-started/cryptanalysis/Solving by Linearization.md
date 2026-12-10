# Solving by Linearization

This page uses `lin`, `g`, `secret`, `keystream` and `equations` from
[Equations from a Register](Equations%20from%20a%20Register.md): 15 equations,
one for each keystream bit, in the 4 unknown starting bits $`x_0, \ldots, x_3`$
of `lin`.

## By hand

The equations are not linear: they contain products such as $`x_0 x_1`$. But
each has degree at most 2, so only 10 different products can occur: the 4
single bits and the 6 pairs. *Linearization* treats each product as an unknown
of its own. The equations are then linear in 10 unknowns, and linear equations
over bits can be solved by Gaussian elimination.

```python
from itertools import combinations

from FRLab.BooleanLogic import CONST

monomials = [m for d in (1, 2) for m in combinations(range(4), d)]
print(monomials)
# [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
```

An equation in ANF is an `XOR` of terms, where each term is either an `AND` of
`VAR`s or the constant `CONST(1)`. Store each equation as an integer whose
bit $`j`$ says whether product $`j`$ of `monomials` occurs, together with its
right-hand side, the keystream bit. A constant term moves to the right-hand
side:

```python
rows = []
for z, bit in zip(equations, keystream):
    mask, rhs = 0, bit
    for term in z.args:
        if isinstance(term, CONST):
            rhs ^= 1
        else:
            product = tuple(sorted(v.index for v in term.args))
            mask |= 1 << monomials.index(product)
    rows.append((mask, rhs))
```

Gaussian elimination over bits uses XOR to add one equation to another. This
version keeps, for each unknown it has solved for, one equation in which that
unknown appears and no other solved unknown does:

```python
def eliminate(rows):
    pivots = {}
    for mask, rhs in rows:
        for column, (pivot_mask, pivot_rhs) in pivots.items():
            if (mask >> column) & 1:
                mask, rhs = mask ^ pivot_mask, rhs ^ pivot_rhs
        if mask:
            column = (mask & -mask).bit_length() - 1
            for other, (other_mask, other_rhs) in pivots.items():
                if (other_mask >> column) & 1:
                    pivots[other] = (other_mask ^ mask, other_rhs ^ rhs)
            pivots[column] = (mask, rhs)
    return pivots
```

A new equation first has every solved unknown removed from it. If anything is
left, its lowest unknown becomes a new pivot, and it is removed from the
equations already kept. An equation with nothing left was a combination of
earlier ones and adds nothing. `mask & -mask` keeps only the lowest set bit of
`mask`, and `bit_length() - 1` turns it into the bit's position.

The first 10 equations are already independent, and the system is solved: each
pivot equation contains its own unknown and nothing else.

```python
pivots = eliminate(rows[:10])
print(len(pivots))
# 10
print([pivots[monomials.index((i,))][1] for i in range(4)])
# [1, 1, 0, 1]
```

The single-bit unknowns are the starting bits: `[1, 1, 0, 1]`, the secret state
`0b1011`. Adding the other 5 equations changes nothing, because 10 unknowns
allow at most 10 independent equations:

```python
print(len(eliminate(rows)))
# 10
```

## With FRLab

The [naive algebraic attack](../../../src/FRLab/Cryptanalysis/Attacks/naive_algebraic_attack.py)
(NAA) does the same, in two phases. The products that occur in each equation,
and so the elimination, depend only on the register and the filter. Only the
right-hand sides depend on the keystream. So the *offline* phase generates
equations and eliminates until it has enough, once for a given register and
filter, and the *online* phase takes a keystream and finishes the solution.

```python
import logging

import numpy as np

import FRLab
from FRLab.Cryptanalysis.Attacks.naive_algebraic_attack import NAA_offline, NAA_online

FRLab.logging.level = logging.INFO
attack_data = NAA_offline(lin, g, 0, 60)
```

The arguments after the filter are how many clocks to skip before taking
equations (0 here), and a time limit in seconds. At `INFO` the offline phase
reports what it found:

```text
Offline phase (Naive Algebraic Attack)
|   Monomial profile optimization: off
|   Generating equations
|   |   Equations found: 10 in 0.00 s (4.2k eq/s)
|   |   Linear complexity reached at t=10
|   |   Keystream needed: 10 bits; unsolved monomials: 0
|   Generating equations finished: 0.00 s
Offline phase (Naive Algebraic Attack) finished: 0.06 s
```

It found the same 10 products, independent after 10 equations, and stopped at
the first equation that was a combination of earlier ones, at $`t = 10`$. It
can stop there because each equation is the one before it composed with the
update. Composing with the update preserves XOR, so if $`z_t`$ is an XOR of
earlier equations, $`z_{t+1}`$ is the XOR of the equations one step after
those, which are all at or before $`t`$. So $`z_{t+1}`$ is a combination of
earlier equations too, and the same holds for every later equation.

The online phase takes the 10 keystream bits as a NumPy array of bytes. It
prints its own stages at `INFO`; this example turns them off:

```python
FRLab.logging.level = logging.WARNING
online_keystream = np.array(keystream[:attack_data.keystream_needed], dtype=np.uint8)
recovered = NAA_online(lin, g, online_keystream, attack_data)
print([int(b) for b in recovered])
# [1, 1, 0, 1]
```

`attack_data.guess_vars` lists any products no equation solved for, and the
online phase tries their values; here there are none.

Next: [Attacking a CMPR](Attacking%20a%20CMPR.md) runs the attack on a chained
register, where the counting becomes the main problem.
