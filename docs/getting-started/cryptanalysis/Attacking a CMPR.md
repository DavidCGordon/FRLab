# Attacking a CMPR

This page uses `chained` from
[Chaining Registers](../basics/Chaining%20Registers.md), `g` from
[Boolean Functions](../basics/Boolean%20Functions.md), and the imports of
[Solving by Linearization](Solving%20by%20Linearization.md).

## The attack

The filter is `g` again, now reading the bits 0, 1 and 2 of `chained`, which
are the 3-bit block that the chaining drives:

```python
attack_data = NAA_offline(chained, g, 0, 60)
print(attack_data.keystream_needed, len(attack_data.idx_to_comb))
# 78 81
```

The equations now contain 81 different products, some of 4 of the 8 starting
bits. The chaining makes bit 0 of the state depend on products of two bits of
the 5-bit block, and `g` multiplies two such bits together. 78 of the
equations are independent, so the attack needs 78 bits of keystream. No
equation solves for the last 3 products:

```python
print([product for _, product in attack_data.guess_vars])
# [(0, 1), (0, 2), (1, 2)]
```

The online phase tries their values, at most 8 possibilities, and keeps a
solution that reproduces the keystream:

```python
secret = FeedbackRegister(0b10100101, chained)
keystream = np.array([g.eval(r) for r in secret.copy().run(attack_data.keystream_needed, compiled=False)], dtype=np.uint8)
recovered = NAA_online(chained, g, keystream, attack_data)
print(str(FeedbackRegister([int(b) for b in recovered], chained)))
# 10100101
```

A search tries up to $`2^n`$ states, checking each against the keystream. The
attack needs about $`M`$ bits of keystream, where $`M`$ is the number of
products, and Gaussian elimination over $`M`$ unknowns takes on the order of
$`M^3`$ bit operations; then, for each of the $`2^u`$ values of the $`u`$
products left unsolved, it finishes the solution and tests it. For 8 bits the
attack is the more expensive: $`81^3`$ is about $`5 	imes 10^5`$, while
trying 256 states against 78 keystream bits takes about $`2 	imes 10^4`$
steps.

The attack wins on larger registers when $`M`$ stays polynomial in $`n`$ and
$`u`$ stays small. The first holds for CMPRs of a fixed shape: here the
chaining multiplies 2 bits of the 5-bit block and the filter multiplies 2 bits
it drives, so every equation has degree at most $`2 	imes 2 = 4`$, and $`M`$
is at most the number of products of 1 to 4 of the $`n`$ starting bits, which
grows like $`n^4`$. Higher chaining and filter degrees raise that exponent, and
for a small register the bound comes close to $`2^n`$: 81 of the 255
nonconstant products of 8 bits occur here.

The second does not follow from the shape. With this page's chaining and filter
and `NAA_offline(chained, g, 0, 600)`, $`u`$ depends on the block sizes and on
which primitive polynomial each block uses. Blocks of 7 and 3 bits left from 0
to 10 products unsolved, depending on the polynomials, and blocks of 9 and 3
bits from 30 to 96. A 12-bit register with $`u = 96`$ needs $`2^{96}`$ guesses,
far more than the $`2^{12}`$ states a search tries.

## Predicting the products

Before generating any equations, the products that can appear can be bounded
from the structure of the CMPR. A *monomial profile* records, for one bit of
the state, which products of starting bits it can contain at any time:

```python
profiles = chained.monomial_profiles()
print(profiles[0], profiles[3])
# <1:1/3> + <0:2/5> <0:1/5>
```

Each `<b:w/e>` stands for the products of 1 to `w` bits taken from block `b`,
which has `e` bits; blocks are numbered in the order of `chained.blocks`, so
block 0 is the 5-bit block. `+` separates alternatives. Bit 3 is in the 5-bit
block, which nothing drives, and contains single bits of that block. Bit 0
contains single bits of its own block, or products of up to 2 bits of the
5-bit block, which the chaining $`s_3 s_4`$ brings in. That is $`3 + 5 + 10 = 18`$
possible products, the same count that gave the upper bound 18 in
[Chaining Registers](../basics/Chaining%20Registers.md#how-complex-is-the-output):

```python
print(profiles[0].upper())
# 18
```

Given the profiles and the blocks, the offline phase applies `g` to the
profiles to bound the products in the equations, here by 81, and then computes
the coefficients of each equation directly from runs of the register, without
composing functions:

```python
profiled_data = NAA_offline(chained, g, 0, 60, monomial_profiles=profiles, variable_blocks=chained.blocks)
recovered = NAA_online(chained, g, keystream, profiled_data)
print(str(FeedbackRegister([int(b) for b in recovered], chained)))
# 10100101
```

[Cube Equation Generation](../../theory/attacks/Cube%20Equation%20Generation.md)
explains this method and measures it against composition: about 20 times
faster per equation on a 15-bit CMPR, though not in the first few equations. [Monomial Profile Theory](../../theory/linear-complexity/Monomial%20Profile%20Theory.md)
gives the rules for combining profiles.

## Where to go next

- [Algebraic Attacks](../../theory/attacks/Algebraic%20Attacks.md) covers the
  attacks FRLab implements beyond NAA: the reduced (RAA) and fast (FAA) attacks,
  which work with a pair of functions $`u`$ and $`v`$ such that $`f u = v`$,
  where $`f`$ is the filter and $`u`$ has lower degree than $`f`$, and the cube
  attack.
- [Attack Compatibilities](../../architecture/cryptanalysis/Attack_Compatibilities.md)
  lists which equation stores and solvers each attack accepts.
- [Components Architecture](../../architecture/cryptanalysis/Components_Architecture.md)
  describes the parts the attacks are built from: equation generators, stores,
  annihilators and solvers.
