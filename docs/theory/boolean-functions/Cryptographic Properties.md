# Cryptographic Properties

This page defines the Walsh transform of a Boolean function and five properties
read from it or from the function's values: balance, nonlinearity, correlation
immunity, resiliency and algebraic immunity. For each it says how
[`Properties.py`](../../../src/FRLab/BooleanLogic/Properties.py) computes the
property from a truth table.

Each mathematical statement is one of two kinds, and the text says which. A
**derived** statement is proved on this page, every step shown. A **cited**
statement is taken from a paper in the [Bibliography](../Bibliography.md) and
not re-derived. Where a test checks the code against a definition, the test is
named, with the sizes it checks; nothing beyond those sizes is claimed for it.

The page uses the [Algebraic Normal Form](Algebraic%20Normal%20Form.md) (ANF)
of a Boolean function, the uniqueness of the ANF, and the algebraic degree
defined there. Annihilators, which algebraic immunity is about, are used by the
attacks of [Algebraic Attacks](../attacks/Algebraic%20Attacks.md).

## Setting and Notation

A **Boolean function** of $`n`$ variables is a function
$`f:\mathbb{F}_2^n\to\mathbb{F}_2`$. As in
[Algebraic Normal Form](Algebraic%20Normal%20Form.md#boolean-functions), an
input $`x=(x_0,\ldots,x_{n-1})`$ is identified with the integer
$`\sum_j x_j2^j`$: bit $`j`$ of the integer is the value of the $`j`$-th
variable. `truth_table(f, variables)` returns the $`2^n`$ values of $`f`$ in this
order. Its argument `variables` lists the variables, the $`j`$-th entry becoming
bit $`j`$, and defaults to the indices $`f`$ reads, in increasing order. For
`AND(VAR(7), NOT(VAR(2)))` the default makes variable 2 bit 0 and variable 7
bit 1. The function is 1 only where variable 7 is 1 and variable 2 is 0, which
is the integer 2, so the table is $`(0,0,1,0)`$. With `variables=[7, 2]` the
same input is the integer 1, and the table is $`(0,1,0,0)`$
(`test_truth_table_numbers_its_inputs_by_the_variables_given`).

Notation used throughout:

- For $`a,x\in\mathbb{F}_2^n`$, $`a\cdot x=\bigoplus_j a_jx_j\in\mathbb{F}_2`$,
  and $`l_a(x)=a\cdot x`$ is the linear function with mask $`a`$. The map
  $`x\mapsto a\cdot x`$ is linear: $`a\cdot x\oplus a\cdot y=a\cdot(x\oplus y)`$.
- $`\operatorname{wt}(a)`$ is the Hamming weight of $`a\in\mathbb{F}_2^n`$, the
  number of its coordinates equal to 1. For a function,
  $`\operatorname{supp}f=\{x:f(x)=1\}`$ is its support and
  $`\operatorname{wt}(f)`$ is the size of the support.
- $`d(f,g)`$ is the Hamming distance between two functions: the number of
  inputs on which they differ.
- $`\deg f`$ is the algebraic degree: the largest number of variables in a
  monomial of the ANF of $`f`$.
- $`0^n`$ and $`1^n`$ are the all-zero and all-one vectors of length $`n`$,
  $`e_j`$ is the vector whose only 1 is in coordinate $`j`$, and $`[P]`$ is 1
  when the statement $`P`$ holds and 0 otherwise.
- In $`(-1)^u`$ the exponent $`u\in\mathbb{F}_2`$ is read as the integer 0 or
  1. Since $`(-1)^{u\oplus v}=(-1)^u(-1)^v`$, a sum in an exponent may be taken
  in $`\mathbb{F}_2`$ or in $`\mathbb{Z}`$ alike. The symbol $`\sum`$ always
  denotes a sum of integers.

**Orthogonality.** For every $`z\in\mathbb{F}_2^n`$,

```math
\sum_{a\in\mathbb{F}_2^n}(-1)^{a\cdot z}=2^n\,[z=0^n].
```

If $`z=0^n`$, every term is 1. Otherwise choose $`j`$ with $`z_j=1`$. The map
$`a\mapsto a\oplus e_j`$ is its own inverse and moves every $`a`$, so it splits
$`\mathbb{F}_2^n`$ into pairs $`\{a,a\oplus e_j\}`$; and
$`(a\oplus e_j)\cdot z=a\cdot z\oplus z_j=a\cdot z\oplus1`$, so the two terms of
each pair cancel. Since $`a\cdot z=z\cdot a`$, the same identity holds for a
sum over the other argument, $`\sum_x(-1)^{a\cdot x}=2^n[a=0^n]`$.

## The Walsh Transform

The **Walsh transform** of $`f`$ is the integer-valued function on
$`\mathbb{F}_2^n`$

```math
W_f(a)=\sum_{x\in\mathbb{F}_2^n}(-1)^{f(x)\oplus a\cdot x}.
```

The summand is $`+1`$ at the inputs where $`f`$ agrees with $`l_a`$ and $`-1`$
where they differ, so

```math
W_f(a)=\bigl(2^n-d(f,l_a)\bigr)-d(f,l_a)=2^n-2\,d(f,l_a).
```

So $`W_f(a)`$ is $`2^n`$ when $`f=l_a`$, $`-2^n`$ when $`f=l_a\oplus1`$, and 0
when $`f`$ agrees with $`l_a`$ on exactly half of the inputs.

**Parseval's identity.** $`\sum_aW_f(a)^2=2^{2n}`$. Expanding the square,
combining the exponents by linearity of $`a\cdot{}`$, and exchanging the sums,

```math
\sum_aW_f(a)^2
=\sum_{x,y}(-1)^{f(x)\oplus f(y)}\sum_a(-1)^{a\cdot(x\oplus y)}
=\sum_{x,y}(-1)^{f(x)\oplus f(y)}\,2^n\,[x=y]
=2^n\cdot2^n.
```

The middle step is orthogonality with $`z=x\oplus y`$. In the last step only the
$`2^n`$ terms with $`x=y`$ remain, and each is $`(-1)^{f(x)\oplus f(x)}2^n=2^n`$.

**How it is computed.** `walsh_spectrum` starts from the vector
$`F(x)=(-1)^{f(x)}=1-2f(x)`$, indexed by the integer $`x`$, and makes one pass
for each bit $`j=0,\ldots,n-1`$. A pass visits every pair of positions whose
indices differ only in bit $`j`$; if they hold $`u`$ (bit $`j`$ clear) and
$`v`$ (bit $`j`$ set), it writes $`u+v`$ at the first and $`u-v`$ at the second.
After the pass for bit $`j`$, bit $`j`$ of an index stands for $`a_j`$ instead
of $`x_j`$. By induction on $`j`$: after the passes for bits $`0,\ldots,j-1`$,
the entry at the index with bits $`a_0,\ldots,a_{j-1}`$ below position $`j`$
and bits $`x_j,\ldots,x_{n-1}`$ from position $`j`$ up is

```math
\sum_{x_0,\ldots,x_{j-1}}F(x)\prod_{i<j}(-1)^{a_ix_i}.
```

The pass for bit $`j`$ sums this over $`x_j`$ with the factor
$`(-1)^{a_jx_j}`$. For $`a_j=0`$ the factor is 1 at both values of $`x_j`$,
which gives $`u+v`$; for $`a_j=1`$ it is $`-1`$ at $`x_j=1`$, which gives
$`u-v`$. After all $`n`$ passes the entry at $`a`$ is
$`\sum_xF(x)\prod_i(-1)^{a_ix_i}=\sum_xF(x)(-1)^{a\cdot x}=W_f(a)`$. The passes
visit $`n2^{n-1}`$ pairs in all. The schedule is that of the ANF butterfly in
[Algebraic Normal Form](Algebraic%20Normal%20Form.md#efficient-computation-the-butterfly-decomposition),
one pass per bit over the same pairs of positions; what differs is the
operation on a pair, $`(u,v)\mapsto(u+v,u-v)`$ over $`\mathbb{Z}`$ here and
$`(u,v)\mapsto(u,u\oplus v)`$ over $`\mathbb{F}_2`$ there.

**Example.** Take $`f=x_0x_1`$, with $`n=2`$. Its truth table is $`(0,0,0,1)`$,
so $`F=(1,1,1,-1)`$.

- Pass for bit 0: positions 0 and 1 hold $`(1,1)`$ and become $`(2,0)`$;
  positions 2 and 3 hold $`(1,-1)`$ and become $`(0,2)`$. State:
  $`(2,0,0,2)`$.
- Pass for bit 1: positions 0 and 2 hold $`(2,0)`$ and become $`(2,2)`$;
  positions 1 and 3 hold $`(0,2)`$ and become $`(2,-2)`$. State:
  $`(2,2,2,-2)`$.

So $`W_f=(2,2,2,-2)`$, and $`2^2+2^2+2^2+2^2=16=2^{2\cdot2}`$, as Parseval
requires. The last entry says $`d(f,x_0\oplus x_1)=(4+2)/2=3`$: the two
functions differ at the inputs 1, 2 and 3. This function is the example again
in [Balance](#balance), [Nonlinearity and Bent Functions](#nonlinearity-and-bent-functions),
[Correlation Immunity and Resiliency](#correlation-immunity-and-resiliency) and
[Algebraic Immunity](#algebraic-immunity).

## Balance

A function $`f`$ is **balanced** when it is 1 on exactly half of its inputs,
$`\operatorname{wt}(f)=2^{n-1}`$. At $`a=0^n`$ the Walsh transform counts the
inputs by value,
$`W_f(0^n)=\sum_x(-1)^{f(x)}=(2^n-\operatorname{wt}(f))-\operatorname{wt}(f)=2^n-2\operatorname{wt}(f)`$,
so

```math
f\text{ is balanced}\iff W_f(0^n)=0.
```

`is_balanced` reads the truth table directly and tests whether twice its
number of 1s is $`2^n`$. The example $`x_0x_1`$ has weight 1 and
$`W_f(0)=2`$; it is not balanced.

## Nonlinearity and Bent Functions

An **affine function** is a function of degree at most 1. Its ANF is
$`c\oplus\bigoplus_ja_jx_j`$, which is $`l_a`$ when $`c=0`$ and $`l_a\oplus1`$
when $`c=1`$. The **nonlinearity** of $`f`$ is its distance from the nearest
affine function:

```math
\operatorname{NL}(f)=\min_{a\in\mathbb{F}_2^n,\;c\in\mathbb{F}_2}d(f,\,l_a\oplus c).
```

From the distance form of the transform, $`d(f,l_a)=(2^n-W_f(a))/2`$. The
function $`l_a\oplus1`$ differs from $`f`$ exactly where $`l_a`$ agrees with
it, so $`d(f,l_a\oplus1)=2^n-d(f,l_a)=(2^n+W_f(a))/2`$. The smaller of the two
is $`(2^n-|W_f(a)|)/2`$, and minimizing over $`a`$,

```math
\operatorname{NL}(f)=2^{n-1}-\tfrac12\max_a|W_f(a)|.
```

`nonlinearity` computes this from `walsh_spectrum`.
`test_nonlinearity_is_the_distance_to_the_nearest_affine_function` compares it
with the least distance to all 32 affine functions of 4 variables, for ten
functions.

**The bound, and bent functions.** By Parseval the $`2^n`$ numbers
$`W_f(a)^2`$ have mean $`2^{2n}/2^n=2^n`$, and the largest of them is at least
their mean. So $`\max_a|W_f(a)|\geq2^{n/2}`$, and

```math
\operatorname{NL}(f)\leq2^{n-1}-2^{n/2-1}.
```

Equality holds exactly when the largest of the squares equals their mean, which
happens only when all the squares are equal: when $`|W_f(a)|=2^{n/2}`$ for
every $`a`$. A function with this property is called **bent**; the name and
the definition are due to [Rothaus 1976](../Bibliography.md#rothaus1976). Two
consequences follow at once:

- A bent function has $`n`$ even. Each $`W_f(a)`$ is an integer, and for odd
  $`n`$ the number $`2^{n/2}=2^{(n-1)/2}\sqrt2`$ is not.
- A bent function is not balanced: $`W_f(0^n)=\pm2^{n/2}\neq0`$.

So the bound is reached only for even $`n`$, and never by a balanced function.

The example $`x_0x_1`$ has $`|W_f(a)|=2=2^{2/2}`$ at all four $`a`$: it is
bent, with $`\operatorname{NL}=2-1=1`$. Indeed it differs from the constant 0 at
the single input 3.

## Correlation Immunity and Resiliency

[Siegenthaler 1984](../Bibliography.md#siegenthaler1984) defines $`f`$ to be
**correlation immune of order $`m`$** when, for $`x`$ uniformly distributed on
$`\mathbb{F}_2^n`$, the value $`f(x)`$ is statistically independent of every
$`m`$ of the coordinates of $`x`$. For a set $`I`$ of $`m`$ coordinates, write
$`x_I`$ for the coordinates of $`x`$ in $`I`$. The value $`f(x)`$ is 0 or 1,
and $`P(x_I=v)=2^{-m}>0`$ for every $`v\in\mathbb{F}_2^m`$, so independence of
$`f(x)`$ and $`x_I`$ means $`P(f(x)=1\mid x_I=v)=P(f(x)=1)`$ for every $`v`$
(the condition for the value 0 then follows by taking complements). Because
$`x`$ is uniform, both sides are proportions of inputs. So: fixing any $`m`$
coordinates to any values leaves the proportion of inputs with $`f=1`$ equal
to $`\operatorname{wt}(f)/2^n`$.

[Xiao and Massey 1988](../Bibliography.md#xiaomassey1988) characterize this by
the Walsh transform: $`f`$ is correlation immune of order $`m`$ if and only if

```math
W_f(a)=0\quad\text{for every }a\text{ with }1\leq\operatorname{wt}(a)\leq m.
```

This page cites the characterization and does not derive it.
`test_correlation_immunity_is_independence_from_every_m_inputs` checks it
against the definition, by fixing every set of $`m`$ inputs to every value, on
12 functions of up to 5 variables.

The condition for order $`m`$ contains the condition for every smaller order,
so the orders at which $`f`$ is correlation immune run from 0 (no condition) up
to a largest one. `correlation_immunity` returns that largest order: the least
weight of a nonzero $`a`$ with $`W_f(a)\neq0`$, minus 1, or $`n`$ if
$`W_f(a)=0`$ for every nonzero $`a`$. A constant function $`c`$ is in the last
case: by orthogonality $`W_c(a)=(-1)^c\sum_x(-1)^{a\cdot x}=0`$ for every
$`a\neq0^n`$, so the code returns $`n`$. This agrees with the definition, since
a constant is independent of every set of coordinates.

A function is **$`m`$-resilient** when it is balanced and correlation immune of
order $`m`$. By the balance criterion and the Xiao–Massey characterization this
is

```math
W_f(a)=0\quad\text{for every }a\text{ with }\operatorname{wt}(a)\leq m,
```

and 0-resilient means balanced. `resiliency` returns $`-1`$ for an unbalanced
function, and for a balanced one the value of `correlation_immunity`, the
largest $`m`$ for which it is $`m`$-resilient.

For the example $`x_0x_1`$, $`W_f(e_0)=W_f(1)=2\neq0`$ with
$`\operatorname{wt}(e_0)=1`$, so `correlation_immunity` returns 0; and since
$`W_f(0)=2\neq0`$ it is unbalanced, and `resiliency` returns $`-1`$.

**Resiliency and degree.** [Siegenthaler 1984](../Bibliography.md#siegenthaler1984)
also bounds the degree of a resilient function: an $`m`$-resilient function of
$`n`$ variables with $`m\leq n-2`$ has degree at most $`n-m-1`$. This is cited,
not derived. Each order of resiliency gained lowers this upper bound on the
degree by one.

## Algebraic Immunity

A function $`g`$ **annihilates** $`f`$ when $`fg=0`$, the product taken
pointwise: $`g(x)=0`$ at every input where $`f(x)=1`$.
[Meier, Pasalic and Carlet 2004](../Bibliography.md#meierpasaliccarlet2004)
define the **algebraic immunity** of $`f`$ as the least degree of a nonzero
function that annihilates $`f`$ or $`f\oplus1`$:

```math
\operatorname{AI}(f)=\min\{\deg g:\;g\neq0,\;fg=0\text{ or }(f\oplus1)g=0\}.
```

The two cases correspond to the two values $`f`$ can be observed to take. If
$`fg=0`$, an observed output $`f(x)=1`$ forces the equation $`g(x)=0`$; if
$`(f\oplus1)g=0`$, an observed output $`f(x)=0`$ forces $`g(x)=0`$. Either way
the equation has degree $`\deg g`$ in the unknown input, and
$`\operatorname{AI}(f)`$ is the least degree an equation obtained this way can
have. [Algebraic Attacks](../attacks/Algebraic%20Attacks.md#raa--degree-reduction-via-annihilators)
describes how the reduced algebraic attack uses such equations, with the input
being the register state $`s_t`$ at clock cycle $`t`$ and $`k_t=f(s_t)`$ the
observed output. It works with a pair $`(g,h)`$ satisfying $`fg=h`$. The case
$`fg=0`$ is its pair with $`h=0`$, treated there: a cycle with $`k_t=1`$ gives
$`g(s_t)=0`$. The case $`(f\oplus1)g=0`$ is its pair with $`h=g`$, since
$`(f\oplus1)g=fg\oplus g`$ is 0 exactly when $`fg=g`$. Its identity
$`h(s_t)=k_t\,g(s_t)`$ then reads $`g(s_t)=k_t\,g(s_t)`$, so a cycle with
$`k_t=0`$ gives $`g(s_t)=0`$.

**How it is computed.** By definition $`fg=0`$ exactly when $`g`$ vanishes on
$`\operatorname{supp}f`$. Fix $`d`$, and let $`M_d`$ be the matrix over
$`\mathbb{F}_2`$ with one row for each $`x\in\operatorname{supp}f`$ and one
column for each monomial of degree at most $`d`$, the entry being the value of
the monomial at $`x`$. A function $`g`$ of degree at most $`d`$ is, by its ANF,
a vector $`c`$ of coefficients on these monomials, and $`M_dc`$ lists the
values of $`g`$ on $`\operatorname{supp}f`$. The ANF is unique
([Algebraic Normal Form](Algebraic%20Normal%20Form.md#the-transform-matrix)),
so a nonzero $`c`$ is a nonzero function. Hence a nonzero $`g`$ of degree at
most $`d`$ annihilating $`f`$ exists exactly when $`M_d`$ has a nonzero kernel
vector, that is, when its rank is less than its number of columns.

`algebraic_immunity` makes this test for $`d=0,1,\ldots`$, at each $`d`$ for
$`\operatorname{supp}f`$ and then for $`\operatorname{supp}(f\oplus1)`$, and
returns the first $`d`$ at which either matrix is deficient. It finds the rank
by Gaussian elimination over $`\mathbb{F}_2`$: each row is held as a bit vector,
reduced against the rows kept so far (each filed under its highest set bit),
and kept if anything remains; the number of rows kept is the rank. The matrix
has up to $`2^n`$ rows and $`\sum_{i\leq d}\binom ni`$ columns, and the
module's docstring puts its practical range at about a dozen variables.
`test_algebraic_immunity_is_the_least_degree_of_an_annihilator` checks it
against an exhaustive search through every polynomial in 4 variables, for
twelve functions.

**Example.** For $`f=x_0x_1`$, $`\operatorname{supp}f=\{3\}`$ and
$`\operatorname{supp}(f\oplus1)=\{0,1,2\}`$. At $`d=0`$ the only column is the
constant monomial 1, and both matrices, $`(1)`$ and $`(1,1,1)^{\top}`$, have
rank 1, equal to their number of columns: no annihilator of degree 0. At
$`d=1`$ the columns are $`1,x_0,x_1`$, and for $`\operatorname{supp}f`$ the
matrix is the single row $`(1\;1\;1)`$, of rank $`1<3`$. So
$`\operatorname{AI}(f)=1`$. The kernel vector $`(1,1,0)`$ is
$`g=1\oplus x_0`$, and indeed $`x_0x_1(1\oplus x_0)=x_0x_1\oplus x_0x_1=0`$,
using $`x_0^2=x_0`$.

A constant function has algebraic immunity 0: one of $`f`$ and $`f\oplus1`$ is
the zero function, which the nonzero constant $`g=1`$ annihilates. In the code,
the zero function's support is empty, and $`M_0`$ has no rows and one column.

**The bound $`\operatorname{AI}(f)\leq\lceil n/2\rceil`$** for $`n\geq1`$. Let
$`d=\lceil n/2\rceil`$. The number of monomials of degree at most $`d`$ is
$`\sum_{i\leq d}\binom ni`$, and it exceeds $`2^{n-1}`$. The binomial
coefficients are symmetric, $`\binom ni=\binom n{n-i}`$, and sum to $`2^n`$:

- For $`n`$ odd, $`d=(n+1)/2`$. The map $`i\mapsto n-i`$ sends
  $`\{0,\ldots,(n-1)/2\}`$ onto $`\{(n+1)/2,\ldots,n\}`$, so the coefficients
  up to $`(n-1)/2`$ sum to half of $`2^n`$, and
  $`\sum_{i\leq d}\binom ni=2^{n-1}+\binom n{(n+1)/2}`$.
- For $`n`$ even, $`d=n/2`$. The coefficients below $`n/2`$ and those above it
  have equal sums, which together with $`\binom n{n/2}`$ make $`2^n`$, so those
  below sum to $`(2^n-\binom n{n/2})/2`$, and
  $`\sum_{i\leq d}\binom ni=2^{n-1}+\binom n{n/2}/2`$.

The supports of $`f`$ and $`f\oplus1`$ partition $`\mathbb{F}_2^n`$, so one of
them has at most $`2^{n-1}`$ points. For that function $`M_d`$ has more
columns than rows; its rank is at most its number of rows, hence below its
number of columns, and a nonzero annihilator of degree at most $`d`$ exists.

## References

- O. S. Rothaus, "On 'Bent' Functions," 1976
  ([Rothaus 1976](../Bibliography.md#rothaus1976)): the name and definition of
  bent functions.
- T. Siegenthaler, "Correlation-Immunity of Nonlinear Combining Functions for
  Cryptographic Applications," 1984
  ([Siegenthaler 1984](../Bibliography.md#siegenthaler1984)): the definition of
  correlation immunity and the degree bound for resilient functions.
- Xiao Guo-Zhen and J. L. Massey, "A Spectral Characterization of
  Correlation-Immune Combining Functions," 1988
  ([Xiao and Massey 1988](../Bibliography.md#xiaomassey1988)): correlation
  immunity in terms of the Walsh transform.
- W. Meier, E. Pasalic and C. Carlet, "Algebraic Attacks and Decomposition of
  Boolean Functions," EUROCRYPT 2004
  ([Meier, Pasalic and Carlet 2004](../Bibliography.md#meierpasaliccarlet2004)):
  the definition of algebraic immunity.
- [Algebraic Normal Form](Algebraic%20Normal%20Form.md) for the ANF, its
  uniqueness and the algebraic degree.
- [Algebraic Attacks](../attacks/Algebraic%20Attacks.md) for the use of
  annihilators.
