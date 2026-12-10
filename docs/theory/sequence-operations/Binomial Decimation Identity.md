# Binomial Decimation Identity

For positive integers $`d, k`$ and every non-negative integer $`n`$,

```math
\binom{dn}{k} \;\equiv\; \sum_{i=0}^{k} a_i \binom{n}{i} \pmod{2},
\qquad
a_i \;\equiv\; \sum_{j \,\preccurlyeq\, i} \binom{dj}{k} \pmod{2},
```

where $`\preccurlyeq`$ is the **bit-subset order**: $`j \preccurlyeq i`$ when every bit set in the binary representation of $`j`$ is also set in $`i`$ (equivalently, $`j \mathop{\&} i = j`$). [Möbius Inversion on the Bit-Subset Lattice](../boolean-functions/Moebius%20Inversion%20on%20the%20Bit-Subset%20Lattice.md) treats this order and the subset-sum transform that produces the $`a_i`$.

The identity writes the parity of $`\binom{dn}{k}`$, as a function of $`n`$, in the basis $`\binom{n}{i} \bmod 2`$, the basis in which the [Algebraic Normal Form](../boolean-functions/Algebraic%20Normal%20Form.md) of a Boolean function is written. It says two things about the coordinates: each is a sum of values of $`\binom{dj}{k}`$ over the bit-subsets $`j`$ of $`i`$, and they vanish above $`i = k`$. [Decimation, Expansion, and Linear Complexity](Decimation%20Expansion%20and%20Linear%20Complexity.md) uses it to follow a term $`\binom{t}{r}\alpha^t`$ of a sequence through decimation, which turns it into $`\binom{dt}{r}(\alpha^d)^t`$.

## The Idea

Over the integers, every polynomial $`g`$ of degree $`k`$ can be written in the basis $`\binom{n}{0}, \ldots, \binom{n}{k}`$, and its coordinates are its iterated forward differences at $`0`$ (Newton's forward-difference formula). Those differences are signed sums of values of $`g`$ with binomial weights. Modulo 2 the signs disappear, and by Lucas' theorem a binomial weight $`\binom{i}{j}`$ is odd exactly when $`j \preccurlyeq i`$, so the weighted sum becomes the subset sum in the statement. The sum stops at $`k`$ because $`g`$ has degree $`k`$. The proof below carries this out for $`g(n) = \binom{dn}{k}`$.

## Proof

### Step 1: integer coordinates

Let $`g(n) = \binom{dn}{k} = dn(dn-1)\cdots(dn-k+1)/k!`$, a polynomial in $`n`$ of degree $`k`$ with rational coefficients. The polynomials $`\binom{n}{0}, \binom{n}{1}, \ldots, \binom{n}{k}`$ have degrees $`0, 1, \ldots, k`$, so they form a basis of the polynomials of degree at most $`k`$, and

```math
g(n) \;=\; \sum_{i=0}^{k} c_i \binom{n}{i}
```

for unique rational numbers $`c_i`$.

### Step 2: each coordinate is an iterated difference

Let $`\Delta`$ be the forward difference, $`(\Delta h)(n) = h(n+1) - h(n)`$. Pascal's rule $`\binom{n+1}{l} - \binom{n}{l} = \binom{n}{l-1}`$ says that $`\Delta`$ lowers the index of a binomial polynomial by one, and $`\Delta \binom{n}{0} = 0`$. So $`\Delta^i \binom{n}{l} = \binom{n}{l-i}`$ (zero when $`l < i`$), and at $`n = 0`$ this is $`1`$ when $`l = i`$ and $`0`$ otherwise. Applying $`\Delta^i`$ to the expansion of Step 1 and setting $`n = 0`$ therefore leaves only $`c_i`$:

```math
c_i \;=\; (\Delta^i g)(0) \;=\; \sum_{j=0}^{i} (-1)^{i-j} \binom{i}{j}\, g(j).
```

The second equality writes $`\Delta = E - 1`$, where $`(Eh)(n) = h(n+1)`$ is the shift, and expands $`(E - 1)^i`$ by the binomial theorem, which applies because $`E`$ and $`1`$ commute. Since $`g`$ takes integer values, every $`c_i`$ is an integer.

### Step 3: reduce modulo 2

Modulo 2, $`(-1)^{i-j} \equiv 1`$. Lucas' theorem ([Lucas 1878](../Bibliography.md#lucas1878)) gives $`\binom{i}{j} \equiv \prod_b \binom{i_b}{j_b} \pmod{2}`$, the product running over bit positions $`b`$, with $`i_b`$ and $`j_b`$ the bits of $`i`$ and $`j`$ at position $`b`$. A factor $`\binom{i_b}{j_b}`$ is $`0`$ only when $`j_b = 1`$ and $`i_b = 0`$, so $`\binom{i}{j}`$ is odd exactly when $`j \preccurlyeq i`$. Hence

```math
c_i \;\equiv\; \sum_{j \,\preccurlyeq\, i} g(j) \;=\; \sum_{j \,\preccurlyeq\, i} \binom{dj}{k} \pmod{2},
```

which is $`a_i`$. Reducing the expansion of Step 1 modulo 2 gives the identity. $`\square`$

Step 3 is the passage from $`\mathbb{Z}`$ to $`\mathbb{F}_2`$ that [Algebraic Normal Form](../boolean-functions/Algebraic%20Normal%20Form.md#the-transform-is-self-inverse) describes for the evaluation matrix: over $`\mathbb{Z}`$ the inverse of Pascal's triangle carries the signs $`(-1)^{i-j}`$, and over $`\mathbb{F}_2`$ they collapse to the subset sum.

### Consequences

**Truncation.** For $`i > k`$, $`(\Delta^i g)(0) = 0`$ because $`g`$ has degree $`k`$, so by Step 3 the subset sum $`\sum_{j \preccurlyeq i} \binom{dj}{k}`$ is even for every $`i > k`$. The Boolean function $`n \mapsto \binom{dn}{k} \bmod 2`$ therefore has no coordinate above $`k`$ in the binomial basis, however many bits of $`n`$ it depends on.

**Top coefficient.** $`c_k = d^k`$. The leading coefficient of $`\binom{dn}{k}`$ in $`n`$ is $`d^k/k!`$, and among $`\binom{n}{0}, \ldots, \binom{n}{k}`$ only $`\binom{n}{k}`$ has degree $`k`$, with leading coefficient $`1/k!`$. When $`d`$ is odd, $`c_k`$ is odd, so modulo 2

```math
\binom{dn}{k} \;\equiv\; \binom{n}{k} + \sum_{i<k} a_i \binom{n}{i} \pmod{2}.
```

## Example

Take $`d = 3`$ and $`k = 2`$, so $`g(n) = \binom{3n}{2}`$, with $`g(0), g(1), g(2), g(3) = 0, 3, 15, 36`$.

Over $`\mathbb{Z}`$, the differences of Step 2 give $`c_0 = g(0) = 0`$, $`c_1 = g(1) - g(0) = 3`$ and $`c_2 = g(2) - 2g(1) + g(0) = 9 = 3^2`$, so $`\binom{3n}{2} = 3\binom{n}{1} + 9\binom{n}{2}`$. Expanding, $`3n + 9n(n-1)/2 = 3n(3n-1)/2`$, as it should be.

Modulo 2, the parities of $`g(0), \ldots, g(3)`$ are $`0, 1, 1, 0`$, and the subset sums are

- $`a_0 = g(0) = 0`$,
- $`a_1 = g(0) + g(1) \equiv 1`$,
- $`a_2 = g(0) + g(2) \equiv 1`$,
- $`a_3 = g(0) + g(1) + g(2) + g(3) \equiv 0`$, as truncation requires.

So $`\binom{3n}{2} \equiv \binom{n}{1} + \binom{n}{2} \pmod{2}`$. At $`n = 0, \ldots, 5`$ the left side is $`0, 3, 15, 36, 66, 105`$ and the right side is $`0, 1, 3, 6, 10, 15`$; both have parities $`0, 1, 1, 0, 0, 1`$.

## Connections

- **[Möbius Inversion on the Bit-Subset Lattice](../boolean-functions/Moebius%20Inversion%20on%20the%20Bit-Subset%20Lattice.md):** the subset-sum transform of Step 3, and the order $`\preccurlyeq`$.
- **[Decimation, Expansion, and Linear Complexity](Decimation%20Expansion%20and%20Linear%20Complexity.md):** decimation by $`d`$ turns a term $`\binom{t}{r}\alpha^t`$ into $`\binom{dt}{r}(\alpha^d)^t`$. That document uses the identity to bound the linear complexity of a decimated sequence, and the odd top coefficient $`c_r = d^r`$ to find the Jordan sizes after decimation by an odd $`d`$.
