# Linear Complexity and Berlekamp–Massey

Part of [Registers as Linear Systems](../Registers%20as%20Linear%20Systems.md). It continues from [Poles](Poles.md).

Many registers generate the same sequence. The size of the smallest one is the sequence's linear complexity, the quantity FRLab estimates and that the attacks depend on. This part shows that for a purely periodic sequence it is the number of poles left after cancellation, which is how a control engineer measures the order of a system, and that, as for a system identified from its impulse response, twice that many samples determine the whole sequence.

## Linear Complexity

The **linear complexity** $`L(s)`$ is the length of the shortest LFSR that generates $`s`$. In transform terms, it is the smallest $`L`$ for which some $`C(D) = 1 + c_1 D + \cdots + c_L D^L`$ makes $`C(D)S(D)`$ a polynomial of degree less than $`L`$. Here $`c_L = 0`$ is allowed, which permits a register whose last tap is absent. This is the definition of [Massey and Serconek 1996](../../Bibliography.md#masseyserconek1996), their equation (1).

**Proposition.** If $`S = R/P`$ in lowest terms, then $`L(s) = \max(\deg P,\ \deg R + 1)`$, and $`P`$ is the connection polynomial of every shortest LFSR.

*Proof.* Suppose $`C`$ works for length $`L`$. Since $`CS = CR/P`$ is a polynomial and $`\gcd(R, P) = 1`$, $`P`$ divides $`C`$; write $`C = PQ`$. Then $`CS = QR`$, and the two conditions read $`\deg P + \deg Q \leq L`$ and $`\deg Q + \deg R < L`$. Both are weakest at $`\deg Q = 0`$, and $`Q(0) = 1`$ then forces $`Q = 1`$. So $`C = P`$ attains the minimum $`L = \max(\deg P, \deg R + 1)`$, and nothing else does. $`\square`$

By [Every Pole Is a Root of Unity](Poles.md#every-pole-is-a-root-of-unity), $`\deg R < \deg P`$ exactly when $`s`$ is purely periodic. For such a sequence $`L(s) = \deg P`$: **linear complexity is the number of poles, counted with multiplicity, that remain after common factors are cancelled.** A sequence with a transient has $`\deg P < L(s)`$, so its shortest LFSR has a connection polynomial short of full degree, and that register is not invertible. The docstring of `berlekamp_massey` ([`lfsrSynthesis.py`](../../../../src/FRLab/Tools/RegisterSynthesis/lfsrSynthesis.py)) records the same condition.

In the running example $`\gcd(1 + D^2, 1 + D^2 + D^3) = 1`$, since $`1 + D^2 + D^3`$ is irreducible, so $`L(s) = 3`$, the three poles $`\alpha, \alpha^2, \alpha^4`$.

## The Order of a Minimal Realization

A **realization** of $`s`$ of dimension $`n`$ is a triple $`U, x_0, \ell`$ of size $`n`$ with $`s[t] = \ell\, U^t x_0`$, as in [The State-Space Form](Transfer%20Functions.md#the-state-space-form). The smallest such $`n`$ equals $`L(s)`$. A realization of dimension $`n`$ gives $`S = \ell\, \operatorname{Adj}(I + UD)\, x_0 / \det(I + UD)`$ with $`\deg \det(I + UD) \leq n`$ and a numerator of degree less than $`n`$, so $`C = \det(I + UD)`$ shows $`L(s) \leq n`$. Conversely, the Fibonacci register of length $`L(s)`$ is a realization of dimension $`L(s)`$.

Neither argument uses a property of the field. Over $`\mathbb{R}`$, for a sequence with $`\deg R < \deg P`$, read as an impulse response with $`S`$ as its transfer function, it is the statement control theory knows: the order of a minimal realization is the degree of the denominator of the transfer function in lowest terms.

## Berlekamp–Massey

The **Berlekamp–Massey algorithm** ([Berlekamp 1968](../../Bibliography.md#berlekamp1968), [Massey 1969](../../Bibliography.md#massey1969)) takes a prefix $`s[0], \ldots, s[n-1]`$ and returns a shortest LFSR that generates it. This is the realization problem posed for data: given the first $`n`$ samples of a response, find a system of least order that reproduces them. FRLab's `berlekamp_massey` returns the length and the connection polynomial, in the dual convention, so the polynomial can be passed directly to the `Fibonacci` and `Galois` constructors ([Polynomial Conventions — Berlekamp-Massey Output](../../conventions/Polynomial%20Conventions.md#berlekamp-massey-output)).

How much data suffices follows from the transform. **Two LFSRs of length at most $`L`$ that agree on the first $`2L`$ bits generate the same sequence.** Let their connection polynomials be $`C_1, C_2`$ and their outputs $`S_1, S_2`$, so $`C_i S_i = R_i`$ with $`\deg C_i \leq L`$ and $`\deg R_i < L`$. Agreement on $`2L`$ bits means $`S_1 \equiv S_2 \pmod{D^{2L}}`$, so

```math
C_2 R_1 = C_2 C_1 S_1 \equiv C_1 C_2 S_2 = C_1 R_2 \pmod{D^{2L}}.
```

Both sides have degree at most $`2L - 1`$, so they are equal as polynomials. Dividing by $`C_1 C_2`$, which is invertible because both constant terms are 1, gives $`S_1 = S_2`$.

Apply this with $`L = L(s)`$ and a prefix of $`n \geq 2L(s)`$ bits. A shortest LFSR for $`s`$ generates the prefix, so the algorithm returns a register of length at most $`L(s)`$. That register and the shortest one agree on at least $`2L(s)`$ bits, so the returned register generates all of $`s`$, and by minimality its length is $`L(s)`$. So $`2L(s)`$ bits suffice. Over $`\mathbb{R}`$ the same argument says that $`2n`$ samples of the impulse response of a system of order at most $`n`$ determine its transfer function.

The bound cannot be lowered. In the running example $`L = 3`$, and the first $`2L - 1 = 5`$ bits $`1, 0, 0, 1, 0`$ are also generated by $`C = 1 + D^3`$, which gives the period-3 sequence $`1, 0, 0, 1, 0, 0, \ldots`$. The two sequences first differ at $`t = 5`$.

Counting poles this way needs $`P`$ in lowest terms and its factorization. The next part, [The Fourier Transform](The%20Fourier%20Transform.md), tests every candidate pole of a periodic sequence directly, and counting the ones present gives $`L(s)`$ again.
