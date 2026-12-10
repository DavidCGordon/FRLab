# Transfer Functions

Part of [Registers as Linear Systems](../Registers%20as%20Linear%20Systems.md). It uses the D-transform and the primal/dual distinction of [Polynomial Conventions](../../conventions/Polynomial%20Conventions.md#the-primaldual-framework).

A linear register is described by a recurrence. This part turns the recurrence into a quotient of two polynomials, the form in which a control engineer writes a linear system, so that the later parts can read the register's behavior off the denominator.

## The D-Transform

A binary sequence $`s = (s[0], s[1], s[2], \ldots)`$ has **D-transform**

```math
S(D) = \sum_{t \geq 0} s[t]\, D^t \in \mathbb{F}_2[[D]],
```

a formal power series. Multiplying by $`D`$ delays the sequence by one step. Multiplying by a polynomial $`P(D) = \sum_i c_i D^i`$ convolves with its coefficients: the coefficient of $`D^t`$ in $`P(D)S(D)`$ is $`\sum_i c_i\, s[t - i]`$, with $`s[u] = 0`$ for $`u < 0`$. Substituting $`D = z^{-1}`$ gives the z-transform $`\sum_t s[t] z^{-t}`$. FRLab writes transforms in $`D`$; [Polynomial Conventions — Generating Function Conventions](../../conventions/Polynomial%20Conventions.md#generating-function-conventions) records the choice and the reversal of polynomials it causes.

A power series with constant term 1 has an inverse in $`\mathbb{F}_2[[D]]`$, so a quotient $`R(D)/P(D)`$ with $`P(0) = 1`$ is again a sequence. The quotient used most is the geometric series. For any $`\alpha`$ in a field of characteristic 2,

```math
\frac{1}{1 + \alpha D} = \sum_{t \geq 0} \alpha^t D^t,
```

because multiplying the right side by $`1 + \alpha D`$ gives $`\sum_t \alpha^t D^t + \sum_t \alpha^{t+1} D^{t+1} = 1`$: every term after the first appears twice. When $`\alpha`$ lies in an extension field $`\mathbb{F}_{2^m}`$, the computation takes place in $`\mathbb{F}_{2^m}[[D]]`$.

## The Register as a Filter

Let $`P(D) = 1 + c_1 D + \cdots + c_L D^L`$ with $`c_i \in \mathbb{F}_2`$. A Fibonacci LFSR of length $`L`$ with **connection polynomial** $`P`$ emits a sequence satisfying

```math
s[t] = c_1\, s[t-1] + c_2\, s[t-2] + \cdots + c_L\, s[t-L] \qquad (t \geq L),
```

where $`+`$ is XOR. Its seed is the first $`L`$ bits $`s[0], \ldots, s[L-1]`$. This $`P`$ is the **dual** polynomial of the output, the one that convolves it to zero from index $`L`$ on, and it is the polynomial FRLab's `Fibonacci` constructor takes ([Polynomial Conventions — Fibonacci LFSR](../../conventions/Polynomial%20Conventions.md#fibonacci-lfsr)).

The solutions of the recurrence form a linear time-invariant system over $`\mathbb{F}_2`$: the XOR of two solutions is a solution, and so is the shift $`t \mapsto s[t+1]`$ of a solution. With $`c_0 = 1`$, the coefficient of $`D^t`$ in $`P(D)S(D)`$ is $`\sum_{i=0}^{\min(t, L)} c_i\, s[t-i]`$, and the recurrence says exactly that it vanishes for $`t \geq L`$. So

```math
P(D)\, S(D) = R(D), \qquad \deg R < L, \qquad S(D) = \frac{R(D)}{P(D)}.
```

Compare the system with input $`x`$ and output $`y`$ given by $`y[t] = x[t] + c_1 y[t-1] + \cdots + c_L y[t-L]`$, started from $`y[t] = 0`$ for $`t < 0`$. Its transforms satisfy $`P(D)\, Y(D) = X(D)`$, so its transfer function is $`1/P(D)`$. By the display above, the register's output is this system's response to the input $`x = R`$: a burst $`r_0, \ldots, r_{L-1}`$ followed by zeros.

The seed and the burst determine each other. For $`t < L`$,

```math
r_t = s[t] + c_1\, s[t-1] + \cdots + c_t\, s[0],
```

a lower-triangular map from $`(s[0], \ldots, s[L-1])`$ to $`(r_0, \ldots, r_{L-1})`$ with ones on the diagonal, hence a bijection. Running the register from a seed is the same as driving the filter $`1/P`$, at rest, with a length-$`L`$ input. Control theory uses the same exchange between initial conditions and an input applied to a system at rest.

## The State-Space Form

Any linear register, Fibonacci or not, has a state $`x_t \in \mathbb{F}_2^n`$, an update $`x_{t+1} = U x_t`$ with $`U`$ an $`n \times n`$ matrix over $`\mathbb{F}_2`$, and an output bit $`s[t] = \ell\, x_t`$, where the row vector $`\ell`$ XORs the observed state bits. Then $`s[t] = \ell\, U^t x_0`$ and

```math
S(D) = \ell \Bigl(\sum_{t \geq 0} U^t D^t\Bigr) x_0 = \ell\,(I + UD)^{-1} x_0 = \frac{\ell\, \operatorname{Adj}(I + UD)\, x_0}{\det(I + UD)}.
```

The second equality holds because $`(I + UD)\sum_t U^t D^t = I`$, by the same cancellation as the scalar geometric series. The third is Cramer's rule. With $`\chi_U(x) = \det(xI + U)`$ the characteristic polynomial of $`U`$, the denominator is its reverse:

```math
\det(I + UD) = \det\bigl(D\,(D^{-1} I + U)\bigr) = D^n \chi_U(D^{-1}).
```

Write $`\chi_U(x) = x^k g(x)`$ with $`g(0) \neq 0`$, so that $`k`$ counts the zero eigenvalues of $`U`$. Then $`\det(I + UD) = D^{n-k} g(D^{-1})`$, a polynomial of degree $`n - k`$ with constant term 1, which vanishes at $`D = \gamma^{-1}`$ for each root $`\gamma`$ of $`g`$. In $`z = D^{-1}`$ it vanishes at the **nonzero** eigenvalues of $`U`$. The entries of the adjugate are $`(n-1) \times (n-1)`$ minors, of degree at most $`n - 1`$ in $`D`$. So every linear register of dimension $`n`$ has an output transform $`R/P`$ with $`\deg P \leq n`$ and $`\deg R < n`$, before any common factors are cancelled. When $`U`$ is singular, $`\deg P = n - k < n`$, and $`R`$ may have degree at least $`\deg P`$.

This is the control formula $`Y(z) = \ell\, z\,(zI - U)^{-1} x_0`$ written in $`D = z^{-1}`$. With a driving input added, it becomes the resolvent of [Resolvent Analysis](../Resolvent%20Analysis.md).

## The Running Example

Take $`P(D) = 1 + D^2 + D^3`$, so $`s[t] = s[t-2] + s[t-3]`$. From the seed $`1, 0, 0`$ the register emits

```text
t     0  1  2  3  4  5  6 | 7  8  9
s[t]  1  0  0  1  0  1  1 | 1  0  0
```

and repeats with period 7. Here $`c_1 = 0`$ and $`c_2 = 1`$, so the burst is $`r_0 = s[0] = 1`$, $`r_1 = s[1] + c_1 s[0] = 0`$ and $`r_2 = s[2] + c_1 s[1] + c_2 s[0] = 1`$:

```math
S(D) = \frac{1 + D^2}{1 + D^2 + D^3}.
```

As a check, the coefficient of $`D^3`$ in $`(1 + D^2 + D^3)\, S(D)`$ is $`s[3] + s[1] + s[0] = 1 + 0 + 1 = 0`$.

The next part, [Poles](Poles.md), factors the denominator: its roots decide which exponentials the sequence is made of.
