# Division Property

The division property is a way to describe what algebraic information remains in a multiset of intermediate values without enumerating every value or every monomial. It grew out of integral cryptanalysis: instead of recording only that an XOR sum is balanced, it records a family of monomial moments that are guaranteed to vanish.

This document uses the bit-subset order and matrix orientation from [Matrix Indexing](../conventions/Matrix%20Indexing.md), [Algebraic Normal Form](Algebraic%20Normal%20Form.md), and [Möbius Inversion on the Bit-Subset Lattice](Moebius%20Inversion%20on%20the%20Bit-Subset%20Lattice.md). The original division-property reference is Todo's EUROCRYPT 2015 paper, *Structural Evaluation by Generalized Integral Property* ([Todo 2015](../Bibliography.md#todo2015)).

## History and Motivation

Integral attacks study a collection of inputs, often called a structure, and test XOR sums of selected output coordinates. The classical integral statement is therefore a statement about moments of a multiset. A division-property label records which monomial moments are forced to vanish, allowing that information to be propagated through several rounds of a cipher.

[Todo 2015](../Bibliography.md#todo2015) introduced the division property with **word-based** labels. The state is split into $`m`$ words of $`l`$ bits, and a label is a vector of $`m`$ integers: a moment may be nonzero only if, in every word, the Hamming weight of the mask reaches the label's entry for that word. Todo writes the property $`D^{l,m}_K`$ for a set $`K`$ of such labels. [Todo and Morii 2016](../Bibliography.md#todomorii2016) introduced the **bit-based** division property, whose labels are bit masks with one bit per state coordinate; it is the form this page defines. Sending a mask to its vector of per-word Hamming weights maps bit-based labels onto word-based ones. Many masks have the same image, so the word-based form has fewer labels and cannot distinguish two masks with the same per-word weights, while the bit-based form has $`2^n`$ labels.

**Division trails** turn propagation into a relation between input and output labels. For a linear or nonlinear component, a trail records one allowed transition; a collection of trails gives an upper bound on the labels that can survive. A propagation rule is meaningful only after the label type and the direction of the transition have been specified.

## The Poset Definition

Let $`X`$ be a multiset of vectors in $`\mathbb F_2^n`$. For a mask $`u\in\{0,1\}^n`$, define its monomial moment by

```math
M_u(X)=\bigoplus_{x\in X}\prod_{i=0}^{n-1}x_i^{u_i}.
```

The product is 1 when every coordinate selected by $`u`$ is 1, and 0 otherwise. Thus $`M_u(X)`$ is the XOR sum of the monomial indexed by $`u`$ over the multiset.

Write $`u\preccurlyeq v`$ when $`u_i\leq v_i`$ for every coordinate. For bit masks this is exactly the [bit-subset relation](Moebius%20Inversion%20on%20the%20Bit-Subset%20Lattice.md#the-bit-subset-partial-order): $`u\preccurlyeq v`$ means that every 1-bit of $`u`$ is also a 1-bit of $`v`$.

A multiset has the **bit-based division property** $`D_\alpha`$ when

```math
M_u(X)=0\qquad\text{for every }u\text{ with }\alpha\not\preccurlyeq u.
```

Equivalently, only moments whose masks contain $`\alpha`$ are allowed to remain nonzero. Larger labels are stronger statements: if $`\beta\preccurlyeq\alpha`$, then $`D_\alpha`$ implies $`D_\beta`$. Indeed, a mask $`u`$ with $`\beta\not\preccurlyeq u`$ also has $`\alpha\not\preccurlyeq u`$, since $`\alpha\preccurlyeq u`$ would give $`\beta\preccurlyeq\alpha\preccurlyeq u`$; so $`D_\alpha`$ forces $`M_u(X)=0`$. The label $`0^n`$ imposes no vanishing condition; the label $`1^n`$ says that every moment except the full-product moment vanishes.

The labels are therefore ordered by $`\preccurlyeq`$, the coordinatewise containment of masks, and not by ordinary integer size.

This page treats a property with a single label $`\alpha`$. The definitions in [Todo 2015](../Bibliography.md#todo2015) and [Todo and Morii 2016](../Bibliography.md#todomorii2016) allow a set $`K`$ of labels: a moment may be nonzero only if its mask contains some $`k\in K`$, so the set of masks allowed to be nonzero is the union of the sets $`\{u:k\preccurlyeq u\}`$ over $`k\in K`$. The support bounds below are unions over the masks allowed to be nonzero, so they extend to a set of labels by taking the union over its elements.

## Three Vectors and Two Conversions

In this section a mask is written as the set of its 1-coordinates: $`S`$ stands for the mask $`u`$ whose 1-bits are the elements of $`S`$, $`x^S=\prod_{i\in S}x_i`$ is its monomial, and $`M_S`$ is the moment $`M_u(X)`$. The structure is the multiset $`X`$.

There are three vectors that are easy to confuse:

1. **Input-set vector.** Let $`q_T`$ indicate whether the structure contains the input mask $`T`$ with odd multiplicity.
2. **Moment vector.** Let $`M_S`$ be the XOR sum of the monomial $`x^S`$ over the structure.
3. **ANF coefficient vector.** Let $`a_S`$ be the coefficient of the monomial $`x^S`$ in a Boolean function.

For an input mask $`T`$, the monomial $`x^S`$ evaluates to 1 exactly when $`S\subseteq T`$. Therefore input multiplicities and moments are related by the upward zeta transform:

```math
M_S=\bigoplus_{T\supseteq S}q_T.
```

In matrix form this is $`M=\mathsf C_n q`$, where $`\mathsf C_n`$ is the upward zeta transform of [Dihedral Symmetries of the Boolean Transform](Dihedral%20Symmetries%20of%20the%20Boolean%20Transform.md#the-four-basic-operations): the $`2^n\times2^n`$ matrix over $`\mathbb F_2`$, acting on column vectors indexed by masks, with $`(\mathsf C_n v)_S=\bigoplus_{T\supseteq S}v_T`$. The subscript is the number of variables (that document writes it $`m`$). Since $`\mathsf C_n`$ is self-inverse over $`\mathbb F_2`$, the same transform recovers the parity of the input-set vector from the exact moment vector.

For a Boolean function, ANF coefficients and truth-table values instead satisfy

```math
 f(T)=\bigoplus_{S\subseteq T}a_S,
```

which is $`f=\mathsf B_n a`$ for the downward zeta transform $`\mathsf B_n`$, the matrix with $`(\mathsf B_n v)_T=\bigoplus_{S\subseteq T}v_S`$. This is the Möbius transform of [Algebraic Normal Form](Algebraic%20Normal%20Form.md#the-transform-matrix). Like $`\mathsf C_n`$, the matrix $`\mathsf B_n`$ is its own inverse over $`\mathbb F_2`$.

So there are two zeta conversions:

```math
\boxed{\text{ANF coefficients }a\xrightarrow{\mathsf B_n}\text{ truth values }f}
```

and

```math
\boxed{\text{input-set parities }q\xrightarrow{\mathsf C_n}\text{ monomial moments }M}.
```

The two matrices are transposes of each other. The entry of $`\mathsf B_n`$ in row $`T`$ and column $`S`$ is 1 exactly when $`S\subseteq T`$, and the entry of $`\mathsf C_n`$ in row $`S`$ and column $`T`$ is 1 under the same condition, so $`\mathsf C_n=\mathsf B_n^{\top}`$. The next section shows that $`\mathsf C_n`$ is also the conjugate of $`\mathsf B_n`$ by mask complementation.

The vectors $`q`$ and $`M`$ determine each other, since $`M=\mathsf C_n q`$ and $`\mathsf C_n`$ is invertible; both record the structure $`X`$ only through its multiplicities modulo 2. The vector $`a`$ belongs to a Boolean function $`f`$, any function evaluated on the structure (in an integral attack, an output bit of the cipher), and the moment vector is what says something about $`f`$ on $`X`$. Expanding $`f`$ in its ANF and exchanging the two sums,

```math
\bigoplus_{x\in X}f(x)=\bigoplus_{x\in X}\,\bigoplus_{S}a_Sx^S=\bigoplus_{S}a_S\,M_S.
```

So the XOR sum of $`f`$ over $`X`$ pairs $`a`$ with $`M`$ coordinate by coordinate: both vectors are indexed by masks, and in each the mask $`S`$ stands for the monomial $`x^S`$. If $`X`$ has $`D_\alpha`$, every $`M_S`$ with $`\alpha\not\preccurlyeq S`$ vanishes, so

```math
\bigoplus_{x\in X}f(x)=\bigoplus_{S:\,\alpha\preccurlyeq S}a_S\,M_S,
```

and the sum is 0 whenever no monomial $`x^S`$ of $`f`$ has $`\alpha\preccurlyeq S`$. This is how a division property predicts a vanishing XOR sum.

## Complement and the Dual Description

The antidiagonal transform $`J_n`$ is the permutation matrix that sends a mask $`S`$ to its complement $`S^{\mathsf c}`$, so that $`(J_n v)_S=v_{S^{\mathsf c}}`$. Conjugating a zeta transform by $`J_n`$ exchanges subsets and supersets. The entry of $`J_n\mathsf B_nJ_n`$ in row $`S`$ and column $`T`$ is the entry of $`\mathsf B_n`$ in row $`S^{\mathsf c}`$ and column $`T^{\mathsf c}`$, which is 1 exactly when $`T^{\mathsf c}\subseteq S^{\mathsf c}`$, that is, when $`S\subseteq T`$. This is the entry of $`\mathsf C_n`$, so

```math
\mathsf C_n=\mathsf B_n^{\top}=J_n\mathsf B_nJ_n.
```

The same complement $`J_n`$ relates a support condition on present variables to one on absent variables; [What the Matrices Do to a Label](#what-the-matrices-do-to-a-label) below states this for division-property labels. In the [Cayley diagram](Dihedral%20Symmetries%20of%20the%20Boolean%20Transform.md#cayley-diagram) of the group generated by $`\mathsf B_n`$ and $`J_n`$, the two order-3 compositions are

```math
\mathsf A_n=\mathsf B_nJ_n,
\qquad
\mathsf D_n=J_n\mathsf B_n.
```

The factor on the right acts first on a column vector. Thus $`\mathsf A_n`$ means “complement, then downward zeta,” while $`\mathsf D_n`$ means “downward zeta, then complement.” These descriptions are exact for coefficient, value, input-parity, or moment vectors.

A division-property calculation tracks only which coordinates of such a vector can be nonzero, and for supports the matrices give an inclusion rather than an equality. Write $`\operatorname{supp}v`$ for the set of coordinates where $`v`$ is 1 and $`e_i`$ for the $`i`$-th standard basis vector. For a 0/1 matrix $`\mathsf X`$ we have $`\mathsf Xv=\bigoplus_{i\in\operatorname{supp}v}\mathsf Xe_i`$, so

```math
\operatorname{supp}(\mathsf Xv)\subseteq\bigcup_{i\in\operatorname{supp}v}\operatorname{supp}(\mathsf Xe_i).
```

The inclusion can be strict, because two columns $`\mathsf Xe_i`$ that are both 1 in the same coordinate cancel there.

### What the Matrices Do to a Label

A multiset with the property $`D_\alpha`$ has a moment vector $`M`$ whose support lies in $`\{T:\alpha\preccurlyeq T\}`$. The inclusion above bounds $`\operatorname{supp}(\mathsf XM)`$ by the union of the supports of the columns $`\mathsf Xe_T`$ over those $`T`$. From the definitions of $`\mathsf B_n`$, $`\mathsf C_n`$ and $`J_n`$, the columns are

- $`\mathsf I_ne_T=e_T`$ and $`J_ne_T=e_{T^{\mathsf c}}`$;
- $`\mathsf B_ne_T`$ is 1 exactly at the masks $`S\supseteq T`$, and $`\mathsf C_ne_T`$ exactly at the masks $`S\subseteq T`$;
- $`\mathsf A_ne_T=\mathsf B_ne_{T^{\mathsf c}}`$ is 1 exactly at the masks $`S\supseteq T^{\mathsf c}`$, and $`\mathsf D_ne_T=J_n\mathsf B_ne_T`$ exactly at the masks $`S`$ with $`S^{\mathsf c}\supseteq T`$, that is, $`S\cap T=\varnothing`$.

Taking the union over all $`T`$ with $`\alpha\preccurlyeq T`$:

| Matrix | Bound on $`\operatorname{supp}(\mathsf XM)`$ | Reading |
|---|---|---|
| $`\mathsf I_n`$, $`\mathsf B_n`$ | $`\{S:\alpha\preccurlyeq S\}`$ | the label $`\alpha`$ is kept |
| $`J_n`$, $`\mathsf D_n`$ | $`\{S:S\cap\alpha=\varnothing\}`$ | every mask that survives avoids $`\alpha`$ |
| $`\mathsf C_n`$, $`\mathsf A_n`$ | every mask | no condition |

For $`\mathsf B_n`$, each $`\{S:S\supseteq T\}`$ with $`T\supseteq\alpha`$ lies inside $`\{S:S\supseteq\alpha\}`$, and $`T=\alpha`$ attains it. For $`J_n`$, the masks $`T^{\mathsf c}`$ with $`T\supseteq\alpha`$ are exactly the masks disjoint from $`\alpha`$. For $`\mathsf D_n`$, $`S\cap T=\varnothing`$ with $`T\supseteq\alpha`$ forces $`S\cap\alpha=\varnothing`$, and $`T=\alpha`$ attains every such $`S`$. For $`\mathsf C_n`$ and $`\mathsf A_n`$, the full mask $`T=\{0,\ldots,n-1\}`$ satisfies $`\alpha\preccurlyeq T`$, and its column is 1 at every mask: $`\mathsf C_ne_T`$ because every $`S`$ is a subset of $`T`$, and $`\mathsf A_ne_T=\mathsf B_ne_\varnothing`$ because every $`S`$ contains $`\varnothing`$.

So $`\mathsf B_n`$ maps the label $`\alpha`$ to itself. $`J_n`$ and $`\mathsf D_n`$ do not map it to another label $`D_\beta`$: they turn the presence condition "every surviving mask contains $`\alpha`$" into the absence condition "every surviving mask is disjoint from $`\alpha`$". $`\mathsf C_n`$ and $`\mathsf A_n`$ keep no information from the label. All three rows are upper bounds; the actual support can be smaller where entries cancel.

## Propagation Rules

A propagation rule is a sound implication from an input property to an output property. At the exact polynomial level, the rules come from expanding the component's ANF. At the division-property level, one keeps every output label that could arise and discards coefficient cancellations.

### Constants

The constant 0 contributes no monomial, and the constant 1 contributes only the empty monomial. XOR with a constant vector $`c`$, $`y=x\oplus c`$, does introduce masks. Write masks as sets, as in [Three Vectors and Two Conversions](#three-vectors-and-two-conversions), and let $`C`$ be the set of coordinates with $`c_i=1`$. Choosing $`x_i`$ or $`c_i`$ from each factor of the output monomial for $`u`$,

```math
\prod_{i\in u}(x_i\oplus c_i)=\bigoplus_{v\subseteq u}x^v\prod_{i\in u\setminus v}c_i=\bigoplus_{v\subseteq u,\;u\setminus v\subseteq C}x^v,
```

so every $`v\subseteq u`$ that differs from $`u`$ only in coordinates of $`C`$ appears, nonempty proper sub-masks among them. What is preserved is that every mask introduced is a sub-mask of $`u`$, and that keeps the label: summing the expansion over a multiset $`X`$ gives $`M_u(X\oplus c)=\bigoplus_{v}M_v(X)`$ over those $`v`$, so if $`X`$ has $`D_\alpha`$ and $`M_u(X\oplus c)=1`$, some $`M_v(X)=1`$ with $`\alpha\preccurlyeq v\subseteq u`$, and $`X\oplus c`$ has $`D_\alpha`$ too.

### Copying and permutations

A wire copy transports the corresponding coordinate. A permutation $`\pi`$ sends a mask $`S`$ to $`\pi(S)`$. In matrix language, a permutation matrix simply permutes the mask coordinates; in a division trail, this gives a deterministic relabelling of the mask.

### XOR and linear maps

For an XOR gate, expand the selected output monomial into products of input terms. A linear map is handled in the same way: for an output mask $`u`$, compute the ANF of the product of the selected output coordinates, then record every input mask that appears. Because the expansion keeps the cancellations, the masks recorded are exactly the input monomials of that output monomial. Division-trail rules, applied gate by gate, keep transitions without tracking cancellation. This page does not state those rules; [Todo and Morii 2016](../Bibliography.md#todomorii2016) gives them for the bit-based property. What their soundness guarantees about the expansion is the following.

**Claim.** Let $`y=L(x)`$ and write $`y^u=\prod_{i:\,u_i=1}y_i`$, a Boolean function of $`x`$ with ANF coefficients $`a`$. For every input mask $`v`$ with $`a_v=1`$, some trail starting at the input label $`v`$ ends at an output label $`k'\preccurlyeq u`$.

*Proof.* Since $`\mathsf C_n`$ is invertible, the input-set vector $`q=\mathsf C_ne_v`$ describes a multiset $`X`$ (each input with $`q_T=1`$ taken once) whose moment vector is $`\mathsf C_nq=e_v`$, so $`X`$ has $`D_v`$. The pairing identity of [Three Vectors and Two Conversions](#three-vectors-and-two-conversions), applied to $`f=y^u`$, gives $`M_u(L(X))=\bigoplus_{x\in X}y(x)^u=a_v=1`$. By soundness, $`L(X)`$ has the property whose labels are the ends of the trails from $`v`$, so the nonzero moment $`M_u`$ forces one of those ends to satisfy $`k'\preccurlyeq u`$. $`\square`$

A trail need not end at $`u`$ itself. For $`y=(x_0,\;x_0\oplus x_1)`$ and $`u=11`$, the expansion $`x_0(x_0\oplus x_1)=x_0\oplus x_0x_1`$ contains the mask $`10`$, but the bit-based copy and XOR rules send $`10`$ only to $`10`$ and $`01`$, both below $`11`$.

For a forward computation $`y=L(x)`$ the question is which input masks can contribute to an output mask, so the expansion is the pullback of output monomials through $`L`$.

### AND and multiplication

At the monomial level, multiplying $`x^S`$ and $`x^T`$ gives $`x^{S\cup T}`$ because Boolean variables are idempotent. Thus an AND combines masks by set union:

```math
 x^Sx^T=x^{S\cup T}.
```

On the bit masks $`s`$ and $`t`$ of $`S`$ and $`T`$, the union is the bitwise OR $`s\mathbin{\mathrm{OR}}t`$.

### Nonlinear components and S-boxes

For a nonlinear component, derive the transition relation from its coordinate ANFs or from a precomputed local table. For every output mask, expand the selected output monomial in the input variables and retain the input masks that occur. A division-property implementation may then prune transitions using symmetry, word bounds, or known impossible cases, provided the pruning is sound.

This local rule is the part that depends most strongly on the chosen division-property type. A bit-based rule may distinguish every input mask; a word-based rule merges many such transitions.

## What the Transform Does Not Replace

The Boolean-lattice transforms explain how to change coordinates between input-set parities, monomial moments, ANF coefficients, and truth-table values. They do not replace component propagation rules. In particular:

- A zeta transform does not determine the nonlinear behaviour of an S-box.
- A complemented mask is not automatically the same cryptanalytic statement as the original mask; it is a statement in a different presence/absence convention.
- Support propagation is an upper bound whenever different exact coefficients can cancel.
- A word-based property has its own label set and order, vectors of per-word Hamming weights compared coordinatewise, as described in [History and Motivation](#history-and-motivation).

The practical rule is to state three things whenever a division property is used: the label space, the partial order, and the direction in which a transition is being propagated.

## References

- Yosuke Todo, “Structural Evaluation by Generalized Integral Property,” EUROCRYPT 2015 ([Todo 2015](../Bibliography.md#todo2015)).
- Yosuke Todo and Masakatu Morii, “Bit-Based Division Property and Application to Simon Family,” FSE 2016 ([Todo and Morii 2016](../Bibliography.md#todomorii2016)).
- [Algebraic Normal Form](Algebraic%20Normal%20Form.md) for the exact coefficient-to-value transform.
- [Möbius Inversion on the Bit-Subset Lattice](Moebius%20Inversion%20on%20the%20Bit-Subset%20Lattice.md) for the poset proof of the zeta/Möbius identities.
- [Dihedral Symmetries of the Boolean Transform](Dihedral%20Symmetries%20of%20the%20Boolean%20Transform.md) for the six compositions generated by zeta transformation and complementation.
