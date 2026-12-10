# Patterns That Work

These are the constructions to reach for. They are what discharging [the debt](../Writing%20Standards.md#the-core-test) looks like in practice.

## Definition before use, in place

Give a self-contained definition at the point of first use, even when another document covers it in more depth. A one-sentence definition plus a link is better than a link alone, and much better than neither.

> **Good** — [Algebraic Normal Form](../../theory/boolean-functions/Algebraic%20Normal%20Form.md):
>
> "A **Boolean function** on $`m`$ variables is a function $`f: \mathbb{F}_2^m \to \mathbb{F}_2`$ — it takes $`m`$ binary inputs and returns a binary output."

The definition is complete, sits where it is needed, and does not require the reader to leave the page.

## Order that follows dependency, not discovery

A document is read once, linearly, by someone who does not yet know what is coming. Its sections should appear in the order its objects become definable — each one using only what precedes it.

The order in which material was worked out is almost never that order. Investigation jumps to whichever question is live, doubles back when an answer changes an earlier assumption, and appends the hard case last. A document that keeps that shape still looks organized: it has headings, and each section is coherent read on its own. That is what makes the problem hard to see from inside — the reader who struggles blames the material rather than the sequence.

The check is mechanical. For each section, list what a reader must already hold to follow it: definitions, notation, prior results. If anything on that list is introduced later in the document, either move it earlier or discharge it in place with a one-sentence definition. Repeat until every list is satisfied by what precedes it.

Where the order of discovery genuinely is the subject — a document about how a result was found — say so at the top and give the dependencies separately. A reader can follow a narrative order they have been warned about. They cannot follow one they are expected to infer.

## The same object keeps the same name

A reader moving between documents should not have to deduce that two names denote one thing. Fix the name in [Notation and Terminology](../../theory/conventions/Notation%20and%20Terminology.md) and use it everywhere; where a document needs a local abbreviation, define it against the canonical name rather than alongside it.

Where two names genuinely coexist in the literature, say so once at first use and then pick one for the rest of the document. Alternating between them silently is the same failure as a bare forward reference: it asks the reader to carry a correspondence the author has not written down.

## Multiple equivalent definitions, with the equivalence shown

When a concept has several standard characterizations, giving more than one is valuable — different definitions make different properties obvious. This is encouraged, with one requirement: **state that they are equivalent and show why**, or point to where the equivalence is proved.

The ANF doc does this well. It defines the ANF three ways:

1. As a multilinear polynomial: $`f = \bigoplus_S a_S \prod_{b \in S} x_b`$
2. In the binomial basis: $`f(n) = \bigoplus_i a_i \binom{n}{i} \bmod 2`$
3. As a matrix identity: $`\mathbf{f} = T\mathbf{a}`$ with $`T_{n,i} = \binom{n}{i} \bmod 2`$

The equivalences are not asserted — they are derived. Definition 1 becomes definition 2 through Lucas' theorem, with the bit-subset condition $`i \preccurlyeq n`$ shown to be the same condition in both. Definition 2 becomes definition 3 by observing that evaluating at every input is a matrix-vector product.

The payoff is concrete: the polynomial form makes the algebraic degree obvious, the binomial form connects to Lucas and decimation identities, and the matrix form makes the self-inverse property a one-line computation. Each definition earns its place by making something easy that the others make hard.

An equivalence stated but not shown is a debt like any other. "These are equivalent" needs either a proof, a computation, or a pointer to the specific section that proves it.

## Analogies that name the correspondence

An analogy is legitimate when it comes with the map. State what corresponds to what, and what property is preserved.

> **Good** — [Algebraic Normal Form](../../theory/boolean-functions/Algebraic%20Normal%20Form.md):
>
> "This is the Boolean analog of the FFT butterfly: each Kronecker factor contributes one round of pairwise operations, and the rounds compose to apply the full matrix."

The correspondence is spelled out in the same sentence — Kronecker factor ↔ round of pairwise operations. The reader can check it.

Compare a version that would incur a debt: *"This is the Boolean analog of the FFT."* True, but it teaches nothing. Which structure corresponds to which? Is it the divide-and-conquer, the butterfly, the $`O(n \log n)`$ bound, or the group-theoretic character sum? The reader has no way to know.

## Constructions written down, not just named

When a construction is claimed to be natural, canonical, obvious, or unique, **exhibit it**. The claim of canonicity is often the interesting part, and it is exactly what a reader cannot reconstruct alone.

> **Good** — [Algebraic Normal Form](../../theory/boolean-functions/Algebraic%20Normal%20Form.md) opens by calling the ANF "the canonical way to represent a Boolean function as a polynomial over $`\mathbb{F}_2`$" — then proves the uniqueness claim: $`2^m`$ monomials give $`2^{2^m}`$ candidate polynomials, matching the count of Boolean functions, so uniqueness follows from linear independence, which the triangular evaluation matrix establishes.

The word "canonical" is used correctly here because the document goes on to say in what sense — unique representation — and proves it. If a claim of canonicity cannot be cashed out this way, it should be softened to a description of the specific choice being made and why it was made.

## Mechanisms, not appeals to authority

Favor explicit computation over "by [named theorem]." Naming the theorem is useful as a signpost, but the step must also be shown.

> **Good** — [Algebraic Normal Form](../../theory/boolean-functions/Algebraic%20Normal%20Form.md) invokes Lucas' theorem *and* shows the consequence:
>
> "Each factor $`\binom{n_b}{i_b}`$ is 0 only when $`i_b = 1`$ and $`n_b = 0`$. So $`\binom{n}{i} \equiv 1 \pmod{2}`$ exactly when $`i \preccurlyeq n`$."

The theorem is named, then the specific instance is worked out. The reader who has never seen Lucas' theorem can still follow the argument.

## Contrasts that locate the boundary

Stating what a result does *not* say is often as valuable as stating what it does. Contrasts prevent overreach.

> **Good** — [Algebraic Normal Form](../../theory/boolean-functions/Algebraic%20Normal%20Form.md):
>
> "Over $`\mathbb{Z}`$, the Möbius inverse of Pascal's triangle has alternating signs; over $`\mathbb{F}_2`$, those signs collapse and the matrix is its own inverse."

This tells the reader precisely which hypothesis the self-inverse property depends on. A reader who later works over $`\mathbb{Z}`$ knows immediately that the property fails.

The "What the Transform Does Not Replace" section of [Division Property](../../theory/boolean-functions/Division%20Property.md) is a good example at section scale — it enumerates what the zeta transforms do not give you, preventing the reader from over-applying them.

## Worked examples with real numbers

A small concrete instance, computed all the way through, catches misunderstandings that prose cannot. The ANF doc's $`m = 2`$ butterfly example — starting from $`\mathbf{f} = (0,1,0,0)`$ and running both passes to reach $`\mathbf{a} = (0,1,0,1)`$ — lets the reader verify their understanding of the algorithm against a known answer.

Prefer examples small enough to check by hand.
