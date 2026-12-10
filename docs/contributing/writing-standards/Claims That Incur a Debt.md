# Claims That Incur a Debt

These are heuristics for **locating** passages that need scrutiny. They are neither exhaustive nor decisive. A passage matching one of these patterns is not automatically wrong; it is a passage where the reviewer should ask whether [the debt](../Writing%20Standards.md#the-core-test) has been discharged. A passage matching none of them can still be vacuous.

The response to a flagged passage is one of three things:

1. **Discharge it** — add the missing correspondence, definition, or computation.
2. **Weaken it** — replace the strong claim with the weaker one that is actually supported.
3. **Delete it** — if the sentence carries no content once the unsupported part is removed.

Rewriting the sentence to sound more hedged is not one of the options. "Arguably the natural analogue" is the same debt with a disclaimer attached.

## Unjustified analogy

**Pattern:** "$`X`$ is the $`Y`$ analogue of $`Z`$," "$`X`$ is the $`Y`$-theoretic version of $`Z`$," "$`X`$ plays the role of $`Z`$" — without stating the correspondence.

**Why it misleads:** Analogy in mathematics ranges from "there is a functor" to "these two formulas have a similar shape." Naming an analogy without specifying which end of that range it occupies invites the reader to assume the strong reading.

**To discharge:** Name the map. Say what corresponds to what and what is preserved. If the honest answer is "the formulas look similar," say that instead — a noted resemblance is a legitimate observation when labeled as one.

> **Needs work** — [Division Property](../../theory/boolean-functions/Division%20Property.md):
>
> "This is the division-property analogue of the binomial/Möbius duality. The upward transform is not a new ad hoc operation: it is the same Boolean-lattice zeta transform viewed from the dual direction."
>
> "Viewed from the dual direction" is carrying the entire claim without defining what the dual direction is. The content exists — the next section gives $`\mathsf{C}_m = J_m \mathsf{B}_m J_m`$, which is exactly the precise statement — but it is asserted before it is shown, so at the point of reading the sentence is an appeal, not an argument. The fix is to state the conjugation identity here, or to defer the claim to the section that proves it.

## Name-drop as explanation

**Pattern:** "by Möbius inversion," "this is just the ANF," "by duality," "standard," "well-known" — invoking a name in place of the step.

**Why it misleads:** The name is a pointer to a result the reader may not have. Even a reader who knows the result may not see which instance is being applied.

**To discharge:** Name the result *and* show the step it licenses. Two extra sentences usually suffice.

## Unstated morphism

**Pattern:** "$`X`$ is the same as $`Y`$," "$`X`$ *is* $`Y`$," "these coincide" — without saying under what identification.

**Why it misleads:** Two objects can be equal, isomorphic, equal after a choice of basis, or merely in bijection. These are different claims with different consequences.

**To discharge:** State the identification. "Equal as matrices," "isomorphic as $`\mathbb{F}_2`$-vector spaces via the map $`\ldots`$," "in bijection but not canonically."

This matters acutely in this codebase, where primal/dual polynomial conventions and matrix orientation are exactly the places where a sloppy "is the same as" produces a real bug. See [Polynomial Conventions](../../theory/conventions/Polynomial%20Conventions.md) and [Matrix Indexing](../../theory/conventions/Matrix%20Indexing.md).

## Profundity adjectives

**Pattern:** *deep*, *elegant*, *beautiful*, *powerful*, *profound*, *remarkable*, *fundamental*, *rich*, *striking* — used to characterize a result.

**Why it misleads:** These words report the author's feeling about a result rather than its content. They tell the reader that something impressive happened without saying what.

**To discharge:** Replace with the specific property that prompted the adjective. "Deep" usually means "the proof is not obvious" or "it connects two areas that look unrelated" — say which. "Powerful" usually means "it applies in more cases than you would expect" — say which cases.

Note that *fundamental* has legitimate technical uses (fundamental theorem, fundamental domain, fundamental group). The heuristic targets the adjectival, evaluative use.

## Connection without mechanism

**Pattern:** "this connects to $`X`$," "this relates to $`X`$," "this is reminiscent of $`X`$," "there is a deep connection between $`X`$ and $`Y`$."

**Why it misleads:** "Connects" spans everything from "is a special case of" to "both involve triangles." Without the mechanism, the reader cannot use the connection for anything.

**To discharge:** State what structure is shared, what map realizes the connection, and what the connection buys you. If the answer to the last question is "nothing yet, but it is suggestive," label it as an open observation rather than a result.

## Hedge covering a gap

**Pattern:** *clearly*, *obviously*, *it turns out that*, *one can show*, *it is easy to see*, *of course*, *simply*.

**Why it misleads:** These sometimes mark a genuinely routine step. More often they mark the exact place where the author did not want to write out the argument. The reader cannot distinguish the two cases, and a reader who does not find it obvious is left doubting themselves rather than the text.

**To discharge:** Either write the step out, or say why it is routine ("this follows by the same induction as above"). If the step is genuinely long, state that and point to where it is done.

## Unspecified "the usual" / "the standard"

**Pattern:** "the usual loss of precision," "the standard argument," "with the obvious modifications."

**Why it misleads:** It presumes shared context the reader does not have, and it is unfalsifiable — the reader cannot check a claim whose content is "whatever you were already thinking."

**To discharge:** Say which loss, which argument, which modifications.

> **Needs work** — [Division Property](../../theory/boolean-functions/Division%20Property.md):
>
> "At the division-property level they become corresponding transformations of the label set, with the usual loss of precision caused by forgetting coefficients."
>
> Two debts, and they are of different kinds — worth separating, because they call for different fixes.
>
> "The usual loss of precision" is a **sequencing** problem, not an unsupported claim. The content appears later in the same document: §Propagation Rules says propagation "keeps every output label that could arise and usually discards coefficient cancellations," and §What the Transform Does Not Replace says "support propagation is an upper bound whenever different exact coefficients can cancel." The reader who finishes the document has been told. The reader at this sentence has not. A forward pointer or a single clause in place discharges it — no new content is needed.
>
> "Corresponding transformations" is the harder debt: which transformations $`\mathsf{A}_m`$ and $`\mathsf{D}_m`$ induce on the label set is not stated here or anywhere else in the document. That one needs content.
>
> The discipline this example teaches: check whether a debt is discharged *elsewhere* before deciding it is unsupported. The two diagnoses lead to different work, and reporting the first as the second wastes the author's time.

## Rhetorical "naturally" / "canonically"

**Pattern:** "$`X`$ is naturally a $`Y`$," "the canonical choice is $`\ldots`$," "this is the natural way to $`\ldots`$."

**Why it misleads:** *Natural* and *canonical* have precise technical meanings (independent of arbitrary choices; natural in the category-theoretic sense). Used loosely they mean "this is the choice I made," which is fine to say directly but should not be dressed as a theorem.

**To discharge:** This is the pattern where **the word is often correct and the fix is not to remove it**. If there genuinely is one obvious construction, keep the word and *write the construction down*. If the construction depends on a choice, name the choice and say why it was made.

> **Needs work** — [Division Property](../../theory/boolean-functions/Division%20Property.md):
>
> "This definition explains why the division property is naturally a poset theory."
>
> This is a small debt, and the example is worth studying for how small. Most of the supporting content is already adjacent: the same sentence's continuation names the order ("not ordered by ordinary integer size but by coordinatewise containment of masks"), and the preceding paragraph supplies monotonicity ("Larger labels are stronger statements because fewer moments are exempt from vanishing"). What remains undischarged is the phrase "a poset theory," which names a category of thing rather than a property of this thing — and "naturally," which asserts inevitability without an argument for it. The fix is to say what the order is *on* (the labels) and drop the appeal, not to add a paragraph.

## Forward reference substituting for definition

**Pattern:** Using a term with a link to another document as the only explanation.

**Why it misleads:** It breaks the reader's flow and, in aggregate, makes documents unreadable in isolation. A reader three links deep has lost the thread of the original argument.

**To discharge:** One-sentence inline definition, then the link for depth. The link is for the reader who wants the full treatment, not for the reader who needs to understand this sentence.

An internal forward reference to a later section of the same document is different and is usually fine, provided it is specific: "we prove this below via the evaluation matrix" tells the reader exactly where to look and that the debt is acknowledged.

## Overloaded significance

**Pattern:** "this reveals that," "this shows the true nature of," "at a deeper level," "what is really going on is."

**Why it misleads:** It frames a restatement as a discovery. Frequently the sentence that follows is a reformulation, which is useful, but calling it a revelation inflates it.

**To discharge:** Say what kind of statement it is. "Restating this in terms of $`\ldots`$ makes $`\ldots`$ immediate" is honest and equally informative.

## Structure inherited from how the work happened

**Pattern:** Sections ordered by the sequence of questions that produced them rather than by what depends on what. The symptoms look local and unrelated to each other: a bare "above" or "below" pointing the wrong way; a section that opens by re-deriving something so it can stand alone; a late section answering a question the reader formed on the first page; the same object under two names in two sections because they were written at different times.

**Why it misleads:** Each symptom reads as a small editing slip, so each gets fixed where it appears and the cause survives untouched. And the document looks organized — the headings are real and each section is coherent by itself — so a reader who struggles attributes the difficulty to the material.

> **Real instance** — an architecture document in this repository wrote "in the sampling experiment above," where the experiment was sixty lines *below*. A reader sent upward finds a different table measuring a different quantity. The sentence was accurate when it was written, because that section was then the last one; a later section was inserted in front of it and the pointer was never revisited.

**To discharge:** Fix the order, not the pointer. A reference that points the wrong way is evidence about the sequence, not a typo — correcting the word "above" to "below" leaves the document still requiring the reader to hold a forward dependency. Apply the dependency check in [§Order that follows dependency, not discovery](Patterns%20That%20Work.md#order-that-follows-dependency-not-discovery).
