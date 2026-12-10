# Writing Standards

Standards for mathematical prose in this repository — theory docs, architecture docs, docstrings, and inline comments that explain non-obvious mathematics.

The target reader is a strong undergraduate in mathematics: solid linear algebra and abstract algebra, no prior exposure to feedback registers or algebraic cryptanalysis. Writing should be rigorous and complete at that level.

## The Core Test

Every sentence that asserts a mathematical relationship **incurs a debt**. The debt is discharged by stating the relationship precisely enough that the reader could verify it, or reconstruct it, without consulting an outside source.

A sentence that asserts a relationship and does not discharge the debt is worse than no sentence at all: it leaves the reader believing something has been established when nothing has. The reader cannot tell whether the gap is theirs or the author's.

This is the test to apply throughout:

> **If I deleted this sentence, would the reader lose information, or only lose the impression that something was explained?**

If the answer is "only the impression," the sentence must either be expanded until it carries content or removed.

### The debt is about content, not vocabulary

None of what follows is a list of forbidden words. Words like *natural*, *canonical*, *dual*, and *analogous* are legitimate technical vocabulary, and in many places they are the correct word. The problem is never the word — it is using the word **in place of** the content it is supposed to summarize.

"The natural map" is fine when the map is written down nearby. It is a debt when the reader is left to guess which map is meant.

## The Parts

The standards continue in the three parts below, and anyone writing or reviewing prose to these standards, agent or person, must read all three in full, not this page alone.

<!-- toctree -->
- [Patterns That Work](writing-standards/Patterns%20That%20Work.md): Part 1,
  the constructions that discharge a debt, most of them shown in an example from
  this repository's documents.
- [Claims That Incur a Debt](writing-standards/Claims%20That%20Incur%20a%20Debt.md):
  Part 2, the patterns that locate passages whose debt may be undischarged,
  with why each misleads and how to discharge it.
- [Applying These Standards](writing-standards/Applying%20These%20Standards.md):
  Part 3, how authors revise, how the documentation agents divide the work and
  settle contradictions with the code, which prose the standards cover, and the
  markup for math and the language of every code fence.

## Related

- [Notation and Terminology](../theory/conventions/Notation%20and%20Terminology.md) — library-wide vocabulary and coefficient conventions.
- [Polynomial Conventions](../theory/conventions/Polynomial%20Conventions.md) — primal/dual distinctions, where imprecise identification causes real bugs.
- [Matrix Indexing](../theory/conventions/Matrix%20Indexing.md) — orientation conventions, likewise.
- [Algebraic Normal Form](../theory/boolean-functions/Algebraic%20Normal%20Form.md) — the reference example for the patterns in Part 1.
