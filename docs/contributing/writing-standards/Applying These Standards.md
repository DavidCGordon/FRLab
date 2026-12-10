# Applying These Standards

## For authors

Write the mathematics first and the framing second. Most debts are incurred in summary sentences written to introduce or conclude a section — the technical body is usually fine. When revising, read only the topic sentences and the closing sentences of each section, and apply [the core test](../Writing%20Standards.md#the-core-test) to each one.

That pass catches debts within a sentence. It will not catch a document whose *order* is wrong, because every sentence in such a document can be locally sound. Make a second pass for that one, and make it last, once the content has stopped moving: read the section headings alone, in order, and ask what the reader knows by the time each one begins. This is the pass that is easiest to skip and hardest to do on your own draft, because the author already holds the whole dependency graph and cannot un-know it. A document assembled over many sittings has almost certainly drifted toward the order it was written in rather than the order it should be read in.

## The agents

Five agents share this work, split so that **the agent that writes is never the agent that judges**.

- **[technical-writer](../../../.claude/agents/technical-writer.md)** — the only generative agent. Authors documents, applies guard reports, and self-reviews its own drafts against these standards before handing them back.
- **[docs-theory-guard](../../../.claude/agents/docs-theory-guard.md)** — read-only. Reviews prose: flags passages by the [Part 2](Claims%20That%20Incur%20a%20Debt.md) heuristics, adjudicates whether the claim is true, locates where missing content already exists, and prescribes the fix. Never rewrites.
- **[code-theory-guard](../../../.claude/agents/code-theory-guard.md)** — read-only. Reviews code against the theory docs.
- **[docs-steward](../../../.claude/agents/docs-steward.md)** — structure, and **arbiter** when a doc and its implementation contradict each other.
- **[experimenter](../../../.claude/agents/experimenter.md)** — runs probe scripts when a claim needs computation to settle it. The guards do not run code; they name this agent instead.

```text
technical-writer  ⇄  docs-theory-guard  →  author
   composes            diagnoses             decides
   self-reviews        adjudicates truth
                       sources content
```

The loop runs until the guard has no HIGH flags left or the remainder needs you.

## When a doc contradicts the code

Neither guard decides this. Each has a systematic pull toward the artifact it is responsible for — the code guard toward "the doc is stale," the docs guard toward "the code has a bug" — and neither can see its own bias.

`docs-steward` arbitrates, and is impartial precisely because it does not reason about the mathematics: it has no position to defend. It states the contradiction as two incompatible propositions, gathers historical evidence (`git log`/`blame`, tests, commit intent), then dispatches both guards independently on a neutrally framed question — neither one told which artifact is suspect, neither shown the other's answer. The result classifies as:

- both guards say the code is right → documentation defect → `technical-writer`
- both say the doc is right → implementation bug → you
- they disagree → escalated with both arguments intact; a real finding, not a failed arbitration
- both coherent, describing different things → an **intent** question → always you

It never breaks a tie itself. Which side is wrong is frequently undecidable from the artifacts alone, and no agent guesses what was intended.

## The guard's diagnosis

Each flag carries four judgments, which together tell the writer exactly what to do:

1. **Failure mode** — which [Part 2](Claims%20That%20Incur%20a%20Debt.md) pattern.
2. **Verdict** — TRUE (prose fails to establish a true claim), FALSE (the claim is wrong — the most dangerous case, since precision makes it credible), OVERSTATED, or UNDETERMINED.
3. **Sourcing** — SOURCED (found, cited), DERIVED (proved, every step shown), STANDARD (named result, applied), or UNSOURCED (not available anywhere it looked).
4. **Prescription** — EXPAND, WEAKEN, CUT, CORRECT, or **ASK AUTHOR**.

`ASK AUTHOR` is the class that reaches you. It means the claim may well be true but nothing in the repository or the cited literature establishes it.

## The constraint that makes this trustworthy

**No agent may invent mathematics to close a gap.** The guard resolves only by citation or by derivation with every step exhibited — an unexhibited derivation is an assertion, and being the theory agent does not license assertion. The writer composes only from what the guard sourced, and is forbidden from filling in an `ASK AUTHOR` because a plausible completion occurred to it.

This is why the roles are split. A single agent that both writes and judges will rationalize its own gaps; that is the origin of the failure mode these standards exist to prevent.

## What reaches you

Open questions. While a draft is being written and reviewed, the writer may hold
one in the text where it occurs, so that it cannot be mistaken for finished
prose:

```markdown
> **OPEN:** <the precise question> — needs author input.
> <what has been established so far, and where>
```

The published pages are explainers, and none of them carries an open question:
before a page is merged, every marker is answered or the claim it hangs on is
cut. `test/spec_tests/test_docs.py` fails if a page outside `docs/contributing/`
still has one. Open research belongs outside the docs; a page may state an
observation as a conjecture, saying so, and argue from it.

A report weighted toward open questions is a good report if that is the true distribution. Four responses are all legitimate:

- The claim is true and you can supply the justification — the writer states it.
- A weaker version is what you meant — the writer weakens it.
- The claim does not survive a precise statement — cut it.
- The guard's own reasoning is wrong — reject it and say why.

Nothing the agents produce is authoritative. Read proposed text against these standards before accepting it; a fix can discharge one debt while incurring another.

## Scope

These standards apply to mathematical prose: theory docs, architecture docs, docstring theory paragraphs, and inline comments that explain an invariant. They do not apply to parameter descriptions, API listings, changelogs, or ordinary code comments, where terseness is the correct register.

## Markup

The documents are read on GitHub and on the documentation site, and the math
must render on both. Write inline math as $`...`$ and display math as a fenced
block whose language is `math`:

````markdown
The update multiplies by $`x`$ modulo $`P`$:

```math
s_{t+1} = x \cdot s_t \bmod P
```
````

Do not write `$...$` or `$$...$$`. GitHub applies Markdown inside them before
it renders the math, so a `_` in one formula and a `_` in the next become
italics, and `\,` or `\{` lose their backslash. The site's `conf.py` converts
both forms above into the ones it reads.

Give every fenced code block a language: `python`, `bash`, `text` for output or
diagrams, `markdown`, `math`. The site highlights a block with no language as
Python.
