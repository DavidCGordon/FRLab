# 2-adic Sequences

A bit stream $`s_0, s_1, s_2, \ldots`$ can be read as the power series
$`\sum s_i x^i`$ over $`\mathbb{F}_2`$, or as the 2-adic integer $`\sum s_i 2^i`$, the
same sum with carries. An LFSR's output, read the first way, is a fraction of
polynomials; an FCSR's output, read the second way, is a fraction of integers
$`p/q`$ with $`q`$ odd. For example the stream $`1, 0, 1, 0, \ldots`$ is
$`1/(1 + x^2)`$ in the first reading and $`1 + 4 + 16 + \cdots = -1/3`$ in the
second.

These pages work out the second reading. They start by setting the two rings
side by side, then show how an FCSR reads off the bits of $`p/q`$ one at a time
and why every eventually periodic stream is such a fraction. With that in hand
they measure the size of a fraction, the quantity FCSR synthesis compares, and
count how many observed bits determine the smallest one; find the fractions whose streams
have no transient; and finally place the LFSR and the FCSR inside one family of
registers. They assume modular arithmetic and no prior knowledge of registers.

For how an FCSR is built — the carry cells, the taps, the encoding of a fraction
as a register state — see
[FCSR Implementation](../../architecture/registers/FCSR%20Implementation.md).

<!-- toctree -->
- [Two Rings of Sequences](Two%20Rings%20of%20Sequences.md):
  $`\mathbb{F}_2[x]`$ and $`\mathbb{Z}`$, the fractions registers generate, the
  infinite strings, and a third column reading the same strings as binary
  fractions.
- [Expansions and Rationality](Expansions%20and%20Rationality.md):
  the 2-adic integers, the map $`\sigma`$ on numerators that is one FCSR clock,
  and the proof that a stream is eventually periodic exactly when it is the
  expansion of a fraction with odd denominator.
- [Two Measures of Size](Two%20Measures%20of%20Size.md):
  2-adic complexity as a cell count, the fraction size $`\Phi`$ that synthesis
  compares, which fraction minimizes each, and how many observed bits pin it.
- [Purely Periodic Sequences](Purely%20Periodic%20Sequences.md):
  the fractions with no transient, the numerators $`-q, \ldots, 0`$ that
  $`\sigma`$ permutes, the lengths of its cycles, and how other numerators fall
  in.
- [Algebraic Feedback Shift Registers](Algebraic%20Feedback%20Shift%20Registers.md):
  the construction of Klapper and Xu that has the LFSR and the FCSR as two
  cases, and which of the earlier results hold for all of it.

## Source

| | |
|---|---|
| `Tools/RegisterSynthesis/fcsrSynthesis.py` | `BM_FCSR`, `FCSR_size` |
| `FeedbackFunctions/FCSR.py` | `state_from_frac` |

## References

- [Klapper and Goresky 1993](../Bibliography.md#klappergoresky1993), "2-Adic
  Shift Registers": the primary reference for the synthesis algorithm that
  `BM_FCSR` follows.
- [Klapper and Goresky 1997](../Bibliography.md#klappergoresky1997): an extended
  treatment of FCSRs, from which some modifications to the synthesis algorithm in
  `fcsrSynthesis.py` are taken.
- [Arnault, Berger and Minier 2005](../Bibliography.md#arnaultbergerminier2005):
  the corrected `D()` helper that `fcsrSynthesis.py` uses in place of the
  published version.
- [Hu and Sha 2019](../Bibliography.md#husha2019): bounds on the 2-adic
  complexity of T-function output sequences, cited in `fcsrSynthesis.py` as a
  point of comparison.
  [Two Measures of Size](Two%20Measures%20of%20Size.md)
  explains why such a comparison has to state which scale each side is measured
  on.
- [Li 2024](../Bibliography.md#li2024): a survey whose definition of 2-adic
  complexity is quoted in
  [Two Measures of Size](Two%20Measures%20of%20Size.md).
- [Klapper and Xu 1999](../Bibliography.md#klapperxu1999): the paper that
  introduced algebraic feedback shift registers.
- [Goresky and Klapper 2012](../Bibliography.md#goreskyklapper2012): the book
  treatment of LFSRs, FCSRs and AFSRs; chapter 5 for AFSRs, chapter 17 for their
  synthesis.
