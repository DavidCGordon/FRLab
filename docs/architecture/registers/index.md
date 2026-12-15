# Registers

How registers are evaluated, how some register families are laid out, and how
a register is synthesized from a sequence.

<!-- toctree -->
- [Compiled Evaluation](Compiled%20Evaluation.md): how a `FeedbackFunction`
  becomes machine code, how `FeedbackRegister` clocks with it, and what each
  path costs.
- [FCSR Implementation](FCSR%20Implementation.md): how `FCSR` realizes a
  fraction as a shift register: the cell layout, the taps, and the
  correspondence between states and fractions, and how `BM_FCSR` carries its
  discrepancy from term to term.
- [T-Functions](TFunctions.md): `TFunction`, the feedback function for
  triangular state-update maps.
- [Bijective Register Synthesis](Bijective%20Register%20Synthesis.md): the
  `bijective=True` option of the synthesis routines, which returns only
  registers whose update map is a bijection; how each fit is computed; and
  the joint relation of several sequences fitted together.
