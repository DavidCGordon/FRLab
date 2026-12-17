# Compilation

The compiler for Boolean feedback functions, `FRLab.Compilation`
(`src/FRLab/Compilation/`), designed for 0.2.0 and partly built: its goal, the
decisions made, the measurements behind them, the package and interfaces, and,
in each part, what is implemented, what was built differently from the
design, and what is still planned.

<!-- toctree -->
- [Compilation Design](Compilation%20Design.md): the goal, the decisions, the
  order of work with the status of each step, and the risks, followed by its
  parts: the state layouts, the
  measurements, the strategies for each register family and the identities
  they rest on, the architecture, the interface changes, user code in numba,
  and the alternatives considered.
