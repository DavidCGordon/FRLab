# Root Counting

How the root expressions and monomial profiles of a CMPR are computed.

<!-- toctree -->
- [Mesh Optimization](Mesh%20Optimization.md): the algorithm `CMPR.root_expressions()`
  and `CMPR.monomial_profiles()` use when each block's chaining function reads
  only the block before it, which enumerates the terms of the nested expansion
  as weight vectors over the blocks.
