# Root Counting

How the root expressions and monomial profiles of a CMPR are computed.

<!-- toctree -->
- [Mesh Optimization](Mesh%20Optimization.md): the algorithm `CMPR.root_expressions()`
  and `CMPR.monomial_profiles()` use when each block's chaining function reads
  only the block before it, which enumerates the terms of the nested expansion
  as weight vectors over the blocks.
- [Weight Tables](Weight%20Tables.md): how `MonomialProfile` and
  `RootExpression` hold their terms, one array each in one form, the kernels
  that add and multiply them, and their use inside `numba.njit` functions.
