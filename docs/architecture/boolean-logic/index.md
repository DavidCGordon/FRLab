# Boolean logic

How `BooleanFunction` DAGs are walked, turned into code, optimized and encoded
for a SAT solver, and how polynomials in ANF are held for algebraic attacks.

<!-- toctree -->
- [BooleanFunction Traversal and Code Generation](BooleanFunction%20Traversal%20and%20Code%20Generation.md):
  the postorder walk, the hooks each node class provides, the code generation
  driver, and copying.
- [Logic Optimization](Logic%20Optimization.md): rewriting a list of
  `BooleanFunction`s as one DAG that computes the same outputs in fewer
  two-input operations.
- [SAT Encoding](SAT%20Encoding.md): the Tseytin encoding into CNF, the
  invariant it rests on, and fusion nodes.
- [Graded ANF](Graded%20ANF.md): how `BooleanANF` holds polynomials as
  bitsets (a frozenset when small, graded arrays with numba kernels when
  large), how large products run on threads, how ANFs pass into `numba.njit`
  functions, and the Gröbner store built on the arrays.
