# FRLab — Feedback Register Lab

FRLab is a Python research library for simulating and cryptanalyzing feedback
registers: LFSRs (Fibonacci and Galois), NLFSRs, FCSRs, Mersenne product
registers (MPRs), and composite MPRs (CMPRs) built by chaining MPRs together
with nonlinear feedback.

It provides register simulation (compiled to machine code through LLVM, or in
plain Python; one state or a batch of them; usable inside `numba.njit` code),
Boolean function algebra with code generation, period and linear-complexity
analysis, register synthesis from sequences, and algebraic and cube attacks.

## Setup

FRLab needs Python 3.12 or later. Install it from PyPI:

```bash
pip install frlab
```

The package installs as `FRLab`:

```python
import FRLab
```

To work on FRLab itself, install it from a clone of
[the repository](https://github.com/DavidCGordon/FRLab):

```bash
pip install -e .            # the library
pip install -e ".[dev]"     # plus pytest
pytest                      # run the test suite
```

## Documentation

- [Getting Started](https://github.com/DavidCGordon/FRLab/blob/main/docs/getting-started/index.md): a tutorial series that builds each part of the library by hand and then with FRLab.
- [`docs/`](https://github.com/DavidCGordon/FRLab/tree/main/docs): the theory, architecture and conventions behind the code, indexed by [`docs/contributing/Theory_Map.md`](https://github.com/DavidCGordon/FRLab/blob/main/docs/contributing/Theory_Map.md).
- [Contributing](https://github.com/DavidCGordon/FRLab/blob/main/docs/contributing/index.md): the branch and release policy.
- [Changelog](https://github.com/DavidCGordon/FRLab/releases): the release notes of every version.
- [`CLAUDE.md`](https://github.com/DavidCGordon/FRLab/blob/main/CLAUDE.md): contributor conventions.

To browse the docs and an API reference generated from the docstrings as a site,
from a clone:

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html     # then open docs/_build/html/index.html
```

## License

MIT. See [`LICENSE.md`](https://github.com/DavidCGordon/FRLab/blob/main/LICENSE.md).
