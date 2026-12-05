# Delta tests

Tests that exist only to see one change through: they check that something the
change removed or replaced is really gone, or that something written before it
still works across it. What the code is meant to do lives in `spec_tests/`.

Each file's docstring starts `Delta:`, says which change it guards, and ends
"Delete this file once the change is on main." Once that change is on `main`,
delete the file (and any fixture only it reads) in a `chore/` PR into `dev`.
Until then CI runs it on every PR, with the spec tests.

Negative tests are not delta tests by default: "X is rejected" or "Y never
happens" is spec when it states the design. See "Spec tests and delta tests"
in `CLAUDE.md` for when to use which, and the check for "on `main`".
