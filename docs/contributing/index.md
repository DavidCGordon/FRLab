# Contributing

**Status:** in use since 0.1.0. The release tooling in `.github/` implements
these pages.

These pages say how a change becomes a release: what you do, in what order,
and what happens automatically. This page gives the principles and the
branches, and links to a page for each task, each part of the automation, and
the edge cases. If a question is not answered here, treat that as a gap in
these pages and raise it.

## Principles

1. **Every change goes through a pull request.** Nobody pushes commits directly
   to `dev`, a test branch, or `main`. You merge each PR yourself once its
   checks pass. The exceptions are PRs that CD opens and nobody has to decide
   on: PRs from `main` without a conflict, and repairs. Those merge themselves.
2. **There are three kinds of long-lived branch, the mainlines.** `dev` holds
   ongoing work. `test/M.m.0` holds a release being prepared; at most one is
   staged at a time, and once its release ships it stays as it was released.
   `main` holds releases.
3. **Squash into a mainline; merge commit between mainlines.** A side branch is
   squashed into the mainline it was made from. A PR that brings one
   mainline's work into another is merged with a merge commit, and so are
   `sync/` and `repair/` branches, which carry that work. The check
   `merge-policy`, shown just above the merge button, names the button. Either
   way the commit is the PR's title and number, `Title (#N)`, and nothing
   else: the description stays on the PR.
4. **A release starts from `dev`.** You create the test branch at `dev`'s tip.
   Later work from `dev` joins it only through a PR that says why.
5. **What reaches `main` comes back.** After a release or a hotfix, CD opens a
   PR from `main` into `dev`, or into the staged release. Without a conflict it
   merges itself.
6. **A conflict between mainlines is resolved on a `sync/` branch**, made from
   the destination, that merges the source.
7. **Automation checks and reacts.** Four workflows, and nothing else. CI
   checks every PR. CD reacts to every push to a mainline: it repairs, tags,
   opens PRs, and deletes merged side branches; it never pushes commits to
   `dev`, a test branch, or `main`. Publish turns each release tag into a
   GitHub Release and a release on PyPI. Candidates are never published.
   Benchmark times every release and candidate, beside the others, and
   publishes nothing.

## The branches

| Branch | What it is | Created by | Accepts PRs from |
|---|---|---|---|
| `dev` | Ongoing work. | exists permanently | `feature/`, `bugfix/`, `chore/`; `main`; `sync/…-to-dev`; `repair/` |
| `test/M.m.0` | The release `M.m.0`. At most one is staged; once released, it stays as it was released. | you, at `dev`'s tip | while staged: `testfix/`, `chore/`; `dev` and `main`; `sync/…-to-M.m.0`; `repair/`. Once released: none |
| `main` | Releases. | exists permanently | `test/M.m.0`, `hotfix/M.m.p`, `repair/` |
| `feature/<name>`, `bugfix/<name>`, `chore/<name>` | A change for `dev`. | you, from `dev` | — |
| `testfix/<name>`, `chore/<name>` | A change for the staged release. | you, from `test/M.m.0` | — |
| `hotfix/M.m.p` | An urgent fix for `main`. `p` is 1 or more. | you, from `main` | — |
| `sync/<source>-to-<destination>` | Resolves a conflict between two mainlines: `sync/main-to-dev`, `sync/main-to-0.4.0`, `sync/dev-to-0.4.0`. | you, from the destination | — |
| `repair/<number>` | Records what PR `#number`'s mistaken squash left out. | CD | — |

`dev`, the test branches, and `main` are the **mainlines**. The others are
**side branches**: each starts from a mainline and goes back into the same
mainline. A branch with any other name cannot be created.

In a `sync/` branch's name, a test branch is written as its version, so
`sync/dev-to-0.4.0` goes into `test/0.4.0`.

## Common tasks

Commands assume a local clone whose remote is `origin`. Steps marked
**(CD)** happen without you.

Every branch is created the same way: `git switch -c <branch> --no-track
origin/<start>`, then `git push -u origin <branch>` the first time it is
pushed. `--no-track` keeps the new branch from tracking the one it started
from, which a plain `git push` would refuse to push to under another name;
`-u` makes it track its own branch on GitHub from then on.

<!-- toctree -->
- [Make a change](Making%20a%20Change.md): a feature, fix or chore for `dev`,
  and how to title and describe its PR.
- [Release a version](Releasing.md): stage a release from `dev`, write its
  notes, try its candidates and ship it; how versions, notes and tags work.
- [Ship a hotfix](Hotfixes.md): an urgent fix for `main`.
- [Syncing and conflicts](Syncing%20and%20Conflicts.md): the PRs CD opens from
  `main`, resolving a conflict between mainlines, and which merge button to
  use.

## Reference

<!-- toctree -->
- [CI: checks on every PR](CI%20Checks.md): what `branch-policy` checks, and
  the code checks.
- [CD and publishing](CD%20and%20Publishing.md): what happens on a push, how a
  release tag is published, and the documentation site.
- [Benchmarks](Benchmarks.md): what the Benchmark workflow measures for
  each release and candidate, where its results go, and how to compare them.
- [Workflow security](Workflow%20Security.md): why a PR from a fork cannot
  reach the workflows' secrets.
- [Repository setup](Repository%20Setup.md): settings, rulesets, the GitHub
  App, PyPI and Read the Docs, done once.
- [Problems and questions](Problems%20and%20Questions.md): what to do when
  something goes wrong, and answers to common questions.
- [Why the rules are what they are](Rationale.md): the reason for each rule.
- [Writing standards](Writing%20Standards.md): how mathematical prose in the
  docs and docstrings is written and reviewed.
- [Theory map](Theory_Map.md): the documents to read before editing each
  module.
