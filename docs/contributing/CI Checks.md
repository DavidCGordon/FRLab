# CI: checks on every PR

Every PR runs the workflow **CI**, in this order:

1. `branch-policy` checks branch names, versions, notes, and `sync/` and
   `repair/` branches. It never runs code from the PR. It also posts
   `merge-policy`.
2. `maintainer approval` runs only for PRs from forks. A maintainer approves it
   before any of the PR's code runs.
3. `pytest` runs, once for each supported Python. Every version finishes and
   reports, even when another has failed.
4. `docs-build`, `package`, and the advisory `type-check and lint` run, only if
   `pytest` passed on every version.
5. `tests-passed` passes when `pytest`, `docs-build`, and `package` all pass.

If `branch-policy` fails, the later checks are skipped. If `pytest` fails,
`docs-build`, `package`, and `type-check and lint` are skipped, and
`tests-passed` fails. A PR can be merged only when `branch-policy` and
`tests-passed` pass.

**What `branch-policy` checks.** It lists every problem at once, in the run
summary.

| PR | Check | If it fails |
|---|---|---|
| any | the source branch's name is allowed for the target ([The branches](index.md#the-branches)) | use an allowed name |
| side branch | it brings only its own commits, none from another mainline. A released test branch does not count: its commits reach `dev` with its release | create the branch from the target, and move your commits onto it |
| into `dev` | it does not add or edit notes of an unreleased version | edit those notes on the test branch |
| into a test branch | its name has the form `test/M.m.0` | delete the branch, and create it with a correct name |
| into `test/M.m.0` | `M.m.0` is higher than the latest release, and has no tag | if `M.m.0` has shipped, open the PR into `dev` instead; otherwise delete the branch, and create it with a new version |
| into `test/M.m.0` | no other release is staged | ship or delete the other one; after a version change, delete the old branch |
| `sync/` PR | its name's destination is the PR's base, and its source is another mainline | rename the branch |
| `sync/` PR | it brings commits of the source that the base lacks | there is nothing to sync; close it |
| `sync/` PR | it brings nothing else: every commit is the source's, or one made on the branch | create the branch from the destination, and merge only the source |
| `sync/` PR | no changed file still holds conflict markers | finish resolving, and push |
| `repair/N` PR | PR #N was squashed into this base, though it needed a merge commit | — (CD made it; report a fault) |
| `repair/N` PR | the branch is one commit that records #N's head without changing files | — (CD made it; report a fault) |
| a test branch into `main` | it contains `main`'s tip, hotfixes included | merge the PR from `main` into the test branch first |
| into `main` | titled `Release M.m.p`, with the branch's version | edit the title |
| into `main` | the version is higher than the latest release, and has no tag | choose a new version |
| into `main` | `docs/changelog/M.m.p.md` exists, and no other unreleased version's notes exist | add the file, or delete the leftover one |
| into `main` | the notes' Highlights are written: the template's `<!-- Summarize this release here. -->` is gone | write them |
| a hotfix into `main` | the version is the next patch of the latest release | rename the branch |
| into `main` | no repair PR into `main` is open | wait for it: it merges itself within minutes. Until then `main` holds a release that is not tagged yet, so the latest release, which a hotfix's version follows, is not settled |

**The PRs a release holds.** On every PR into a test branch, and on a test
branch's release PR, the run summary also lists the `feature/`, `bugfix/` and
`testfix/` PRs that the release holds once the PR merges, and any PR labelled
`breaking`, as release notes: breaking changes first, then features, then
fixes. It is the whole release so far, not only what that PR adds, so it is
what the notes are written and checked from.

GitHub also requires a PR into `main` to be up to date with `main`. For a test
branch, that is the same rule as the row above; `branch-policy` repeats it so
that the failure says what to do. Because of it, a PR into `main` can never
conflict, so nothing ever needs a `sync/` branch into `main`.

A test branch is **staged** while its name has the form `test/M.m.0` and its
version is higher than the latest release and has no tag. At most one may be.
