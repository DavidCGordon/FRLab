# Branch and Release Policy

**Status:** in use since 0.1.0. The release tooling in `.github/` implements
this document.

This document says how a change becomes a release: what you do, in what order,
and what happens automatically. The common tasks come first, then reference
material, then edge cases. If a question is not answered here, treat that as a
gap in this document and raise it.

## Contents

- [Principles](#principles)
- [The branches](#the-branches)
- Common tasks
  - [Make a change](#make-a-change)
  - [Release a version](#release-a-version)
  - [Ship a hotfix](#ship-a-hotfix)
  - [PRs from main](#prs-from-main)
  - [Resolve a conflict between mainlines](#resolve-a-conflict-between-mainlines)
- Reference
  - [Which merge button to use](#which-merge-button-to-use)
  - [PR titles, descriptions and templates](#pr-titles-descriptions-and-templates)
  - [CI: checks on every PR](#ci-checks-on-every-pr)
  - [CD: what happens on a push](#cd-what-happens-on-a-push)
  - [Publishing](#publishing)
  - [Versions](#versions)
  - [Release notes](#release-notes)
  - [Tags and candidates](#tags-and-candidates)
  - [Documentation site](#documentation-site)
  - [Workflow security](#workflow-security)
- [Problems and questions](#problems-and-questions)
- [Why the rules are what they are](#why-the-rules-are-what-they-are)
- [Repository setup](#repository-setup)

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
7. **Automation checks and reacts.** Three workflows, and nothing else. CI
   checks every PR. CD reacts to every push to a mainline: it repairs, tags,
   opens PRs, and deletes merged side branches; it never pushes commits to
   `dev`, a test branch, or `main`. Publish turns each release tag into a
   GitHub Release and a release on PyPI. Candidates are never published.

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

### Make a change

1. Create a side branch from `dev`:
   ```
   git fetch origin
   git switch -c feature/my-change --no-track origin/dev
   ```
   Use `bugfix/` for a fix and `chore/` for maintenance.
2. Commit, push (`git push -u origin feature/my-change`), and open a PR into
   `dev`. GitHub suggests `main`, the default
   branch, as the base: change it to `dev`.
3. Title it with what changes for someone using FRLab, such as `Add a SAT
   encoding for majority gates`, and fill in the template (see
   [PR titles, descriptions and templates](#pr-titles-descriptions-and-templates)).
   The title becomes the commit, and the change's line in the release notes.
4. When the checks pass, use **Squash and merge**.
5. **(CD)** Deletes the side branch.

To close an issue when your change is released, write `Fixes #12` in the PR
description. CD closes the issue when the release that contains the change
reaches `main`.

### Release a version

A release goes through six steps. Steps 3 to 5 can repeat and happen in any
order; step 3 is needed only when later work from `dev` must join the release.

#### 1. Start the release

1. Choose the version. It has the form `M.m.0` and is higher than the latest
   release. After `0.3.1`, choose `0.4.0` or `1.0.0`.
2. Create the test branch at `dev`'s tip, and push it as it is:
   ```
   git fetch origin
   git switch -c test/0.4.0 --no-track origin/dev
   git push -u origin test/0.4.0
   ```
   `git push origin origin/dev:refs/heads/test/0.4.0` does the same without
   a local branch. Either way the push creates the branch and makes no commit:
   the release holds everything `dev` has.
3. **(CD)** If `dev` lacks a release that `main` has, because the PR from
   `main` into `dev` has not merged yet, CD opens a PR from `main` into the
   test branch, `Sync release 0.3.1 -> test/0.4.0`, which merges itself (see
   [PRs from main](#prs-from-main)). Otherwise the push merged no PR, and CD
   does nothing.

Nothing checks the branch when you create it. Every PR into it is checked
instead (see [CI: checks on every PR](#ci-checks-on-every-pr)), and fails if:
- its name is not of the form `test/M.m.0`;
- its version, `0.4.0` for `test/0.4.0`, is not higher than the latest
  release, or already has a tag;
- another release is staged.

So a branch that breaks a rule can receive nothing. Delete it, and create it
again correctly.

Start the branch at `dev`'s tip, so that it holds the work you mean to release.
Git does not record where a branch started, so nothing can check it; the
`branch-policy` summary on every PR into the branch lists the PRs it holds, so
you can see what you staged.

#### 2. Start the notes

The branch's name is the release's version: nothing else sets it (see
[Versions](#versions)).

1. Create a side branch from the test branch:
   ```
   git fetch origin
   git switch -c chore/notes-0.4.0 --no-track origin/test/0.4.0
   ```
2. Create `docs/changelog/0.4.0.md` from this template:
   ```
   # 0.4.0

   ## Highlights

   <!-- Summarize this release here. -->

   ## Changes
   ```
3. Delete any other file in `docs/changelog/` whose version has no release tag.
   Such a file is left over from an abandoned release.
4. Push, and open a PR into `test/0.4.0` titled `Start the 0.4.0 release
   notes`. Its `branch-policy` run summary lists the `feature/`, `bugfix/` and
   `testfix/` PRs the release holds, breaking changes first, ready to copy
   under `## Changes`: now, or in step 4.
5. When the checks pass, use **Squash and merge**.
6. **(CD)** Tags the first candidate, `v0.4.0-rc1`.

#### 3. Bring in later work from `dev`

Only when something that reached `dev` after the branch was created must join
this release; otherwise it waits for the next one.

1. Open a PR with base `test/0.4.0` and compare `dev`, from
   `https://github.com/DavidCGordon/FRLab/compare/test/0.4.0...dev?expand=1&template=bring-in.md`.
2. Title it `Bring <what> into 0.4.0`, such as `Bring the CMPR period fix into
   0.4.0`, and say why it cannot wait.
3. When the checks pass, use **Create a merge commit**.
4. **(CD)** Tags the next candidate.
5. Add the new PRs from its `branch-policy` run summary to the notes (step 4).

If GitHub says the PR has conflicts, see
[Resolve a conflict between mainlines](#resolve-a-conflict-between-mainlines).

#### 4. Fix problems and edit the notes

For a fix:

1. Create a side branch from the test branch:
   ```
   git fetch origin
   git switch -c testfix/my-fix --no-track origin/test/0.4.0
   ```
2. Push, and open a PR into `test/0.4.0`. A test fix is a bug fix found
   while the release is staged: title it the same way, and add its line under
   `### Fixes` in `docs/changelog/0.4.0.md` in the same PR.
3. When the checks pass, use **Squash and merge**.
4. **(CD)** Tags the next candidate.

For the notes, do the same with a `chore/` branch, editing
`docs/changelog/0.4.0.md`. The `branch-policy` summary on any PR into the test
branch lists every PR the release holds. Write the highlights, and add, reword,
or remove lines as you like. The file is published as it stands.

Fixes made here reach `dev` when the release does.

#### 5. Try a candidate

Every change to the test branch gets a candidate tag: `v0.4.0-rc1`,
`v0.4.0-rc2`, and so on. Candidates are not published to PyPI; install one by
its tag:
```
pip install "frlab @ git+https://github.com/DavidCGordon/FRLab@v0.4.0-rc2"
```
It reports its version as `0.4.0rc2`.

#### 6. Ship it

1. Open a PR with base `main` and compare `test/0.4.0`, from
   `https://github.com/DavidCGordon/FRLab/compare/main...test/0.4.0?expand=1&template=release.md&title=Release+0.4.0`,
   which titles it `Release 0.4.0` and fills in the release checklist. Its
   `branch-policy` summary lists the PRs the release holds, to check the notes
   against.
2. When the checks pass, use **Create a merge commit**.
3. **(CD)** On the push to `main`:
   - tags the merge commit `v0.4.0`;
   - opens a PR from `main` into `dev` (see [PRs from main](#prs-from-main));
   - closes any PRs still open into `test/0.4.0`. The branch stays, as it was
     released, and takes no more changes.
4. **(Publish)** On the tag `v0.4.0` (see [Publishing](#publishing)):
   - builds the package, which takes its version from the tag;
   - publishes a GitHub Release, `FRLab 0.4.0`, with `docs/changelog/0.4.0.md`
     as its text, less its `# 0.4.0` heading, and the built package attached,
     and closes the issues named by `Fixes #N` in the descriptions of the PRs
     that the release contains;
   - uploads the package to PyPI.

If GitHub says the release PR's branch is out of date, a hotfix reached `main`
after the test branch was created. Merge the PR from `main` into the test
branch first.

### Ship a hotfix

1. Choose the version: the next patch of the latest release. After `0.4.0`, it
   is `0.4.1`.
2. Create the branch from `main`:
   ```
   git fetch origin
   git switch -c hotfix/0.4.1 --no-track origin/main
   ```
   You may push it straight away (`git push -u origin hotfix/0.4.1`), empty
   or not: CD does not run on hotfix branches.
3. Make the fix, and create `docs/changelog/0.4.1.md` with notes for it. The
   branch's name is the version: nothing else sets it.
4. Push, and open a PR into `main`, from
   `https://github.com/DavidCGordon/FRLab/compare/main...hotfix/0.4.1?expand=1&template=hotfix.md&title=Release+0.4.1`,
   which titles it `Release 0.4.1`. Say why it cannot wait for the next
   release. CI checks it like any PR. Nothing is tagged yet.
5. To share the hotfix for testing before it ships, a repository admin may tag
   a candidate by hand, and testers install it by that tag:
   ```
   git tag v0.4.1-rc1 origin/hotfix/0.4.1
   git push origin v0.4.1-rc1
   ```
   Nothing publishes a candidate, and no tag can be moved or deleted once
   pushed. Otherwise, testers install the hotfix by its commit (see
   [Versions](#versions)).
6. When the checks pass, use **Squash and merge**.
7. **(CD)** On the push to `main`:
   - tags the commit `v0.4.1`. GitHub itself closes the issues named by
     `Fixes #N` in the hotfix PR's description, because `main` is the default
     branch;
   - opens a PR from `main` into the staged release if there is one, and
     otherwise into `dev`;
   - deletes `hotfix/0.4.1`.
8. **(Publish)** On the tag `v0.4.1`: builds the package, publishes its GitHub
   Release, and uploads it to PyPI.

A hotfix can ship while a release is staged. The staged release receives the fix
through the PR from `main`, and `dev` receives it when that release ships. If
that release is abandoned instead, see
[How do I abandon the staged release?](#problems-and-questions).

### PRs from main

After a release or a hotfix, CD opens a PR whose head is `main` itself, titled
for the release it brings, `Sync release 0.4.1 -> dev` or
`Sync release 0.4.1 -> test/0.5.0`, and turns on GitHub's auto-merge for it,
with a merge commit whose message is the title and number:
`Sync release 0.4.1 -> dev (#57)`.

- **Without a conflict, it merges itself** once its checks pass. You do
  nothing.
- **With a conflict, GitHub never merges it.** Resolve the conflict on a
  `sync/` branch (see below). When that is merged, the destination contains
  `main`, and GitHub marks CD's PR as merged by itself. CD's sync job still
  succeeds: it comments on the PR, and adds a notice to its run, naming the
  conflicting files and the `sync/` branch to make.
- **If GitHub refuses auto-merge**, for example because the repository's
  "Allow auto-merge" setting is off, the PR stays open. CD's sync job still
  succeeds, with a warning that gives GitHub's reason: merge the PR by hand with
  **Create a merge commit** once its checks pass, and fix the cause before the
  next release.

CD's sync job fails only when it could not open the PR at all.

Its head is `main`, so the PR always shows `main` as it is now: a later hotfix
joins the open PR, and CD never opens a second one into the same branch. It
retitles the open PR for the newer release instead, so that its merge commit
names everything it brings.

| After | PR from `main` into | It brings |
|---|---|---|
| a release | `dev` | the release's test fixes, notes and version, and any hotfixes it received |
| a hotfix, with a release staged | the staged release | the hotfix |
| a hotfix, with nothing staged | `dev` | the hotfix, and any earlier hotfix `dev` lacks |
| creating a test branch from a `dev` that lacks a release | the new test branch | that release |

You can also open a PR from `main` into `dev` yourself, whenever `dev` lacks
something `main` has, such as the hotfixes of an abandoned release. Title it
the same way, `Sync release 0.4.1 -> dev`, and merge it with a merge commit,
like any PR between mainlines.

### Resolve a conflict between mainlines

A PR from one mainline into another conflicts when both edited the same lines
since they last shared history. For example, a test fix and a later `dev`
change both edited one function, and the release now comes back into `dev`.

Do not use GitHub's **Resolve conflicts** button on such a PR. Its head is a
mainline, and the button would commit to it, which the rulesets refuse.
Resolve it on a `sync/` branch instead:

1. Create the branch from the **destination**, named for the move, and merge
   the **source** into it:
   ```
   git fetch origin
   git switch -c sync/main-to-dev --no-track origin/dev
   git merge origin/main
   ```
   For `dev` into a staged release: `sync/dev-to-0.4.0` from `origin/test/0.4.0`,
   merging `origin/dev`. For `main` into a staged release: `sync/main-to-0.4.0`
   from `origin/test/0.4.0`, merging `origin/main`.
2. Fix the conflicts, then commit and push:
   ```
   git add <fixed files>
   git commit --no-edit
   git push -u origin sync/main-to-dev
   ```
3. Open a PR into the destination, from
   `https://github.com/DavidCGordon/FRLab/compare/dev...sync/main-to-dev?expand=1&template=sync.md`
   (with your branch and destination). Give it the title of the PR it resolves,
   such as `Sync release 0.4.1 -> dev`, so that history reads as if that PR
   had merged, and say how you resolved each conflict. Look over its **Files
   changed** tab: it shows exactly what the destination gains, your resolution
   included.
4. When the checks pass, use **Create a merge commit**.
5. **(CD)** Deletes the `sync/` branch.

The original PR then closes by itself: GitHub marks it merged once the
destination contains its head. If its source moved on meanwhile, it stays open
with only the newer commits.

`branch-policy` checks a `sync/` PR more closely than a `chore/` PR, because it
carries another mainline's history (see
[CI: checks on every PR](#ci-checks-on-every-pr)).

## Reference

### Which merge button to use

| PR | Button |
|---|---|
| a side branch into its mainline: `feature/`, `bugfix/`, `chore/`, `testfix/`, `hotfix/` | **Squash and merge** |
| a mainline into another: `dev` into a test branch, a test branch into `main`, `main` into `dev` or a test branch | **Create a merge commit** |
| `sync/` and `repair/` | **Create a merge commit** |

The rule: if the PR's head is a mainline, a `sync/` branch or a `repair/`
branch, create a merge commit; otherwise, squash. The check `merge-policy`
names the button on every PR. GitHub lists it just above the merge button.
Rebase merging is turned off.

**If a PR that needed a merge commit is squashed**, the destination has the
changes but not the history, and the next merge between those branches would
treat changes already brought in as new. CD repairs it before doing anything
else: it opens a PR titled `Repair the squash merge of #12`, from the branch
`repair/12`, whose one commit records the history the squash left out and
changes no files, and turns on auto-merge for it. Once it merges, CD tags, syncs and cleans up for
#12 as usual. If GitHub refuses auto-merge, the repair job warns instead of
failing: merge the repair PR by hand with **Create a merge commit**.

**If a side branch is merged with a merge commit** instead of squashed, nothing
breaks: the mainline's history has the branch's individual commits as well as
the change. Nothing repairs it, because removing them would mean rewriting the
mainline's history.

### PR titles, descriptions and templates

Every commit a PR makes on a mainline is its title and number, `Title (#N)`,
and nothing else; the repository's default commit messages are set so (see
[Repository setup](#repository-setup)). So the title is the history, and the
description stays on the PR, one click from the `(#N)`. Nothing reads a
commit's message: `branch-policy` and CD find each commit's PR on GitHub.

| PR | Title | Commit it makes |
|---|---|---|
| `feature/`, `bugfix/`, `testfix/` | what changes for someone using FRLab: `Add …`, `Fix …`. It is also the change's line in the release notes | `Add a SAT encoding for majority gates (#15)`, squashed |
| `chore/` | what changes for someone working on FRLab: `Pin ruff to 0.9.4` | squashed |
| `dev` into a test branch | `Bring <what> into 0.4.0` | merge commit |
| a test branch or hotfix into `main` | `Release 0.4.0`; `branch-policy` checks it | `Release 0.4.0 (#20)`: `main`'s first-parent history is made of these |
| from `main` (CD) | `Sync release 0.4.1 -> dev` | merge commit, by auto-merge |
| `sync/` | the title of the PR it resolves | merge commit |
| `repair/` (CD) | `Repair the squash merge of #12` | merge commit, by auto-merge |

Titles are in the imperative and sentence case, with no period, and at most
about 65 characters, so that ` (#123)` still fits in a 72-character line.
Editing the message in the merge dialog breaks nothing, but keep the default.

**Templates.** A new PR's description starts from a template. Templates guide
what to write; nothing in them reaches git.

| Template | For | Opened by |
|---|---|---|
| `.github/pull_request_template.md` | `feature/`, `bugfix/`, `chore/`, `testfix/` | GitHub's **Compare & pull request** button, and the link `git push` prints |
| `.github/PULL_REQUEST_TEMPLATE/bring-in.md` | `dev` into a test branch | the link in [Bring in later work from `dev`](#3-bring-in-later-work-from-dev) |
| `.github/PULL_REQUEST_TEMPLATE/release.md` | a test branch into `main` | the link in [Ship it](#6-ship-it), which also fills in the title |
| `.github/PULL_REQUEST_TEMPLATE/hotfix.md` | a hotfix into `main` | the link in [Ship a hotfix](#ship-a-hotfix), which also fills in the title |
| `.github/PULL_REQUEST_TEMPLATE/sync.md` | a `sync/` branch | the link in [Resolve a conflict between mainlines](#resolve-a-conflict-between-mainlines) |

GitHub has no chooser for PR templates: a named one is used only when the
PR is opened from a link ending `?expand=1&template=<file>`. GitHub reads
templates from `main`, so a change to one takes effect with the next release
or hotfix.

**Run names.** The Actions tab names each run for what started it:
`CI: feature/x -> dev` for a PR (CD's PRs from `main` show their title, such as
`CI: Sync release 0.4.1 -> dev`), `CD: Release 0.4.0 (#20)` for a push, which
shows the pushed commit, `CD: test/0.4.0 (created)` for a test branch's
creation, and `Publish: v0.4.0`.

### CI: checks on every PR

Every PR runs the workflow **CI**, in this order:

1. `branch-policy` checks branch names, versions, notes, and `sync/` and
   `repair/` branches. It never runs code from the PR. It also posts
   `merge-policy`.
2. `maintainer approval` runs only for PRs from forks. A maintainer approves it
   before any of the PR's code runs.
3. The code checks run: `pytest`, `docs-build`, `package`, and the advisory
   `type-check and lint`.
4. `tests-passed` passes when `pytest`, `docs-build`, and `package` all pass.

If `branch-policy` fails, the later checks are skipped. A PR can be merged only
when `branch-policy` and `tests-passed` pass.

**What `branch-policy` checks.** It lists every problem at once, in the run
summary.

| PR | Check | If it fails |
|---|---|---|
| any | the source branch's name is allowed for the target ([The branches](#the-branches)) | use an allowed name |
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

### CD: what happens on a push

The workflow **CD** runs once for every push to `dev`, a test branch, or
`main`. It does not run on hotfix branches (see
[Which copy runs](#which-copy-runs)), nor when a branch is deleted. The push
that creates a test branch merged no PR, so there is nothing to tag or clean
up; CD only brings in a release that `dev` lacked, by a PR from `main`. So a
test branch, like a hotfix branch, can be created with `git switch -c` and
pushed straight away.

Its first job, **prepare**, finds the PR the push
merged, and works out which of the jobs below have something to do. It changes
nothing, and holds no key. The jobs it names then run in order; the others
show as **skipped**, so a run's graph shows what CD did. A job that fails stops
the jobs after it. A job fails only when it could not do its work: a case that
leaves something for you, such as a PR from `main` that conflicts, is a notice
or a warning on the run, and the job succeeds.

1. **repair**: if the PR needed a merge commit and was squashed, open its
   repair PR, and stop. The run for the repair PR's merge does the rest, for
   both PRs.
2. **tag**: tag the next candidate (a test branch), or the release (`main`). A
   release tag starts [Publish](#publishing).
3. **sync**: after a release or a hotfix, open the PR from `main`, or retitle
   the open one for the newer release; also on a test branch's creation, if
   `dev` lacked a release (see [PRs from main](#prs-from-main)).
4. **cleanup**: delete the PR's side branch, or, after a release, close the
   PRs still open into the released test branch.

| Push | CD does |
|---|---|
| a PR merged into a test branch | tags the next candidate; deletes the side branch |
| a release merged into `main` | tags `vM.m.0` on the merge commit; opens the PR from `main` into `dev`; closes PRs into the test branch, which stays |
| a hotfix merged into `main` | tags `vM.m.p`; opens the PR from `main` into the staged release, or into `dev`; deletes the hotfix branch |
| a PR merged into `dev` | deletes the side branch |
| a PR that needed a merge commit was squashed | opens its repair PR, and nothing else |
| a PR from `main`, or a `sync/main-to-…` PR, merged into `dev` or a test branch | if the branch still lacks `main`'s tip, opens the next PR from `main`; deletes a `sync/` branch |
| creating a test branch | if the branch lacks a release on `main`, opens the PR from `main` into it; otherwise nothing |
| any other push that merged no PR | nothing: every job after prepare is skipped |

A repair PR into `main` never falls behind `main`: while one is open, no other
PR into `main` can pass `branch-policy`.

**Test branches are yours.** CD never creates or deletes one. Anyone with write
access may delete a test branch:
- a released one, once it is no longer useful. It is no longer staged, so it
  does not stop the next release being staged, receives no PRs from `main` or
  candidate tags, and refuses PRs; the release's tags and commits stay without
  it;
- a staged one, to abandon its release;
- one that breaks a rule, which can receive nothing until it is replaced;
- the old one, after a version change.

**What CD never does:** push commits to `dev`, a test branch, or `main`,
force-push, or move or delete a release tag. It merges no PR itself: PRs from
`main` and repair PRs are merged by GitHub's auto-merge, once their checks
pass. The only branches it creates are `repair/` branches, and it never creates
or deletes a test branch.

#### Which copy runs

GitHub runs a different copy of a workflow file depending on what starts it:

| Workflow | Started by | The copy of the file that runs |
|---|---|---|
| CI | a PR (`pull_request_target`) | `main`'s, whatever the PR's base |
| CD | a push to `dev`, a test branch or `main` | the pushed commit's |
| Publish | a release tag | the tagged commit's, which is on `main` |

So every copy that runs arrived through a merged PR. CD runs only on branches
that take changes through PRs, and holds the App's key only there; it does
not run on hotfix branches, because people push to those directly, and a copy
of `cd.yml` edited on one would otherwise run with the key. Publish runs only
for release tags, which only CD creates, on commits of `main`. CD's jobs also
check out `main` and run `main`'s copy of the tooling.

A change to CI, or to the tooling, takes effect when it reaches `main`, with
the next release; one that cannot wait ships as a hotfix. Anyone with write
access can still merge their own PR that changes a workflow: requiring reviews
is what narrows that further.

### Publishing

The workflow **Publish** (`publish.yml`) starts when a release tag, `vM.m.p`,
is pushed. CD pushes it when a release or a hotfix reaches `main`. Publish
never starts for a candidate tag, and every job in it checks that again.

1. **build**: builds the sdist and wheel from the tagged commit, with its whole
   history, so they take the tag's version. This job holds nothing that can
   write.
2. **release**: publishes the GitHub Release, `FRLab M.m.p`, with the
   version's notes as its text, less their `# M.m.p` heading, and the built
   files attached, and, for a release from a test branch, closes the issues
   named by `Fixes #N` in the descriptions of the PRs it contains. It uses the
   run's own token.
3. **pypi**: uploads the built files to PyPI, through PyPI's trusted
   publishing. It is the only job that can ask for PyPI's token, and it runs
   in the environment `pypi`. It is skipped until PyPI is set up (see
   [Repository setup](#repository-setup)). PyPI never accepts the same version
   twice, so a rerun skips files already there.

Publish holds no secret. Candidates, whether CD tagged them on a test branch or
an admin tagged them by hand on a hotfix branch, are never published: install
one by its tag.

### Versions

**The version comes from the tags.** No file holds it: `pyproject.toml` declares
it `dynamic`, and `setuptools-scm` reads it from git when the package is built.
You choose a version only by naming a branch, `test/0.4.0` or `hotfix/0.4.1`;
`branch-policy` checks the name, and CD makes the tags.

| Built from | Version |
|---|---|
| a release tag, `v0.4.0` | `0.4.0` |
| a candidate tag, `v0.4.0-rc2` | `0.4.0rc2` |
| any other commit | the nearest tag's version and the commit: `0.4.0+g0195616` |
| a working tree with uncommitted changes | the same, with the date: `0.4.0+g0195616.d20261205` |
| a source archive without git history or the archive file below | `0+unknown` |

- A tagged commit gets exactly its tag's version. Only release tags are
  published, so every version on PyPI is a release.
- Any other commit's version says which release or candidate it follows, and
  which commit it is. It cannot be mistaken for a release, and no two commits
  share one. Install such a commit by its hash:
  `pip install "frlab @ git+https://github.com/DavidCGordon/FRLab@<commit>"`.
- An editable install (`pip install -e .`) works its version out when you run
  it, and keeps it until you reinstall.
- A source archive downloaded from GitHub ("Download ZIP", or the source
  archives on a Release) has no git history. The file `.git_archival.txt`,
  which git fills in when it makes the archive, gives `setuptools-scm` the same
  information.
- Versions follow semantic versioning. A staged release's version is always
  `M.m.0`; patch versions, `M.m.p` with `p` of 1 or more, come only from
  hotfixes, and a hotfix's is the next patch of the latest release. While the
  major version is `0`, a minor release may break the API, and a patch release
  never does. Label PRs with breaking changes `breaking`.
- Nothing increments versions automatically. To change a staged release's
  version, see [Problems and questions](#problems-and-questions).

**Installing**

| What | Command |
|---|---|
| the latest release | `pip install frlab` |
| a release | `pip install frlab==0.4.0` |
| a candidate | `pip install "frlab @ git+https://github.com/DavidCGordon/FRLab@v0.4.0-rc2"` |
| any commit | `pip install "frlab @ git+https://github.com/DavidCGordon/FRLab@<commit>"` |

### Release notes

- Each version has one file: `docs/changelog/M.m.p.md`.
- A release's notes are written on its test branch. A hotfix's notes are
  written on its hotfix branch.
- People write the notes. The `branch-policy` summary on every PR into a test
  branch lists the PRs the release holds, to copy from (see
  [CI: checks on every PR](#ci-checks-on-every-pr)). A test fix writes its own
  line, in its PR.
- The file starts from the template: `# M.m.p`, `## Highlights`, then
  `## Changes` with `### Breaking changes`, `### Features` and `### Fixes`,
  each only if it lists something. A release PR fails while the Highlights
  still hold the template's placeholder.
- List PRs labelled `breaking` first.
- The file is published as it stands: as the GitHub Release text, less its
  `# M.m.p` heading, since the Release's title names the version, and on the
  documentation's Changelog page. A Release is not updated if the file is
  edited later: edit the Release on GitHub as well.
- `dev` receives the notes from the PR from `main` after the release, when they
  are final.

### Tags and candidates

| Tag | Created | On |
|---|---|---|
| `vM.m.0` | when a release is merged into `main` | the merge commit on `main` |
| `vM.m.p` | when a hotfix is merged into `main` | the squash commit on `main` |
| `vM.m.0-rcN` | by CD, on every PR merged into a staged test branch | the test branch's newest commit |
| `vM.m.p-rcN` | by a repository admin, by hand, if a hotfix is to be shared for testing | the hotfix branch's commit to share |

- A tag is a version: `v0.4.0` builds as `0.4.0`, and `v0.4.0-rc2` as
  `0.4.0rc2`. Only release tags are published.
- `N` is one more than the highest existing candidate of that version, so
  staging an abandoned version again continues its numbering. By hand, take
  the next number too.
- Only CD creates release tags. Candidate tags are created by CD, or by an
  admin by hand. Nobody can move or delete a `v` tag, so a version always names
  the same code.
- A test branch's creation is not tagged: it merged no PR. Its first
  candidate comes with the first PR merged into it, usually the notes.
- A candidate names a build to try. It does not mean the build passed its
  checks; the release PR shows whether it did.
- Tags outlive their branches. A candidate of a deleted test branch can still be
  installed.

### Documentation site

- The documentation site is built only from release tags. Nothing from `dev` or
  a test branch is published.
- The site opens at `stable`, the newest release.
- Each release has its own version of the site, in the version menu.
- Candidate tags can build hidden versions, reachable only by link, for checking
  a release's documentation before it ships.
- Every PR builds the documentation with warnings treated as errors, so a
  release's documentation always builds.

The Read the Docs settings that do this are in
[Repository setup](#repository-setup).

### Workflow security

The repository is public, so anyone can open a PR from a fork, and CD holds the
App's key. Every workflow here runs in GitHub's privileged context: CI on
`pull_request_target` and by hand, CD on `push`, Publish on a tag
`push`. Such runs can reach secrets and a write token. None runs on
`pull_request` or `workflow_run`.

The known attack on this setup, a "pwn request", is any way of making a
privileged workflow act on a PR author's choices. It has three routes, and a
rule closes each:

| Route | How it works | Rule |
|---|---|---|
| Running the PR's code | A privileged job checks out a PR and installs, builds, tests or imports it, so the PR's code runs with whatever the job holds. | Only CI's code checks run a PR's code, and they hold no secret and a token that can only read. `branch-policy` reads the PR's branches, commits and files as git objects, parses them as data, and never checks out the PR. Every CD job checks out `main` and runs `main`'s copy of the tooling, never a PR's (see [Which copy runs](#which-copy-runs)). |
| Command injection through event text | A PR title or branch name written into a `run:` script with `${{ … }}` is executed by the shell. Git allows `$`, `(`, `)`, `;` and `\|` in branch names, and a fork's branches are not bound by this repository's rulesets, so `feature/$(curl …)` can arrive in a PR. | Event text never appears in a script. It reaches scripts only as environment variables, read by Python as data. `branch-policy` also rejects branch names containing anything but letters, digits, `.`, `_`, `-` and `/`. |
| Trusting what a PR's run produced | A privileged job uses a cache or artifact that a PR's run wrote, or acts on a `workflow_run` event that a fork's PR triggered. | CI's runs can read the default branch's cache, never write it. CD and Publish use no cache, and Publish downloads only the artifacts its own run built. No workflow runs on `workflow_run`. CD runs on `push`, and a fork cannot push to this repository: a fork's `test/0.4.0` lives in the fork. |

Further layers, so that a single mistake does not expose anything:

- **Narrow credentials.** Each workflow grants its built-in token nothing by
  default (`permissions: {}`), and each job declares only what it needs. Each
  token minted from the App asks only for the permissions its job needs. CD's
  `prepare` job, which only reads, holds no key at all: it uses the run's own
  read-only token. `actions/checkout` runs with `persist-credentials: false`, so no token is
  left in `.git/config`.
- **No stored PyPI credential.** Publish uploads through trusted publishing
  (see [Publishing](#publishing)), with a short-lived identity token that only
  its `pypi` job may request. That job checks out no code.
- **Pinned actions.** Every action is pinned to a commit hash, not a version
  tag: a tag can be moved to point at different code, a commit hash cannot.
  The actions are GitHub's own (`actions/checkout`, `actions/setup-python`,
  `actions/create-github-app-token`, `actions/upload-artifact`,
  `actions/download-artifact`) and PyPA's `pypa/gh-action-pypi-publish`.
- **Checkout refuses fork code where it is unsafe.** From v7,
  `actions/checkout` will not check out a fork's PR code under
  `pull_request_target` unless `allow-unsafe-pr-checkout` is set. Only CI's
  code checks set it, and each of them waits for `branch-policy` and, for a
  fork, the maintainer's approval.
- **Required checks come from GitHub Actions.** The rulesets accept
  `branch-policy` and `tests-passed` only from GitHub Actions, as their source.

**Two approval buttons look alike; press only one.** On a fork's PR, GitHub
can offer two:

- **Review deployments**, on a CI run: CI's own `maintainer approval` job, in
  the environment `external-pr`. Approve it once you have read the PR; it
  starts the code checks.
- **Approve and run workflows**: GitHub's approval for runs on the
  `pull_request` trigger, which the repository requires for all external
  contributors. No workflow here uses that trigger, so the button appears only
  when the PR adds a workflow of its own. Never press it: that workflow would
  run from GitHub Actions too, and could report a check named `tests-passed`.

GitHub's approval setting for forks does not cover `pull_request_target`,
which is why CI has its own approval job. For PRs from this repository's own
branches, whose authors can already push here and edit workflows, the checks
guard against mistakes rather than against the author.

`.github/scripts/tests/spec_tests/test_ci_workflow.py` fails if any of this drifts: a
workflow other than CI, CD and Publish; a secret named in CI or Publish; a CI
job that runs a PR's code without waiting for the policy and the approval; a
write permission beyond the policy's `checks: write` in CI, or beyond what
Publish's release and `pypi` jobs need; a CD job that uses the App's key other
than to mint a token, or checks out anything but `main`; a key in CD's
`prepare` job; a CD trigger on a deleted branch; event text written into a
script; or an action not pinned to a commit.

## Problems and questions

**I squashed a PR that needed a merge commit.**
CD opens `Repair the squash merge of #N` and merges it once its checks pass. You do
nothing. Tags, the PR from `main`, and the branch's clean-up wait until it has
merged.

**I merged a side branch with a merge commit instead of squashing.**
Nothing breaks. The mainline's history has the branch's individual commits.

**A PR from `main` (or my PR from `dev`) has conflicts.**
Resolve them on a `sync/` branch; see
[Resolve a conflict between mainlines](#resolve-a-conflict-between-mainlines).

**What version is my install?**
Run `python -c "import FRLab; print(FRLab.__version__)"`. A release or candidate
shows exactly its version; anything else shows the release it follows and its
commit, such as `0.4.0+g0195616` (see [Versions](#versions)).

**My release PR says its branch is out of date.**
A hotfix reached `main` after the test branch was created. Merge the PR from
`main` into the test branch, resolving it on a `sync/` branch if it conflicts.
CD opens that PR when the hotfix ships, and when a test branch is created from
a `dev` that lacks a release.

**Every PR into my new test branch fails.**
The branch breaks a rule in [Start the release](#1-start-the-release), and the
`branch-policy` summary says which. The usual causes:
- its name is not of the form `test/M.m.0`, for example `test/0.4` or
  `test/0.4.1`;
- its version is not higher than the latest release, or already has a tag;
- another release is staged.

Delete the branch, fix the cause, and create it again.

**Must `dev` have the latest release before I create the test branch?**
No. If the PR from `main` into `dev` has not merged yet, the new branch lacks
that release, and CD opens a PR from `main` into the test branch too. Both
merge themselves.

**Can two releases be staged at once?**
No: while two are, every PR into either fails. Ship or delete one of them.

**How do I change the staged release's version?**
1. Create the new test branch from the staged one:
   `git push origin origin/test/0.4.0:refs/heads/test/1.0.0`.
2. Move each open PR into `test/0.4.0` over to `test/1.0.0`, with **Edit** next
   to the PR's title.
3. Delete `test/0.4.0`: `git push origin --delete test/0.4.0`. Until you do,
   PRs into either branch fail, because two releases are staged.
4. Rename the notes file, and its heading, in a `chore/` PR into `test/1.0.0`.
   The new branch's name is the new version; its candidates start again from
   `v1.0.0-rc1`.

**How do I abandon the staged release?**
Delete its branch: `git push origin --delete test/0.4.0`. GitHub closes the PRs
into it. Its test fixes and notes are discarded; work from `dev` stays on `dev`,
and its candidate tags stay. Nothing else happens: CD does not run on a deleted
branch.

If hotfixes shipped while it was staged, `dev` does not have them yet, because
they were waiting to arrive with this release. They reach `dev` with the next
release, or with the PR from `main` after the next hotfix shipped while nothing
is staged. To have them sooner, open a PR from `main` into `dev` yourself, and
merge it with **Create a merge commit**.

**How do I share a hotfix for testing before it ships?**
Tag a candidate by hand, as a repository admin: see
[Ship a hotfix](#ship-a-hotfix). Testers install it by that tag. It is never
published.

**Why are candidates not on PyPI?**
PyPI is for releases. A candidate is a build to try, and installing one by its
tag is enough for that; keeping candidates off PyPI also means only commits
on `main` are ever published.

**When can I delete a released test branch?**
Whenever it is no longer useful. Nothing needs it: the release's tags and
commits stay, and its history is in `main` and `dev`.

**How do I fix the published documentation?**
Fix it on `dev`, and it is published with the next release. If it cannot wait,
ship a hotfix that changes only the documentation.

**How do I undo a release?**
A release cannot be removed: its tag and commit stay. Ship a hotfix that
reverts the change.

**When does a test fix reach `dev`?**
With the PR from `main` after the release. To have it in `dev` sooner, make the
same change in a `bugfix/` PR into `dev`.

**Can I release only part of `dev`?**
Not directly: the test branch starts with all of `dev`, and a PR from `dev`
brings all of it. Either create the branch before the unwanted work arrives,
or revert that work on the test branch with a `testfix/` PR.

**Can I use GitHub's Resolve conflicts button?**
Not on a PR whose head is a mainline: it would commit to that mainline, which
only accepts PRs. Resolve the conflict on a `sync/` branch instead.

**Who can merge PRs?**
Anyone with write access, once the required checks pass.

**Why does my new PR target `main`?**
GitHub suggests the default branch, `main`, as a new PR's base. Change it to
`dev`, or to the test branch. `branch-policy` rejects a `feature/` branch into
`main`.

**I changed CI or the release tooling on `dev`, and nothing changed.**
CI and CD run their copies on `main`. Your change takes effect with the next
release. If it cannot wait, ship it as a hotfix.

**How do I see what a release will contain?**
The `branch-policy` run summary on any PR into the test branch, or on the
release PR, lists its PRs. The release PR's **Files changed** tab shows every
change.

**How do I see the release timeline?**
`git log --first-parent main` lists one commit per release and per hotfix, and
the GitHub Releases page lists the releases. GitHub's commit list for `main`
shows every commit, because `main` shares its history with `dev`.

## Why the rules are what they are

**Why merge commits between mainlines?**
A merge commit records which commits the destination now has, so the next merge
between the two branches starts from the right place. A squash records nothing.
The next merge would then treat changes already brought in as new: lines edited
again conflict, and reverts are silently undone.

**Why squash side branches?**
A change reaches its mainline as one commit, `Title (#N)`. Work-in-progress
commits are not kept.

**Why is every commit only its PR's title?**
Mainlines share their history, so every change on `dev` also shows in
`main`'s. With one line per change, that history reads as a list of what
changed, and the `(#N)` links each line to the PR that says why. A
description in the commit would carry whatever the PR template left in it,
and descriptions are written for reviewers, not for history. So the tooling
never reads a commit's message either: it asks GitHub which PR made each
commit, and reads the PR.

**Why does the version come from the tags, and not from a file?**
A version written in a file must be edited on the branch that is released, and
a hotfix and a staged release both edit it from the same starting point, so
every hotfix synced into a staged release would conflict on that line. With no
version line there is nothing to conflict, nothing to set, and nothing to
check. The tag is the one place a version is recorded, only CD makes tags, from
branch names that `branch-policy` has checked, and nobody can move one, so a
version always names the same code.

**Why does `main` show every commit?**
Because it shares history with `dev` and the test branches, which is what keeps
every merge between them correct. `main` can share history with `dev` or have a
one-commit-per-release graph, not both. Its first-parent history is still one
commit per release and per hotfix.

**Why do test branches start at `dev`'s tip?**
Creating a branch makes no commit, so staging all of `dev` adds nothing to the
history. A branch made from `main` would need a PR from `dev` to fill it, and
that PR's merge commit would sit in `main`'s history, saying only that a
release was staged. `dev` has every release and hotfix once its PR from `main`
has merged; if it has not yet, CD opens one into the new branch as well. The
`branch-policy` summary lists what is staged, on every PR into the branch.
Nothing depends on where the branch started: merge commits between mainlines
keep every later merge correct wherever it started.

**Why are a test branch's rules checked on its PRs, not when it is created?**
Checking them when it is created would only report a bad branch; removing it
would need an automation that deletes test branches, and test branches are
left to people. Checking them on every PR means a bad branch can receive
nothing, and the failure says why.

**Why resolve conflicts on a `sync/` branch?**
The PR's head is a mainline, which takes no commits except through PRs, so the
resolution needs a branch of its own. Made from the destination and merging
the source, it holds both histories; merged with a merge commit, it gives the
destination both, and the original PR then has nothing left to bring.

**Why must a release PR be up to date with `main`?**
So that what was tested on the test branch is exactly what ships. It also means
the release PR can never conflict, so nothing is ever resolved into `main`.

**Why does a hotfix sync into only one branch?**
The staged release must contain the hotfix before it can ship, and it brings
the hotfix to `dev` when it does, so one PR per hotfix is enough. Nothing would
break if `dev` took it sooner: every branch has the hotfix through the same
commit on `main`, so later merges stay clean. That is also why abandoning a
release needs no automation: you can open the PR from `main` into `dev` at any
time.

**Why do some PRs merge themselves?**
A PR from `main` without a conflict, and a repair, bring back what is already
released or record history without changing files: there is nothing left to
decide. Auto-merge still waits for every required check, and a conflict always
waits for a person.

**Why does a repair come before tagging and syncing?**
A PR from a `main` that lacks the release's history would compare against the
previous release, with the false conflicts and undone reverts that a merge
commit exists to prevent. Tagging the squashed commit would only number a
candidate that the repair supersedes.

**Why is a merge commit on a side branch not repaired?**
Removing its commits would mean rewriting the mainline's history with a
force-push. The App would then need to bypass "no force-push" on every
mainline, so its key could rewrite any of them. The commits do no harm.

**Why does CD not run on hotfix branches?**
For a push, GitHub runs the pushed commit's copy of `cd.yml`, and CD's jobs
hold the App's key. People push to hotfix branches directly, so a copy of
`cd.yml` edited on one would run with the key without ever having been through
a PR. On the mainlines, every copy arrived through a merged PR. A hotfix is
still checked by CI on its PR, tagged by CD once it reaches `main`, and can be
shared before that with a candidate tagged by hand.

**Why is publishing a separate workflow?**
So that PyPI trusts one small file, `publish.yml`, which starts only for a
release tag, and so that nothing in CD can ever publish. A workflow that CD
called would not do: PyPI's trusted publishing does not accept a reusable
workflow. Release tags are made only by CD, on commits of `main`, and never
move, so the copy of `publish.yml` that runs is always one merged into `main`.

## Repository setup

For maintainers, done once.

**Settings**

- `main` is the default branch.
- Allow squash merging and merge commits. Turn off rebase merging.
- Allow auto-merge. CD turns it on for PRs from `main` and for repair PRs.
- Default commit message, for squash merging and for merge commits alike:
  **Pull request title**. Every commit a PR makes is then `Title (#N)` (see
  [PR titles, descriptions and templates](#pr-titles-descriptions-and-templates)).
  CD's auto-merges name their message themselves.
- Turn off automatic deletion of head branches. GitHub's would delete a test
  branch when its release merges. CD deletes side branches itself, and never
  deletes a mainline.
- Require approval to run workflows for all external contributors.
- Add an Actions event policy that allows `pull_request_target`. Since
  2 December 2026, GitHub blocks that trigger in public repositories without
  one, and CI would never run.
- Create the label `breaking`.
- Create an environment `external-pr`, with maintainers as required reviewers
  and no secrets.

**Rulesets**

Eight rulesets, one file each in `.github/rulesets/`, enforce the policy on
GitHub's side. Each row gives the ruleset's name as GitHub shows it.

| Ruleset (file) | Applies to | What it does | Who may bypass it |
|---|---|---|---|
| Main (`main.json`) | `main` | Changes only through a PR, merged with a squash or a merge commit, once `branch-policy` and `tests-passed` pass and the PR is up to date with `main`. No deletion, no force-push. | nobody |
| Dev (`dev.json`) | `dev` | The same, except that a PR need not be up to date with `dev`. | nobody |
| Test branches (`test-branches.json`) | `test/**` | The same as `dev`, but the required checks are not enforced on the push that creates the branch, and the branch may be deleted: anyone with write access creates and deletes test branches. No force-push. | nobody |
| Repair branches: only CD creates them (`repair-branches.json`) | `repair/**` | Only the App may create one. | the App |
| Branch names (`branch-names.json`) | every branch except `main`, `dev`, and the prefixes `test/`, `sync/`, `repair/`, `feature/`, `bugfix/`, `chore/`, `testfix/`, `hotfix/` | No branch of any other name can be created. | nobody |
| Release tags: only CD creates them (`version-tags.json`) | `v*` tags, except `v*-rc*` | Only the App may create a release tag. Pushing one starts Publish, so no person can publish by hand. | the App |
| Candidate tags: CD, or an admin by hand (`candidate-tags.json`) | `v*-rc*` tags | Only the App and repository admins may create a candidate tag; admins do so to share a hotfix for testing (see [Ship a hotfix](#ship-a-hotfix)). | the App, admins |
| Version tags: never moved or deleted (`version-tags-fixed.json`) | every `v*` tag | No tag may be moved or deleted once pushed. | nobody |

Required checks: `branch-policy`, `tests-passed`, accepted only from GitHub
Actions. `merge-policy` only informs. A mainline's required checks are also
what GitHub's auto-merge waits for: without the `main`, `dev` and test-branch
rulesets, GitHub refuses to turn auto-merge on ("Protected branch rules not
configured for this branch"), and CD's sync job warns instead.

A bypass covers every rule in its ruleset, which is why creating a tag and
moving or deleting one are separate rulesets: the App may create release tags,
but nobody, the App included, may move or delete one, so even a leaked key
cannot repoint a release at different code. Likewise the App bypasses only the
rules for creating `v*` tags and `repair/` branches, and admins only the one for
creating candidate tags. CD never pushes to `dev`, a test branch or `main`, and
never deletes a test branch, so a leaked key cannot change or remove them.

To apply them, the files name the App by the placeholder `BOT_APP_ID`, and
`.github/scripts/apply_rulesets.py` fills in the App's numeric **App ID**, from
the App's settings page (not its Client ID, `Iv…`, which CD uses to mint
tokens):

- `python .github/scripts/apply_rulesets.py OWNER/REPO APP_ID --write DIR`
  writes the filled-in files to `DIR`, outside the clone. Import each under
  Settings → Rules → Rulesets → New ruleset → Import a ruleset, as **Active**.
- `python .github/scripts/apply_rulesets.py OWNER/REPO APP_ID --apply` creates
  or updates them directly, with the GitHub CLI signed in as an admin.

Commit only the placeholder files: `test_rulesets.py` checks them, and GitHub
keeps the applied copies. After a ruleset file changes, apply it again.

**The GitHub App**

The App `frlab-bot` gives CD an identity of its own. GitHub does not run CI on
PRs that a workflow opens with its built-in token, so PRs from `main` opened
that way could never be merged. The App's private key is a repository secret,
and its Client ID a repository variable. It needs read and write access to
contents, pull requests, issues, and workflows (a repair can record changes to
workflow files). It never pushes to `dev`, a test branch, or `main`.

**PyPI**

Publish uploads with PyPI's trusted publishing: PyPI trusts this repository's
`publish.yml` directly, through GitHub's short-lived identity tokens, so there
is no PyPI password or API token to store.

- On PyPI, add a trusted publisher for the project `frlab`: this repository's
  owner and name, exactly as GitHub shows them (PyPI compares both exactly),
  the workflow `publish.yml`, and the environment `pypi`. A project that does
  not exist yet can be registered this way as a "pending" publisher.
- Create an environment `pypi` in this repository, and limit its deployment
  branches and tags to tags matching `v*`. Only Publish's `pypi` job uses it,
  and only that job may request an identity token.
- Set the repository variable `PYPI_PUBLISHING` to `true`. Until it is set,
  Publish's `pypi` job is skipped: the GitHub Release is still published, and
  nothing reaches PyPI.

**Read the Docs**

`.readthedocs.yaml` configures each build: it fetches the full history and
every tag, so `setuptools-scm` finds the version, then installs the package
with its `docs` extra and runs Sphinx on `docs/conf.py`. Which versions are
built and shown is set once, on Read the Docs, when the project is created:

| Setting | Value | Why |
|---|---|---|
| Default version | `stable` | the site's root opens at the newest release |
| `stable` | automatic | Read the Docs points it at the highest release tag, and skips pre-releases such as `-rcN` |
| `latest` | hidden from the version menu | Read the Docs always keeps `latest`, built from the default branch, `main`. Hiding it keeps the menu to tagged releases |
| Automation rule | activate tags matching `^v\d+\.\d+\.\d+$` | every release is built and listed. The predefined SemVer rule would also match candidate tags, so a custom pattern is used |
| Automation rule (optional, for candidates) | for tags matching `^v\d+\.\d+\.\d+-rc\d+$`: activate, and hide | candidates are built, reachable by link, never listed |
| Pull request builds | off | they would publish previews of unreleased work |

Read the Docs hears about every pushed tag, including the ones CD pushes, so
nothing changes per release and no file lists the versions. A published
version's documentation is built from its tag, and tags never move, so it
always describes exactly that version's code. To correct it, see
[Problems and questions](#problems-and-questions).

**Packaging**

- `pyproject.toml` declares the version `dynamic`, and lists `setuptools-scm`
  in `[build-system]`, with `version_scheme = "only-version"` and
  `fallback_version = "0+unknown"` under `[tool.setuptools_scm]`.
- `.git_archival.txt` holds the placeholders git fills in when it makes a
  source archive, and `.gitattributes` marks it `export-subst`.
- Every CI and Publish job that builds the package checks out the full
  history, with tags (`fetch-depth: 0`), so `setuptools-scm` can read them.
