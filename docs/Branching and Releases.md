---
orphan: true
---

# Branching and Releases

**Status: proposed.** Nothing described here exists yet: no GitHub App, no
rulesets, no `branch-policy` check, no Stage, Release, Manage staged release or
Resolve Sync Branch actions. [Migration](#migration) lists what has to be built.

## Summary

There are three kinds of **mainline** branch:

- `dev` holds work toward the next release.
- `test/M.m.0` holds a **staged release**: a version being tested before it
  ships.
- `main` holds the **releases**: exactly one commit per published version.

People work on **side branches** and squash-merge them into their own
mainline. Moving changes from one mainline to another is never done by hand.
Every such move goes through a PR, and four actions, run from the repository's
Actions tab, carry it out, along with every merge commit. Every tag comes from
CD, which runs on push (see [Workflows](#workflows)).

| Action | Input | What it does |
|---|---|---|
| **Stage** | a version and an optional commit, when nothing is staged | stages a new release from that commit, `dev`'s tip by default. You open its release PR when it is ready to ship |
| **Stage** | nothing, when a release is staged | merges the open PR from `dev` into the staged release |
| **Release** | the version, always | merges the release PR of that version, from its staged release or its hotfix, into `main`. The push to `main` then runs CD, which tags it and publishes a GitHub Release |
| **Manage staged release** | operation, and a version | changes the staged release's version, or abandons it |
| **Resolve Sync Branch** | none | resolves sync PRs whose conflicts a person has fixed |

Stage and Release are symmetric: each merges a PR between mainlines, `dev` into
the staged release, or the staged release into `main`. Each finds its PR rather
than asking for its number.

![Side branches are squash-merged into their mainline; Stage moves dev into the staged release, and Release moves it or a hotfix into main; the bot syncs each move back.](images/Branching/branch-flow.svg)

How to read the diagram:

- **Rounded boxes** are mainlines; **dashed boxes** are side branches.
- **"squash"** arrows are people merging their own PRs.
- **"Stage"** and **"Release"** arrows are actions you run.
- **Dotted arrows** are syncs, which the bot makes after each move. After a
  hotfix, the sync goes into `dev` instead if nothing is staged.

Every change is checked before it reaches a mainline, and no branch is ever force-pushed.
So mainlines are always in a valid state, and nobody's clone is ever rewritten.

## Terms

| Term | Meaning |
|---|---|
| **Release** | A version on `main`: one squash commit, its `vM.m.p` tag, and a GitHub Release. Nothing else is called a release. |
| **Staged release** | The test branch `test/M.m.0` whose version is higher than `main`'s: a version being tested. At most one exists at a time. |
| **Release PR** | The PR from a staged release or a hotfix into `main`. A person opens it when the release is ready; only the Release action merges it. |
| **Candidate** | A `vM.m.p-rcN` tag on a tip of a staged release or a hotfix branch, made by CD on push. |
| **Release notes** | `docs/changelog/M.m.p.md`: one file per version, drafted by Stage, curated on the staged release, and published with the release. Together, the files are the changelog. |
| **Sync** | A merge commit, made by the bot, that carries a move between mainlines back to the branch it didn't go into. |
| **Mainline** | `main`, `dev`, or a test branch. |
| **Side branch** | Any other branch: `feature/`, `chore/`, `bugfix/`, `testfix/`, `hotfix/`, `sync/`. |

## Branches

| Branch | Started from | Merged into | By | Lifetime |
|---|---|---|---|---|
| `main` | — | — | — | permanent; the default branch |
| `dev` | — | the staged release, through a PR | Stage | permanent |
| `test/M.m.0` | `dev`, by Stage | `main` | Release | staged until released; frozen once released, deleted if abandoned |
| `feature/<name>`, `bugfix/<name>` | `dev` | `dev` | a person, squash | until merged |
| `chore/<name>` | `dev` or the staged release | the branch it started from | a person, squash | until merged |
| `testfix/<name>` | the staged release | the staged release | a person, squash | until merged |
| `hotfix/M.m.p` | `main` | `main` | Release | deleted once released |
| `sync/test-to-dev`, `sync/main-to-dev`, `sync/main-to-test` | the destination, by the bot | the destination | the bot; Resolve Sync Branch if a person had to fix it | until resolved |

Rules that apply across the table:

- **At most one release is staged at a time.** A test branch is *staged* while
  its version is higher than `main`'s. Only the bot creates test branches, so
  this single fact decides everything else, and needs no PR:
  - **Staged:** from the moment Stage creates the branch. Its release PR into
    `main` is opened by a person, whenever the release is ready to ship.
  - **Released:** Release merges it, and `main` takes its version. The branch
    is then *frozen*. It stays in place, because its sync into `dev` reads
    from it, but accepts no further changes.
  - **Abandoned** (by Manage staged release): the branch is deleted.
- **A side branch must start from the mainline it merges into.** Git doesn't
  record where a branch started, so this is checked at the PR: the PR may only
  bring in its own commits, and none that are already on another mainline. For
  example, a `feature/` started from `test/1.4.0` would carry that branch's
  test fixes into `dev`, so the PR is rejected with "rebase it onto dev".
  - **Commits already on the PR's own base never count**, so syncs that have
    already been resolved cause no false rejections. A branch started from `dev`
    after a sync, or updated by merging `dev` into it, still brings in only its
    own commits.
  - **Merging `main` into a side branch is rejected** while `main` holds a
    hotfix that hasn't reached that branch's base yet. The hotfix arrives
    through its sync.
  - **Sync PRs are exempt**, because carrying another mainline's commits is
    their purpose. Without the exemption, every sync would fail this check,
    and could never be resolved if that waited for its checks to pass. What a
    sync brings in is checked when it is resolved instead. Each of its merges must have
    the expected second parent (see [What a sync merges](#what-a-sync-merges)),
    and every commit it brings in is reachable from those parents. So that
    check already confines a sync to the move it records.

  These cases were checked in a throwaway repository:

  | PR | Result |
  |---|---|
  | `feature/` started from `dev` after a sync was resolved | passes |
  | `feature/` updated by merging `dev` | passes |
  | `testfix/` started from the staged release after a hotfix sync | passes |
  | `feature/` started from the staged release | rejected |
  | `feature/` that merged `main` while a hotfix hadn't reached `dev` | rejected |
  | A sync PR, `main → test` or `test → dev` | rejected by the rule, hence the exemption |

### What the history looks like

- **`main`** is linear: one commit per release, each tagged. `git log main` is
  the release list.
- **Test branches** start from `main`, so they carry no history from `dev`
  or from earlier releases: `git log main..test/1.5.0` lists only that
  release's commits. Stage puts `dev`'s work on the branch as one squash
  commit, "Stage 1.5.0", followed by the draft release notes, then each
  squashed PR, each later Stage, and each sync.
- **`dev`**, read with `git log --first-parent`, shows one commit per squashed
  PR and one per sync. GitHub's commit list also shows each sync's second
  parent, such as "Stage 1.5.0" or "Release 1.5.0 (#42)": they record which
  moves `dev` already contains, which is what keeps later syncs clean, so
  they cannot be squashed away. That is at most one or two per move, and the
  count does not grow over time.
- The syncs are the only merge commits, and the bot makes all of them. Each
  reaches its destination as exactly one commit, however it was resolved
  (see [Resolving a sync](#resolving-a-sync)).

## Stage

Stage moves `dev` into testing. It has two inputs: a version, and a commit.

| You enter | A release is staged | Nothing is staged |
|---|---|---|
| no version | merges the PR from `dev` into it | error: "Nothing is staged. Enter a version to stage a new release." |
| the staged release's version | the same | — |
| another version | error: "1.4.0 is already staged. Release it, or change its version or abandon it with Manage staged release." | stages that version, from the commit if one is given, else from `dev`'s tip |

From the command line: `gh workflow run stage`,
`gh workflow run stage -f version=1.5.0`, or
`gh workflow run stage -f version=1.5.0 -f commit=<sha>`.

**Staging a new release** (`1.5.0`, nothing staged):

1. Checks:
   - the version has the form `M.m.0`;
   - it is higher than `main`'s version;
   - the tag `v1.5.0` does not already exist;
   - no sync into `dev` is open;
   - `main` is contained in `dev`, so every hotfix has reached it. This only
     fails after a staged release that had received hotfixes was abandoned. In
     that case Stage builds a sync from `main` into `dev` and does nothing
     else; run Stage again once that sync is resolved;
   - a given commit is on `dev`, and already contains `main`, so no release
     or hotfix is left out. Choosing a commit lets you leave unfinished work
     on `dev` out of the release.
2. Creates `test/1.5.0` from `main`, with one squash commit, "Stage 1.5.0":
   `dev`'s work as of the commit, with `version = "1.5.0"` in
   `pyproject.toml`, and any leftover release-notes draft from an abandoned
   release deleted. Starting from `main` keeps `dev`'s history, earlier
   releases' syncs included, off the test branch. The commit message records
   which `dev` commit was staged (a `Staged-from:` line).
3. Drafts the release notes, `docs/changelog/1.5.0.md`, in a second commit
   (see [Release notes](#release-notes)). Both commits are pushed together, so
   CD tags only the second, as the first candidate, `-rc1`.
4. Syncs the version back into `dev` (see [Syncs](#syncs)), recording the
   "Stage 1.5.0" commit. The draft stays on the staged release.

Stage opens no PR into `main`. Open the release PR, `test/1.5.0 → main`,
yourself when the staged release is ready to ship, with any title and
description. CI runs on it from then on, and Release requires its checks to
have passed. Until then, the staged release gets candidate tags from CD but
no CI runs, which keeps a long test period free of repeated runs.

**Adding to the staged release** (no version, or its version):

Newer work reaches the staged release through a PR, just as the release
reaches `main` through one. You open a PR from `dev` into the staged release,
for example `dev → test/1.5.0`. Its CI tests exactly what merging it produces,
and its diff shows exactly what is being staged. Its `who-merges` check reads
"The bot: run Stage". When its checks pass, run Stage.

1. Checks:
   - no sync into `dev` or into the staged release is open;
   - a PR from `dev` into the staged release is open; if not, Stage stops with
     "open a PR from dev into test/1.5.0".
2. If the PR conflicts with the staged release, Stage stops. It builds a sync
   from the staged release into `dev`, which conflicts too, and so becomes a
   PR for a person to resolve. Run Stage again once that sync is resolved; the
   PR then merges cleanly. (GitHub's own "Resolve conflicts" button on the PR
   cannot be used: it would commit straight onto `dev`, which the rulesets
   refuse.) This comes before the PR's checks are read: CI tests the PR
   merged into its base, so on a conflicting PR it fails, and would never
   pass.
3. Checks that the PR's checks passed on its current head.
4. Squash-merges the PR, as "Stage dev into 1.5.0". The commit message records
   which `dev` commit was staged (a `Staged-from:` line).
5. Appends a block for the newly staged PRs to the end of the release notes.
6. Syncs the staged release back into `dev`. This sync carries everything on
   the staged release as it was before the squash, including the release-notes
   draft (see [Release notes](#release-notes) for why that is harmless).

## Release

Release moves the staged release, or a hotfix, into `main`. Its input is
always the version being released: the staged release's, such as `1.5.0`, or
a hotfix's, such as `1.4.1`. The version names the branch: a version ending
in `.0` is a staged release, `test/1.5.0`, and any other is a hotfix,
`hotfix/1.4.1`. From the command line:
`gh workflow run release -f version=1.5.0`.

1. Finds the release PR from that branch into `main`, which a person opened,
   and leaves its title and description as they are. If the branch has no
   PR, Release stops with "open one". Then it checks:
   - its required checks passed on its current head. CD tags every new tip as
     a candidate, so the head is the latest candidate;
   - the version in the branch's `pyproject.toml` matches the branch name;
   - the version is higher than `main`'s;
   - the tag `vV` does not exist yet;
   - for a staged release: no sync into it is open, and `main` is already
     contained in it (so every hotfix has reached it);
   - `docs/changelog/V.md` exists, and it is the branch's only changelog file
     for a version without a release tag.
2. Writes the release commit's message, titled "Release V (#N)":
   - the contents of `docs/changelog/V.md`;
   - a `Closes #N` line for each issue the release fixes, collected from the
     `Fixes #N` lines of the PRs it contains;
   - the candidate being promoted, for example "Promoted from v1.4.0-rc3".
3. Squash-merges the PR into `main` through the API, with that message. A
   commit on the default branch closes the issues its message lists.
4. Syncs the change back:
   - **a staged release** syncs into `dev`; the test branch is now frozen;
   - **a hotfix** syncs into the staged release, or into `dev` if nothing is
     staged; the hotfix branch is then deleted. A hotfix synced into a staged
     release reaches `dev` when that release ships.

The squash commit's push to `main` runs CD, separately from Release. Only
Release pushes to `main`, so every push there is a release. CD builds the
wheel and sdist from the commit, tags it `vV`, and publishes the GitHub
Release, with `docs/changelog/V.md` as its text and both files attached. If
CD fails, run it again from the Actions tab; it skips a tag that already
exists.

## Manage staged release

Manage staged release changes the staged release's version, or abandons it.
Hotfixes are not managed this way: a hotfix branch belongs to the person making
it (see [Edge cases](#edge-cases) for renaming one). It takes two inputs:

| Input | Value |
|---|---|
| Operation | *Change version* (the default), or *Abandon* |
| Version | for *Change version*, the new version; for *Abandon*, the staged release's version, typed to confirm |

From the command line:
`gh workflow run manage-staged-release -f operation=change-version -f version=2.0.0`,
or `gh workflow run manage-staged-release -f operation=abandon -f version=1.4.0`.

### Change version

Use this when a staged release turns out to need a different version, for
example `1.4.0` becoming `2.0.0` because it breaks the API.

1. Checks:
   - the new version has the form `M.m.0`;
   - it differs from the current one and is higher than `main`'s;
   - its tag does not exist yet;
   - no sync into `dev` or into the staged release is open. Their instructions
     name the branch, which is about to change.
2. Creates `test/2.0.0` at the staged release's tip. It commits
   `version = "2.0.0"` on it, and in the same commit renames the release notes
   to `docs/changelog/2.0.0.md`, keeping their content.
3. Moves every open PR into the staged release over to `test/2.0.0`. Each
   one's version check now asks for `2.0.0`, so it must be updated from the new
   branch before it can merge.
4. Closes the release PR, if one is open, with a comment: a PR cannot change
   its head branch. Open a new one from `test/2.0.0` when it is ready to ship.
5. Deletes `test/1.4.0`.

The old version's candidate tags are kept, and the new version's candidates
start again from `-rc1`. `dev` picks up the new version when the release syncs
back.

### Abandon

Use this when a staged release will not ship. If its changes should ship
later, run Stage again from `dev`.

1. Checks that the version names the staged release.
2. Closes, each with a comment saying the staged release was abandoned:
   - the release PR, if one is open;
   - every open PR into the staged release;
   - every open sync into or out of it. That is its own sync branch, plus
     `dev`'s, which carries only merges from the staged release while one
     exists.
3. Deletes the test branch.

**Nothing is synced.** Abandon discards everything that exists only on the test
branch: the `testfix/` and `chore/` PRs squashed into it, and whatever its
unlanded syncs held. The run summary, and the comment on the release PR if
there is one, list
those PRs, so any of them can be redone on `dev`. Work that came from `dev` is
unaffected, since `dev` still has it.

Hotfixes synced into the abandoned staged release are not lost. They are on
`main`, and the next Stage brings them into `dev` before it stages a release.

The release-notes draft goes with the branch. If Stage had added `dev` during
testing, `dev` also has a copy, which the next new release's Stage commit
deletes (see [Release notes](#release-notes)). Either way, the next draft
starts clean and lists every unreleased PR. Curation of the abandoned draft is
lost.

Abandon is never blocked. Candidate tags of the abandoned version are kept. If
the same version is staged again, its candidates continue from the next number.

## Syncs

A **sync** carries a move back to the branch it didn't go into. Each sync is a
real merge commit, built by the bot in the same run as the move that needs it.
Its **source** is the mainline the move went into: `main` for every release,
staged or hotfix, and the staged release for Stage. The source and the
destination name the sync's branch and its title (see [Titles](#titles)):

| Branch | Carries |
|---|---|
| `sync/test-to-dev` | Stage, from the staged release into `dev` |
| `sync/main-to-dev` | a release into `dev`: the staged release once it ships, a hotfix when nothing is staged, and the catch-up after an abandoned release |
| `sync/main-to-test` | a hotfix into the staged release |

At most one release is staged at a time, so `test` names it without its
version. The steps:

1. **The bot builds the sync.**
2. **If it merges cleanly,** the same run tests it, by calling the test
   workflow on it, and resolves it if the tests pass. Nothing else appears: no
   PR, and no separate run. The testing shows only as jobs inside the Stage
   or Release run.
3. **If it conflicts, or fails its tests,** it becomes a PR labelled
   `open-sync`, for a person:
   - they fix it on the sync branch, using ordinary git; the PR's
     instructions give the exact commands;
   - once the PR's checks pass, they run **Resolve Sync Branch**, which checks
     the result and resolves it (see [Safety checks](#safety-checks)).

So a PR appears only for a sync that must be dealt with. People never merge
sync PRs themselves; their `who-merges` check keeps the merge button disabled.

### What a sync merges

A squash commit shares no history with the branch it came from. If a sync
merged the squash commit itself, git would compare against an old common
ancestor. Every line edited again after the Stage would then show as a
conflict, and these conflicts grow with every cycle. So each sync takes its
**content** from a branch that still shares history, and records the **squash
commit** as its second parent, so the next move starts from it:

| Move | Source → destination | Content comes from | Second parent |
|---|---|---|---|
| Stage a new release | test branch → `dev` | the new version, committed on `dev`'s tip | the "Stage 1.5.0" commit on the new test branch |
| Stage, adding to the staged release | test branch → `dev` | the staged release as it was before the squash | the Stage squash commit |
| Stage, when the PR from `dev` conflicts with the staged release | test branch → `dev` | the staged release | the same |
| Release the staged release | `main` → `dev` | the frozen test branch | the release commit on `main` |
| Release a hotfix | `main` → the staged release, else `dev` | `main` | the same |
| Stage, after an abandoned staged release that had received hotfixes | `main` → `dev` | `main` | the same |

The second parent is always on the source: it is the move's own commit.

Every commit a sync names must be on GitHub by the end of the action's job
that builds it, because a later job, or a later run, resolves it. All of them
are on mainlines, except a new Stage's version commit. That one is built on
`dev`'s tip, so merging it is a fast-forward: the sync branch advances to it
before recording the "Stage 1.5.0" commit, and so publishes it.

These were checked in a throwaway repository, over three release cycles in
which `dev` kept re-editing lines that had already been staged:

| Variant | Result |
|---|---|
| Syncing the squash commit itself | the first release sync conflicted; by the second cycle the release squashes conflicted too |
| As in the table | every Stage, release and sync merged cleanly; `main` stayed linear |

When conflicts arise, the instructions are plain git, for example
`git merge <commit>`. Resolve Sync Branch records the second parent when it
resolves the sync.

### When an open sync blocks an action

An open sync is a sync PR waiting for a person; a clean sync never stays open,
because its own run resolves it. An action is blocked only by open syncs **into**
a branch it reads from or writes to:

| Action | Reads → writes | Blocked by open syncs into |
|---|---|---|
| Stage, new release | `dev` → new test branch | `dev` |
| Stage, adding to the staged release | `dev` → the staged release | `dev` and the staged release |
| Release, staged release | the staged release → `main` | the staged release |
| Release, hotfix | `hotfix/*` → `main` | nothing: no sync ever goes into `main` |
| Manage staged release, change version | the staged release → new test branch | `dev` and the staged release |
| Manage staged release, abandon | deletes the staged release | nothing: it closes the syncs it would wait on |

So a hotfix can always be released. A staged release waits only for hotfixes
into it. A sync into `dev` that conflicts holds up Stage, but never a release.

### One open sync per destination

Sometimes a second sync heads for a branch that already has a sync PR open.
For example, a hotfix ships while the release sync into `dev` is still
unresolved. The bot then appends the new merge to the open sync branch, after
the existing one. It does not build a separate sync, which would merge from an
out-of-date starting point and repeat the first PR's conflicts. The
`open-sync` PR lists its merges as a checklist. If an earlier merge still has
unresolved conflicts, Resolve Sync Branch adds the later ones once it is
resolved.

The joined sync keeps its first branch's name, and its PR title adds the new
move. For example, if the sync of a Stage through PR #14 is still open on
`sync/test-to-dev` when the release ships, the release's sync joins it there,
titled "Sync: test/1.5.0, Release 1.5.0 -> dev (update (#14))". The title
always names every source the PR carries.

Appending was checked in the same throwaway repository, on the awkward case:
`dev`'s sync branch received, in turn, a Stage sync, then a release sync, then
a hotfix sync. All three merged cleanly, the content was correct, and the next
release cycle was clean.

### Why this cannot deadlock

Actions wait only on syncs, and syncs wait only on a person resolving them.
Resolve Sync Branch is never blocked, and no sync needs any action to run
first. Nothing ever waits on an action, so the waiting can never form a cycle.

### Titles

A sync's title is "Sync: <source> -> <destination>", followed in
parentheses by a reason where the source alone does not say what the move
was. `main` holds releases, so as a source it is named by the release at the
move's commit, such as `Release 1.5.0`; the staged release is named by its
branch, `test/1.5.0`. A release therefore reads "Sync: Release 1.5.0 -> dev",
and a hotfix during testing "Sync: Release 1.4.1 -> test/1.5.0". The reasons:

| Reason | Added by |
|---|---|
| `stage` | Stage of a new release |
| `update (#14)` | Stage adding `dev` to the staged release through PR #14 |
| `catch-up` | Stage bringing `dev` a hotfix that only an abandoned release had received |
| `conflict resolution (#15)` | Resolve Sync Branch, resolving sync PR #15 |

Only a sync with conflicts, or one that failed its tests, has a PR, so only
it gets the last reason, when it is resolved: "Sync: Release 1.5.0 -> dev
(conflict resolution (#15))". A joined sync names each source and reason
once. The PR numbers in a sync's title never put it in the release notes:
syncs reach `dev` as merge commits, which the notes skip.

### Resolving a sync

A sync reaches its destination as **exactly one commit**, titled as above.
Its tree is the sync branch's
final tree, and its parents are the destination's current tip and each
move's recorded commit. Whatever else the sync branch holds stays there and
is never merged:

- the placeholder commit the bot adds to open a PR for a conflict ("Sync:
  Release 1.5.0 -> dev: conflicts to resolve"), since a PR needs at least one
  commit;
- the merges and fixes a person made to resolve it;
- several merges, when syncs were joined.

If people squashed side branches into the destination meanwhile (`dev` moves
often), the resolving commit sits on its current tip and includes their work. If
the sync no longer merges with it, the sync becomes a PR instead. Two cases
need no new commit:

- **A clean sync that is one merge on its destination's unmoved tip** is
  resolved as the very commit that was tested. Any other clean sync, such as
  a new Stage's, which also holds the version commit, is resolved as a new
  commit with the tree that was tested.
- **A sync of a single commit already built on the destination's tip, with
  nothing squashed,** fast-forwards the destination to it.

Nothing is force-pushed.

If a run is interrupted between building a sync and resolving it, its sync
branch is left behind without a PR. Every action then stops with a message
saying so: delete the branch, and run the action again.

## Versioning

**The version is the static `version` in `pyproject.toml`.**

- `main` carries its latest release.
- Each staged release `test/V` carries `V`. Stage sets it when it stages the
  release, and Manage staged release when it changes the version.
- `dev` follows automatically: syncs bring in each newly staged version and
  each hotfix version.
- A hotfix's version is set by the person making it.

**Form of the version:**

- Staged releases are always `M.m.0`.
- Patch versions come only from hotfixes, named `hotfix/M.m.p` with `p ≥ 1`.
- Choosing between a minor and a major release happens when you type the
  version into Stage. It can be changed later with Manage staged release.

**Checks.** The failure messages tell the person exactly what to set; nothing
increments versions automatically. Every check, with what it prevents, is in
[Safety checks](#safety-checks).

| Where | Check |
|---|---|
| Branch names | `test/M.m.0`; `hotfix/M.m.p` with `p ≥ 1` |
| PR into `test/V` | the incoming branch's `pyproject.toml` says `V` |
| Stage, Release, Manage staged release (change version) | the version is higher than `main`'s, and its tag does not exist yet |
| Release | the branch's `pyproject.toml` matches its name |

**The one version conflict.** A hotfix synced into a staged release always
conflicts on the version line, because both sides changed it. The staged
release's version is the right answer, and the check on PRs into `test/V` says
so. When that line is the only conflict, the bot resolves it itself.

**Semantic versioning, with 0.x semantics until the API settles.**

- In `0.x`, a minor release may break the API; a patch release never does.
- Breaking changes are labelled `breaking`, and the release-notes draft lists
  them first.

The versions are plain PEP 440 versions (`1.4.0`, `1.4.1`). The `v` on tags is
a git convention that packaging tools strip. Candidate tags such as
`v1.4.0-rc2` follow PEP 440 too: tools read them as `1.4.0rc2`, which sorts
before `1.4.0`. Candidates are tags only; `pyproject.toml` is not changed for
them (see [Release candidates](#release-candidates)). There is no `.devN`
suffix: nothing is published from `dev`, and `dev`'s version always names a
version that has been released or staged.

## Releases

A release is a squash commit on `main`, the `vM.m.p` tag on it, and a GitHub
Release.

- **Release notes** live in `docs/changelog/`; see
  [Release notes](#release-notes).
- **Squash commit messages** are the PR's title and description (a repository
  setting). So each `dev` commit carries its PR's `Fixes #N` lines, which
  Release turns into `Closes #N`.
- **Artifacts.** Every release PR has a required check that builds the sdist
  and wheel, installs the wheel into a clean environment, and imports `PyPR`.
  CD builds them again from the release commit and attaches them to the
  GitHub Release.
- **Installing a release:**
  `pip install "git+https://github.com/DavidCGordon/Product-Registers@v0.1.0"`.
  A candidate can be installed the same way, with `@v0.1.0-rc2`.
- **The distribution is named `frlab`** (FRLab, "feedback register lab"),
  because `PyPR` on PyPI belongs to an unrelated project. The import name is
  still `PyPR`. The bot is named to match: `frlab-bot`.
- **No PyPI for now.** Releases are installed from git tags. If that changes,
  Release would publish `frlab` with PyPI trusted publishing, which needs no
  stored token.
- **Documentation** is versioned along with the code; see
  [Documentation versions](#documentation-versions).

### Release notes

Each release's notes are a file, `docs/changelog/M.m.p.md`. Together the files
are the changelog. The docs' Changelog page lists them newest first, and each
GitHub Release shows its own version's file.

**One file per version.** Only one branch ever writes a given version's file:
the staged release, or the hotfix branch. So the files never conflict. A single
`CHANGELOG.md` would conflict constantly, because every release would edit the
same lines at the top.

**What a draft contains.** The template is a heading and an empty Highlights
section for you to write. Each Stage then appends one block to the end of the
file. A block has one line per PR title for the `feature/` and `bugfix/` PRs
that Stage brought in, grouped under Breaking changes (PRs labelled
`breaking`), Features, and Fixes. `chore/` and `testfix/` PRs are left out,
since a test fix usually repairs something that was never released; add any
that matter by hand.

**How each action touches the draft:**

| Action | What it does to `docs/changelog/` |
|---|---|
| Stage a new release | deletes any changelog file for a version without a release tag (a leftover from an abandoned release), then writes the template for the new version, with a block of every PR since the previous release |
| Stage, adding to the staged release | appends a block of the newly staged PRs to the end of the draft |
| Change version | renames the draft to the new version, and updates its heading |
| Abandon | nothing; the draft goes with the test branch |

**The draft's content is never read.** Stage only writes a fresh file or
appends to the end of one, so your edits are never touched, and the file can
take any shape. It knows which PRs are new from git, not from the file: each
Stage's squash records the `dev` commit it staged, in its `Staged-from:` line.
The new PRs are those between the previous Stage's `Staged-from:` commit and
this one's, or since the previous release when staging a new release.

**Leftovers from an abandoned release.** If Stage had added `dev` before the
abandon, `dev` holds a copy of the abandoned draft. The next new release's
Stage commit deletes it, and that commit's sync carries the deletion into
`dev`. The new draft then starts clean, listing every unreleased PR once,
including those of the abandoned release. Curation from the abandoned release
is lost.

Deleting the copy this way is safe. A deletion causes trouble only when a
later merge involves a branch that still has the old file, as explained under
"Where the draft lives" below. After an abandon, no such branch is
left: the abandoned test branch and its syncs are gone, and the new test
branch starts after the deletion.

**Curating.** Edit the draft in a `testfix/` or `chore/` PR into the staged
release: write the highlights, merge the blocks, reword lines, drop noise.
CD publishes the file exactly as it stands, so an uncurated block ships
as written.

**Where the draft lives.** Stage commits the draft after the "Stage 1.5.0"
commit, and syncs only that commit. So unless more of `dev` is staged, `dev`
first sees the notes in the release sync, final.

When Stage adds `dev` to a staged release, its sync carries the staged
release's content into `dev`, draft included. That cannot be avoided. A sync
that left the file out would be recorded as `dev` deleting it, and later
merges would delete it from the staged release, or conflict. So a draft can sit
on `dev`. It is harmless there:

- `branch-policy` rejects `dev` PRs that edit the changelog file of any
  version without a release tag, so only the staged release changes the draft,
  and later syncs simply update the copy.
- `dev`'s docs are never hosted, so no user sees it.

**Hotfixes.** The author writes `docs/changelog/M.m.p.md` on the hotfix branch.
`branch-policy` requires it on hotfix PRs into `main`, and its failure message
includes the template. If the hotfix's version changes, the author renames the
file to match.

**Publishing.** Release checks that the file exists, and that no other
unreleased version's file is present. It then uses the file as the GitHub
Release's text and in the release commit's message. So `main`, and every
hosted docs build, contains only final notes.

**The Changelog page** is generated by `docs/conf.py` from `docs/changelog/`,
sorted by version number, so `0.10.0` comes after `0.9.0`. Each version's docs
show the history up to that version, and candidate docs show the draft as it
currently stands.

### Documentation versions

The docs site is not hosted yet; `.readthedocs.yaml` is in place for Read the
Docs. Hosted docs are built only from version tags. Unreleased work, on `dev`
or anywhere else, is never published.

**What users see:**

| Hosted version | Built from | Shown |
|---|---|---|
| `stable` | the newest release tag | the site's front page |
| `v0.1.0`, `v0.2.0`, … | each release tag | listed in the version menu |
| `v0.2.0-rc1`, `-rc2`, … (optional) | each candidate tag, on a staged release or a hotfix branch | hidden: reachable only by link, for reviewing a release's docs before it ships |

So users see the docs of the newest release by default, and can switch to any
earlier release. The docs change only when a release ships.

**How docs move through the flow:**

1. Docs change on side branches like any other change, and are squashed into `dev`. To
   see them rendered, build locally (see the README).
2. Stage puts them on the staged release. Each candidate tag builds a hidden
   version, at `/<candidate tag>/` on the docs site.
3. Release merges it into `main`, and CD tags `vM.m.0`. Read the Docs builds
   it, lists it, and moves `stable` to it.
4. A hotfix works the same way: candidate docs under `vM.m.p-rcN`, and `stable`
   moves when CD tags `vM.m.p`.

**What each build shows:**

- **The title names the tag:** "PyPR 1.4.0" for a release, "PyPR 1.4.0-rc2"
  for a candidate. A build of `main` is titled with its version too, since
  `main` is always exactly the newest release. Every other build, local builds
  included, is titled "PyPR (unreleased)". No branch name starts with `v`, so
  `docs/conf.py` can tell a tag from a branch by its first letter.
- **Links point at the commit being built.** Links that leave `docs/`, to
  tests, the README, or source files, point at the exact commit the build was
  made from. A release's docs therefore never link to newer code, or to
  `master`.
- **The API reference** is generated from the docstrings on every build, so it
  always matches its version.
- **The Changelog page** shows the release notes up to that version (see
  [Release notes](#release-notes)).

**Builds are automatic.** Read the Docs is connected to the repository once,
and from then on hears about every pushed tag, including tags the bot pushes.
The automation rules below decide which tags to build. Nothing changes per
release, and no file in the repository lists the versions.

**A release's docs are fixed once it ships.** Each version is built from its
tag, and tags cannot be moved (see the rulesets), so a published version's docs
cannot be edited in place. That guarantees the docs for `v1.4.0` describe
exactly the code in `v1.4.0`. To fix a mistake in published docs:

- **Usually:** fix it on `dev`. It ships with the next release, when `stable`
  moves to it.
- **When it can't wait** (wrong instructions, a misleading API description): a
  hotfix that changes only docs, for example `hotfix/1.4.1`. It goes through
  candidates and Release like any hotfix, and `stable` moves to `v1.4.1` as soon
  as it ships. A patch release for a documentation fix is normal under semantic
  versioning.

Moving a tag, or keeping a separate branch for docs fixes, would make docs
editable after release. But it would break the link between a version's docs
and its code, and add a mainline outside the release flow, so this design does
neither.

**Read the Docs settings,** set once when the project is created:

| Setting | Value | Why |
|---|---|---|
| Default version, where the site's root goes | `stable` | users arrive at the newest release |
| `stable` | automatic | Read the Docs points it at the highest release tag, and skips pre-releases such as `-rcN` |
| `latest` | hidden from the version menu | Read the Docs always keeps a `latest` version, built from GitHub's default branch. That is `main`, the newest release, so hiding it loses nothing and keeps `dev` out entirely |
| Automation rule | activate tags matching `^v\d+\.\d+\.\d+$` | every release is built and listed. The predefined SemVer rule would also match the `-rcN` tags, so a custom pattern is used |
| Automation rules (optional, for candidate docs) | for tags matching `^v\d+\.\d+\.\d+-rc\d+$`: activate, and hide | candidates are built but never listed |
| Pull request builds | off | they would publish previews of unreleased work |

**A release's docs must build.** CI runs `sphinx-build -W` on every
PR (warnings count as errors; the build has none today), and Release requires
it to have passed on the release PR. A release tag can then never fail to build
on Read the Docs.

### Release candidates

A candidate is a build that may become a release. Whenever a staged release
or a hotfix branch gets a new tip, CD tags it with the branch's version and
the next candidate number, on the push itself. That gives `v1.4.0-rcN` on
`test/1.4.0`, and `v1.4.1-rcN` on `hotfix/1.4.1`.

A candidate names a build to try; it does not say the build passed CI. CI
runs on the release PR once a person opens it, and its result shows on the
PR and on the commit.
Release is what requires CI to have passed, on the head it ships (see
[Release](#release)). Tagging on push keeps CD independent of CI, and gives a
tag to every build anyone might install, failing ones included, so that a
failure can be reproduced by name.

A staged release's tip changes whenever:

- Stage stages it, with its "Stage 1.5.0" commit and the draft notes;
- a `testfix/` or `chore/` PR is squashed in;
- Stage merges a PR from `dev` into it;
- a sync is resolved into it;
- Manage staged release changes its version.

A hotfix's tip changes whenever its author pushes to its branch. A push that
moves a branch past several commits tags only the new tip, and a branch whose
version has already been released gets no more tags.

`N` is one more than the highest existing candidate for that version, rather
than a count of commits. That keeps numbers unique when one push carries
several commits, and when an abandoned version is staged again. A version
change starts again from `-rc1` under the new version. This applies equally to
a staged release changed with Manage staged release, and to a hotfix branch
renamed by hand.

- **Releasing promotes the latest candidate.** Release ships the branch's tip,
  which CD has tagged, and requires it to have passed CI. The release's
  description names the candidate.
- **Candidates of a hotfix outlive its branch.** The hotfix branch is deleted
  once released, but its candidate tags remain, and keep their commits
  reachable.
- **Candidates are tags, not versions.** The package installed from
  `@v1.4.0-rc2` still reports version `1.4.0`, because `pyproject.toml` is not
  changed for candidates. Rewriting it on every commit would add a bot commit
  to each change, and would break the check on PRs into `test/V`. The tag
  identifies the exact build being tested, which is what candidates are for.

## Enforcement and automation

The repository is public, so rulesets are available on the free plan.

### Repository settings

| Setting | Value |
|---|---|
| Default branch | `main` |
| Merge buttons | squash only: merge commits and rebase merging off, since the bot pushes its merge commits itself |
| Squash commit message | pull request title and description |
| Automatically delete head branches | on |

### Rulesets

| Ruleset | Targets | Rules | Bypass |
|---|---|---|---|
| Main | `main` | *Restrict updates* (only bypass actors may change it), no deletion or force push, linear history | the App |
| Dev and test | `dev`, `test/*` | PR required (0 approvals), required checks `tests-passed`, `branch-policy`, `who-merges`; no deletion or force push | the App |
| Bot-made branches | `test/*`, `sync/*` | restrict creations | the App |
| Branch names | every branch except `main`, `dev`, and the patterns `test/*`, `sync/*`, `feature/*`, `chore/*`, `bugfix/*`, `testfix/*`, `hotfix/*` | restrict creations | the App |
| Version tags | `v*`, which includes the `-rcN` candidates | restrict creation, update and deletion | the App |

The rulesets are kept as files in `.github/rulesets/`, so changes to them are
reviewed like code. They name the bot by a placeholder, and
`.github/scripts/apply_rulesets.py` fills in its App ID. It can then write the
files out for GitHub's "Import a ruleset", or apply them directly with the
GitHub CLI.

A release PR into `main` shows its checks passing and its merge box blocked:
only the App can update `main`. Its `who-merges` check says how to ship it.

### Checks

Every PR, release PRs into `main` included, runs one workflow, `ci.yml`, once
per push, on the `pull_request_target` trigger. The branch policy runs first,
and the code checks wait for it:

```
branch-policy ──► maintainer approval ──┬─► tests (3.12, 3.13) ──┐
                  (fork PRs only)       ├─► docs-build ───────────┼─► tests-passed
                                        ├─► package ──────────────┘
                                        └─► quality (advisory)
```

`branch-policy` also posts `who-merges`, first thing, before it judges the
PR.

**A fork's code runs only after you approve it.** For a PR from a fork, the
`maintainer approval` job waits in the `external-pr` environment, whose
required reviewers are the maintainers. The PR shows the run as waiting;
read the PR, then approve it with "Review deployments" on the run. Only
then do the code checks start. PRs from this repository's own branches skip
the wait, since their authors can already push here. The policy runs before
the wait, so a fork's PR that breaks the rules fails at once and never asks.

A PR that `branch-policy` rejects fails within a minute, with every problem
it found listed together in the run summary. Its code is never installed or
run, and the code checks, `tests-passed` included, show as skipped: the
failing `branch-policy` is the one red check, and it blocks merging. In any
other case where the tests did not run, such as a rejected approval,
`tests-passed` fails rather than skips, since GitHub counts a skipped
required check as passed.

`ci.yml` holds no secrets: neither the App's key nor any other. Stage and
Release also call it, with `workflow_call`, to test a clean sync. That is not
a PR, so the two policy jobs skip there and the code checks run on the sync's
commit.

**Why `pull_request_target`.** It runs the default branch's copy of
`ci.yml`, never the PR's, so no PR can change the checks that judge it. The
policy job's plain checkout is the default branch too, so the rules come from
the released tooling, and it reads the PR's commits as git objects without
checking them out. Only once the policy passes do the code checks check out
the PR, merge its base into it (testing what merging would produce, and
failing on a conflict), and run it.

GitHub warns that code checked out under this trigger must never be run,
because a job here can reach the repository's secrets, a write token, and
the default branch's cache. CI's jobs reach none of these, so running the
PR's code in them is as safe as under the unprivileged `pull_request`
trigger:

- **No secrets.** `ci.yml` names none, and a job gets only the secrets it
  names. CI has no use for one.
- **A token that can only read.** This trigger gives a fork's PR a write
  token unless a job narrows it, so every job declares read-only permissions.
  The one exception is `branch-policy`'s permission to write checks, which it
  needs to post `who-merges`. That job never checks out or runs the PR's
  code, so the PR's code never meets the permission.
- **No writable cache.** Under this trigger GitHub gives read-only access to
  the default branch's cache, so a PR's code cannot plant anything there for
  later runs.

`test_ci_workflow.py` fails if a secret or a write permission is ever added
to `ci.yml`, since either would hand it to any fork's code; if `branch-policy`
ever holds more than its permission to write checks, or checks out the PR; or
if a job that checks out a PR stops waiting for the policy and the approval. The code checks
set `allow-unsafe-pr-checkout`, the explicit opt-in that `actions/checkout`
requires to check out a fork's code under this trigger.

Two consequences:

- **A change to CI takes effect once it reaches the default branch.** A PR
  that edits `ci.yml` or the policy is checked by the version already there.
- **The trigger must be allowed.** From December 2, 2026, GitHub blocks
  `pull_request_target` in public repositories unless an Actions event
  policy allows it, so this repository has one (see
  [Migration](#migration)).

- **`branch-policy`** (required). It reads git refs, and parses
  `pyproject.toml` from the PR as data; it never runs code from the PR. Its
  run's own token can read the repository and pull requests, and write checks
  only to post `who-merges`. It checks:
  - **allowed sources:**

    | Into | Accepts |
    |---|---|
    | `dev` | `feature/`, `chore/`, `bugfix/` |
    | `test/V` | `testfix/`, `chore/`, and `dev` itself, for Stage to merge |
    | `main` | `test/V`, `hotfix/V` |
    | any | the matching `sync/` branch |

  - the branch-start rule, for people's side branches, hotfixes included. A
    sync PR, a PR from `dev` into the staged release, and a release PR carry a
    mainline's work by design, so they are exempt;
  - the version checks;
  - that a test branch accepts PRs only while it is staged;
  - that a PR into `dev` edits no changelog file of a version without a
    release tag, and that a hotfix PR into `main` includes its own
    `docs/changelog/M.m.p.md`.
- **`who-merges`** (required on `dev` and test branches). It answers one
  question: may a person press the merge button? People must be able to
  squash their own PRs into `dev` and test branches. Nobody may squash a sync
  PR, which would lose the history the sync records, or a PR from `dev` into
  the staged release, which Stage must merge. Rulesets cannot tell PRs apart by
  branch name, so this check does. `branch-policy` posts it, deciding from
  the PR's two branch names alone, before anything else, so it appears
  whatever the policy finds:

  | PR | `who-merges` |
  |---|---|
  | a person's PR | passed: "You: squash and merge once every check passes" |
  | `dev` into the staged release | **action required**: "The bot: run Stage to add this to the staged release" |
  | a sync PR | **action required**: "The bot: once resolved and checked, run Resolve Sync Branch" |
  | a release PR | **action required**: "The bot: ships this with the Release action". Here it is informational: `main` accepts updates only from the bot anyway |

  "Action required" is a finished check, not a running one, so it never spins.
  It blocks merging, shows as ⚠ in the PR's checks (the commit itself gets a
  red ✗), and its page shows the title above with a sentence on why. It must
  be posted rather than left to a job's own result: a job can only pass or
  fail, and a "neutral" result would count as passed. The actions do not wait
  for `who-merges`, so it never holds them up.
- **`tests-passed`** (required), the gate over the code checks. It passes
  only once the tests, `docs-build` (`sphinx-build -W`) and `package` (build,
  install into a clean environment, import) have all passed, so the merge
  button stays blocked while any of them is running or has failed. `quality`
  is advisory and left out. CI runs only on PRs, never on push: every change
  reaches a mainline through a PR, or through an action that tests its result
  before it reaches a mainline. Stage and Release call `ci.yml` on a clean sync, as jobs
  inside their own run, so nothing is tested twice.

### Safety checks

Every check in the system, where it runs, and what it prevents. Each failure
stops the action or the merge with a message saying what to do. None of these
checks change anything themselves.

| Check | Where | Prevents |
|---|---|---|
| The source branch's prefix is allowed for the base | `branch-policy` | work reaching the wrong mainline |
| A PR from a person's side branch brings in only its own commits; sync PRs are exempt | `branch-policy` | a side branch started from the wrong mainline carrying that mainline's commits along, for example a staged release's fixes into `dev` |
| A test branch accepts PRs only while it is staged | `branch-policy` | changes to a frozen or abandoned test branch |
| Sync PRs cannot be merged by people | `who-merges` | a squashed sync, which would lose its link to the history it merges |
| A PR cannot edit the checks that judge it | `ci.yml` runs on `pull_request_target`, from the default branch; `branch-policy` never runs PR code | a PR weakening its own checks |
| CI's jobs hold no secret and a read-only token | `test_ci_workflow.py` | a fork's code, run by the code checks, reaching anything worth taking |
| A PR that breaks the rules is never built or tested | `ci.yml`: the code checks wait for `branch-policy` | rule-breaking code running in CI, and a reviewer approving a PR before noticing what it does |
| A fork's code runs only after a maintainer approves it | `ci.yml`: the `external-pr` environment's required reviewers | a stranger's code running unread, on the repository's minutes |
| Branch names contain only letters, digits, `.`, `_`, `-` and `/` | `branch-policy` | command injection through a hostile branch name from a fork |
| No job holding the App's key runs code from a branch, or trusts a PR run's output | every privileged workflow (see [Workflow security](#workflow-security)) | a PR stealing the App's key |
| Branch names are `test/M.m.0` and `hotfix/M.m.p` with `p ≥ 1` | `branch-policy`, Stage, Manage staged release | malformed or out-of-place versions |
| A PR into `test/V` carries version `V` | `branch-policy` | the staged release's version drifting; also tells whoever resolves a hotfix sync which version line to keep |
| The version is higher than `main`'s | Stage, Release, Manage staged release (change version) | `main`'s version going backwards, for example a `1.4.1` hotfix shipped after `1.5.0` |
| The version's tag does not exist yet | Stage, Release, Manage staged release (change version) | reusing a version that was already released |
| The branch's `pyproject.toml` matches its name | Release | a release whose package version differs from its tag |
| The release PR's checks passed on its current head | Release | shipping a commit that is not the latest tested candidate |
| The PR from `dev` into the staged release exists, and its checks passed on its current head | Stage (adding) | staging untested or unreviewed work |
| A clean sync's tests pass before it is resolved; otherwise it becomes a PR | Stage, Release (the sync's jobs) | an untested merge reaching `dev` or the staged release |
| The docs build with no warnings, and the package builds, installs and imports | `docs-build` and `package`, both part of the required `tests-passed` | a merge that breaks the docs or the package, found only when a release's docs fail to build on Read the Docs |
| A PR into `dev` edits no changelog file of an unreleased version | `branch-policy` | the copy of a draft on `dev` diverging from the staged release's, which would conflict at the next sync |
| A hotfix PR into `main` includes `docs/changelog/M.m.p.md` for its version | `branch-policy` | a hotfix release with no notes |
| The release has its own changelog file, and no other unreleased version's | Release | a release without notes, or a stale draft reaching `main` and the hosted docs |
| `main` is contained in the staged release | Release (staged release) | shipping a release that lacks a hotfix |
| `main` is contained in `dev` | Stage (new release) | staging a release that lacks a hotfix, after an abandoned staged release had received one |
| No open sync into a branch the action reads or writes | Stage, Release, Manage staged release (change version) | building on a branch that is missing changes, and spurious conflicts later |
| Squashing `dev` into the staged release must not conflict | Stage (adding) | resolving conflicts on a mainline; Stage opens a sync for the conflict instead |
| The version is typed to confirm | Manage staged release (abandon) | abandoning a staged release by accident |
| The sync branch has no conflict markers, its merges have the expected parents, and CI passed on its head | Resolve Sync Branch | resolving a half-fixed or wrongly built sync, or one that carries anything beyond the move it records |
| The version line is resolved automatically only when it is the only conflict | the sync builder | the bot deciding a real conflict |
| A candidate is tagged only on the current tip of a staged release or hotfix branch, and only while its version is unreleased | CD | candidate tags on stale commits, or on a version that has already shipped |
| The version's branch has an open PR into `main` | Release | shipping a head that CI never ran on as a PR |
| A release is tagged and published only from a commit that merged a release PR | CD | a tag or GitHub Release for `main`'s first commit, which Migration creates by hand |
| Actions run one at a time, never force-push, and recompute if a branch moved | all actions | races between actions and people, and rewritten history |

### The GitHub App

The bot is a GitHub App named **`frlab-bot`**: an identity registered under
the repository owner's account, installable only on that account, and
installed only on this repository. Its actions show as `frlab-bot[bot]`.

| Setting | Value |
|---|---|
| Repository permissions | Contents, Pull requests, Issues, Checks and Workflows: read and write. Metadata: read. Nothing else, Administration in particular |
| Webhook | off: it receives nothing, and no server is involved |
| OAuth and device flow | off: it acts only as itself |
| Credentials | the App's Client ID (it starts with `Iv`; not secret) in the Actions variable `RELEASE_BOT_CLIENT_ID`, and the private key in the Actions secret `RELEASE_BOT_PRIVATE_KEY` |

Issues access is needed because PR labels and comments go through the issues
API. Workflows access is needed because GitHub refuses any push that changes
`.github/workflows/` without it, and Stage and Release push such changes.

The workflows exchange the ID and key for a token that expires within an hour,
using `actions/create-github-app-token`. If the key is ever exposed, generate a
new one on the App's page, update the secret, and delete the old key.

The repository's Actions settings complete the setup:

- the built-in token is read-only by default;
- Actions may not create or approve pull requests;
- fork PR workflows need approval for all external contributors (see
  [Workflow security](#workflow-security));
- an Actions event policy allows `pull_request_target`, which CI runs on;
- an environment named `external-pr`, with the maintainers as required
  reviewers and no secrets, holds a fork's CI until one approves.

The default `GITHUB_TOKEN` cannot do this job, for two reasons:

- **Nothing it does triggers other workflows.** GitHub does this to prevent
  loops. Sync PRs opened with it would never run CI, and their required checks
  would never report.
- **It cannot be put on a ruleset's bypass list**, and the App must bypass
  rulesets to update `main`, create test and sync branches and tags, and push
  merge commits.

### Workflows

| Workflow | Trigger | Purpose |
|---|---|---|
| `ci.yml` (CI) | every PR (`pull_request_target`); called by Stage and Release on a clean sync | `branch-policy` first, then the tests, `quality`, `docs-build`, `package`, and `tests-passed`; `who-merges` alongside. No secrets |
| `cd.yml` (CD) | push to `test/**`, `hotfix/**` and `main` | on a staged release or hotfix: tags the new tip as the next `-rcN`. On `main`, where every push is a release: a job without the key builds the files, then a job tags and publishes the release |
| `stage.yml` | manual; inputs: version, commit | Stage, with jobs inside its run that test its sync and resolve it |
| `release.yml` | manual; input: version, required | Release: release, test the sync, resolve the sync |
| `manage-staged-release.yml` | manual; inputs: operation, version | Manage staged release |
| `resolve-sync-branch.yml` | manual only | Resolve Sync Branch |

The four actions share one `concurrency` group, so only one of them runs at a
time. CD runs one at a time per branch, in a group of its own: a group holds
only one waiting run, so sharing the actions' group could drop a waiting
publish. The sync-building logic lives in one script under `.github/scripts/`,
shared by all four actions. The actions never force-push. If a person's squash
moves a branch while an action runs, the push is refused, and the action
recomputes on the new tip.

Every run is named for what it does and where, so runs side by side in the
Actions list can be told apart:

| Run | Name |
|---|---|
| CI on a PR | `CI (feature/x → dev)` |
| CD on a staged release or hotfix | `CD: candidate (test/1.5.0) · Sync: Release 1.4.1 -> test/1.5.0` |
| CD on `main` | `CD: release (main) · Release 1.5.0 (#42)` |
| an action | its name and input, such as `Stage 1.5.0` or `Release 1.5.0` |

A CD run's name ends with the pushed commit's message, which says what caused
the push. The bot's commits are named for what they do, so a candidate made by
a sync, by Stage or by a version change can be told apart from one pushed by a
person.

For one Stage of a new release, the Actions list shows:
- the Stage run, which holds the testing and resolving of its sync as jobs;
- `CD: candidate (test/1.5.0) · Draft release notes for 1.5.0`, which tags
  `-rc1`.

CI joins them when you open the release PR, as `CI (test/1.5.0 → main)`.

Each kind of run uses its own copy of its workflow file:

- Manually run workflows use the copy on the default branch, `main`, so the
  release machinery that runs is always the released version. A change to it
  on `dev` takes effect at the next release.
- CI uses the default branch's copy of `ci.yml`, and its policy job the
  default branch's copy of the tooling, whatever the PR changes.
- CD uses the copy on the branch that was pushed.

### Workflow security

The repository is public, so anyone can open a PR from a fork, and some
workflows hold the App's key. GitHub runs workflows in two kinds of context:

- **Unprivileged:** the `pull_request` trigger. For a PR from a fork it gets
  no secrets and a read-only token. No workflow here uses it.
- **Privileged:** `pull_request_target`, `workflow_run`, `push`, and manual
  runs. These can reach secrets and write access. CI is the only workflow
  that runs on PRs, on `pull_request_target`, and it takes neither (see
  [Checks](#checks)). No workflow uses `workflow_run`.

The known attack on this setup, called a "pwn request", is any way of making a
privileged workflow act on a PR author's choices. It has three routes, and
each is closed by a rule:

| Route | How it works | Rule |
|---|---|---|
| Running the PR's code | A privileged workflow checks out a PR and installs, builds, tests or imports it, so the attacker's code runs with the key. | No job that runs a PR's code can reach a secret or write anything: CI's code checks run it with no secrets and a read-only token, which `test_ci_workflow.py` enforces. No job holding the App's key runs code from a branch a PR can write to. `branch-policy` reads the PR's branches, commits and `pyproject.toml` as git objects, parses them as data, and never checks out the PR's files. |
| Command injection through event text | A PR title or branch name written into a `run:` script with `${{ … }}` is executed by the shell. Git allows `$`, `(`, `)`, `;` and `|` in branch names, and a fork's names are not limited by this repository's rulesets, so `feature/$(curl …)` can arrive in a PR. | Event text never appears inside `${{ … }}` in a script. It reaches scripts only as environment variables, read by Python as data. `branch-policy` also rejects branch names containing anything but letters, digits, `.`, `_`, `-` and `/`. |
| Trusting what a PR's run produced | A privileged workflow uses a cache or artifact written by a PR's run, or acts on a `workflow_run` event that a fork's PR triggered. A fork can name its branch `test/1.4.0`. | Jobs holding the key use no caches, and download no artifacts except those their own run built; no workflow is triggered by `workflow_run`. CI's runs on PRs can only read the default branch's cache, never write it. CD runs on `push`, and a fork cannot push to this repository's branches: a fork's `test/1.4.0` lives in the fork. |

**CD and who can run it.** A push runs the pushed branch's own copy of
`cd.yml`, with the App's key available. So anyone who can push a `test/` or
`hotfix/` branch here can run code of their choosing with the key. Those are
the people with write access, who can already push branches and edit
workflows, so CD gives them nothing new. Forks are not among them. The rule
that keeps the key safe from PRs is therefore unchanged: no privileged context
runs code that someone without write access chose.

Further layers, so that a single mistake does not expose the key:

- **The key stays away from code it should not meet.**
  - CI holds no bot key, and no secret of any kind. `branch-policy` reads the
    PR as data, and its run's own token can only read the repository and pull
    requests, and write checks.
  - CD builds the wheel and sdist in a job without the key, and the
    publishing job only attaches the built files.
  - When Stage or Release tests a clean sync, the test jobs run the sync's
    code without the key. The resolving job that holds the key only pushes
    what they tested. The job that calls CI grants `checks: write` as well as
    read access, because GitHub refuses to start a run in which any job of a
    called workflow asks for more than its caller grants. That includes the
    policy job, which is skipped here. The code checks' own tokens still only
    read, and `test_ci_workflow.py` checks that every caller grants enough.
- **Narrow credentials.**
  - Every job declares minimal `permissions:` for its built-in token.
  - Each token minted from the App requests only the permissions that job
    needs.
  - `actions/checkout` runs with `persist-credentials: false`, so no token is
    left behind in `.git/config`.
- **Pinned actions.** Only GitHub's own actions are used (`actions/checkout`,
  `actions/setup-python`, `actions/create-github-app-token`,
  `actions/upload-artifact`, `actions/download-artifact`), pinned to commit
  hashes rather than version tags. A tag can be moved to point at different
  code; a commit hash cannot.
- **Checkout refuses fork code where it is unsafe.** `actions/checkout` (from
  v7) will not check out a fork's PR code in a `pull_request_target` or
  `workflow_run` workflow unless `allow-unsafe-pr-checkout` is set. Only CI's
  code checks set it, and only they may: everywhere else, GitHub itself backs
  the first rule above.
- **Required checks are pinned to GitHub Actions** as their source in the
  ruleset. They come from CI's jobs, defined by the default branch's
  `ci.yml`, and `who-merges` from `branch-policy`, which posts it with its
  run's own token. A fork could still add a workflow of its own, on the
  `pull_request` trigger, with a job named like a required check. Such a run
  never starts without a maintainer's approval:
- **Two approvals look alike; give only one.** GitHub offers two buttons on a
  fork's PR:
  - **"Review deployments"** on a CI run: CI's own `maintainer approval`
    job. Approve it once you have read the PR; it starts the code checks.
  - **"Approve and run workflows"**: GitHub's approval for `pull_request`
    runs, set in the repository's Actions settings to require approval for
    all external contributors. CI does not use that trigger, so this button
    only appears when the PR brings a workflow of its own. Never press it.

  GitHub's fork-approval setting does not cover `pull_request_target`, which
  is why CI has its own approval job. People with write access can already
  push branches and edit workflows, so for their PRs the checks guard
  against mistakes, not against them.

## Day to day

- **A feature or fix:**
  1. Branch from `dev` as `feature/<name>` or `bugfix/<name>`.
  2. Open a PR into `dev`. GitHub suggests `main`, the default branch, so
     change the base.
  3. Squash-merge it once its checks pass.
- **Staging a release:** run Stage with the version, for example `1.5.0`, and
  optionally a `dev` commit to stage from. CD tags the first candidate.
- **Fixing something in the staged release:**
  1. Branch from `test/1.5.0` as `testfix/<name>` (or `chore/<name>`).
  2. Open a PR into the staged release, and squash-merge it.

  The fix reaches `dev` when the release ships.
- **Adding newer `dev` work to the staged release:**
  1. Open a PR from `dev` into `test/1.5.0`, and review what it stages.
  2. Once its checks pass, run Stage with the version blank.

  Stage appends the newly staged PRs to the end of the release notes, for you
  to sort into place.
- **Curating the release notes:** edit `docs/changelog/1.5.0.md` in a
  `chore/` PR into the staged release. Write the highlights, reword lines, and
  drop noise.
- **Trying the current candidate:** install from the newest `-rcN` tag.
- **Shipping:**
  1. Open a PR from `test/1.5.0` into `main`, with any title.
  2. Once its checks pass, run Release with `1.5.0`.
- **Changing the staged release's version:** run Manage staged release,
  choosing *Change version*, with the new version.
- **Dropping the staged release:** run Manage staged release, choosing
  *Abandon*, with its version. Its test fixes are discarded; the run summary
  lists them.
- **A hotfix:**
  1. Branch from `main` as `hotfix/1.5.1`, set `version = "1.5.1"`, and make
     the fix.
  2. Write its notes in `docs/changelog/1.5.1.md`.
  3. Open a PR into `main`. Each push to the branch becomes a candidate,
     `v1.5.1-rcN`, and CI runs on the PR.
  4. Run Release with `1.5.1`.
- **A sync PR** (it conflicted, or failed its tests):
  1. Check out its branch and run the merge command it gives, or fix the
     failing tests.
  2. Commit and push.
  3. Once the PR's checks pass, run Resolve Sync Branch.

## Edge cases

- **A hotfix ships while a release is staged.** Its sync goes into the staged
  release, and Release for the staged release waits until the sync is resolved.
  This is automatic when the merge is clean, apart from the version line, which
  the bot resolves.
- **A release ships while a hotfix PR is open.** The hotfix's version may now
  be lower than `main`'s (it was `1.4.1`, and `main` is at `1.5.0`). Release
  refuses it. Rename the branch (GitHub keeps the PR attached), set the new
  version, and update the branch from `main`. Its candidates start again from
  `-rc1` under the new version.
- **Two hotfixes at once.** The branch name is the version, so the second one
  takes the next patch number after the first is released.
- **A fix made on `dev` that the staged release also needs.** Either stage
  `dev` in (a PR from `dev` into the staged release, then Stage), or make the
  fix as a `testfix/` instead.
- **Only the latest release line gets hotfixes.** There is one `main`, so
  `1.4.x` stops receiving fixes once `1.5.0` ships.
- **A staged release that turns out to be major.** Change its version with
  Manage staged release. Its test fixes carry over; its candidate numbering
  restarts under the new version.
- **Open PRs into an abandoned staged release** are closed. Their branches
  started from the test branch, so they carry its commits, which `dev` doesn't
  have. Re-opening the same branch against `dev` therefore fails the
  branch-start rule. To keep the work, start a new branch from `dev` and
  cherry-pick the PR's own commits onto it.
- **Dependabot and other bots** create branches with their own prefixes. Add
  their pattern to the allowed list, or leave them disabled.
- **Required reviews.** A sole maintainer cannot approve their own PR, so
  require zero approvals; the required checks still apply. Raise the count when
  there are other maintainers.

## Migration

`master` is left exactly as it is for now, so that clients pulling it are not
disrupted, and will be deleted later. `main` is created alongside it.

1. **Build the tooling** in one PR into `dev`:
   - the shared scripts and their tests;
   - the workflows and the rulesets, as JSON;
   - the Changelog page in the docs;
   - a PR template;
   - `__version__`, read with `importlib.metadata.version("frlab")`, so
     `pyproject.toml` stays the only place the version is written.
2. **Rehearse** every flow in this document in a throwaway private repository,
   then delete it. Rulesets are not available on a free private repository,
   so the rehearsal covers the actions and checks. The rulesets are checked on
   this repository when they are applied, before the first Stage.
3. **Configure this repository:**
   - create and install the GitHub App;
   - create `main` at `master`'s tip, so it shares `master`'s history;
   - apply the repository settings and rulesets;
   - add an Actions event policy that allows `pull_request_target`. From
     December 2, 2026, GitHub blocks it in public repositories without one,
     and CI would never run;
   - create the `external-pr` environment, with yourself as its required
     reviewer and no secrets;
   - create the `open-sync` and `breaking` labels;
   - temporarily make `dev` the default branch. GitHub only runs a
     manually triggered workflow whose file is on the default branch, and
     `main` has none until the first release.
4. **First release:** run Stage with `0.1.0`, test the candidates, then run
   Release. The release commit carries `cd.yml`, and a push runs the pushed
   commit's copy, so CD tags and publishes `v0.1.0` as usual.
   - There is no previous release, so the draft starts from the template with
     no PR lines. Write the notes by hand in a `chore/` PR.
5. **Cut over:** make `main` the default branch, and stop running CI on
   `master`. Later, announce a date, then delete `master`.
