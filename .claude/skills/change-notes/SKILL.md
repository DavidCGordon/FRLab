---
name: change-notes
description: Write the change notes a change needs at its point in the release cycle, and tell the user what was written. Use before committing on, or opening a PR from, any side branch (feature/, bugfix/, chore/, testfix/, hotfix/); when starting a release's test branch; after later dev work is brought into a test branch; and when preparing a release PR into main. Covers docs/changelog/M.m.p.md and the PR title and description that feed it.
---

# Change Notes

Every change gets its notes at the step of the release cycle where the policy
puts them, and nowhere else, and the user is told what was written. This is
not optional: run it whenever you finish a change on a side branch, even if
nobody mentioned notes. If you decide a change needs no notes, say so and why.

Notes are batched per release: they are written only on a test branch or a
hotfix branch. Work bound for `dev` gets no notes of its own; a `feature/` or
`bugfix/` PR only supplies the title, label and `Fixes #N` they are later
written from. Commits on a mainline are only `Title (#N)`, so the PR title is
also the change's line in history ("PR titles, descriptions and templates" in
`docs/contributing/Making a Change.md`).

The rules come from the pages of `docs/contributing/`: `Releasing.md` (the
release steps and "Release notes"), `Hotfixes.md`, and `CI Checks.md` ("What
`branch-policy` checks"), and
`branch-policy` enforces the file rules on every PR
(`.github/scripts/release_tools/changelog.py` and `policy.py`). This skill
makes sure the notes are written when the change is made, rather than found
missing when the PR fails.

## 1. Locate the change

```bash
git fetch origin --tags
git branch --show-current
git tag --list 'v*' --sort=-v:refname | grep -v -- '-rc' | head -1   # the latest release
```

- The branch prefix says where the change goes: see the table in step 2.
- A test branch `test/M.m.0` is **staged** while `vM.m.0` has no tag.
- A notes file `docs/changelog/M.m.p.md` is **unreleased** while `vM.m.p` has
  no tag. Unreleased notes are drafts; released ones were published as they
  stood, so do not edit them unless the user asks.

On `dev`, a test branch or `main` itself, stop: nobody commits to a mainline.
Make a side branch first (see `docs/contributing/Making a Change.md`).

## 2. Write the notes where they belong

| Branch | Where the notes go | What to write |
|---|---|---|
| `feature/`, `bugfix/` into `dev` | **No notes.** Notes are batched: they are written on the test branch once the release is staged. **Never** touch `docs/changelog/`: `branch-policy` rejects a PR into `dev` that adds or edits an unreleased version's notes. What this PR supplies is the material they are written from: its **title**, its `breaking` label, and its description (`.github/pull_request_template.md`). | Title: imperative, what changes for a user of the library ("Add …", "Fix …"), no trailing period, no PR number (the merge adds `(#N)`), about 65 characters at most; it is the commit in history and the line in the notes. Description: **Why**, and `Fixes #N` for each issue it closes; for an API break, a `## Migration` section saying what breaks and how to migrate, and the `breaking` label. |
| `chore/` into `dev` | None, and nothing feeds them: the `branch-policy` summary lists only `feature/`, `bugfix/` and `testfix/` PRs, and breaking ones. | A clear title anyway, saying what changes for someone working on FRLab; it is the commit in history. |
| `chore/notes-M.m.0`, starting a release | Create `docs/changelog/M.m.0.md` from the template (below), exactly. Delete every other notes file whose version has no tag: it is left over from an abandoned release. Optionally fill `## Changes` from this PR's `branch-policy` run summary, which lists the PRs the release holds. | The template, titled `Start the M.m.0 release notes`. |
| `testfix/` into `test/M.m.0` | `docs/changelog/M.m.0.md`, under `### Fixes`, in the testfix PR itself (a PR into the test branch may edit its notes), or in a separate `chore/` PR if the user prefers. | A test fix is a bug fix found while the release is staged: title it like a `bugfix/`, and add one line for it, with `(#N)` once the PR exists. |
| `chore/` into `test/M.m.0`, writing the notes | `docs/changelog/M.m.0.md` | The PRs listed in the `branch-policy` run summary of any PR into the test branch, which is the whole release so far: breaking changes first, then features, then fixes, each `- Title (#N)`. Reword lines so they read well, and write or update **Highlights**. |
| other `chore/` into `test/M.m.0` | Usually none. | A line only if a user of the release would notice the change, such as a new dependency floor. |
| `hotfix/M.m.p` into `main` | `docs/changelog/M.m.p.md`, on the hotfix branch. **Required**: the release PR fails without it. | The template with the version, Highlights in one sentence, and the fix under `### Fixes`. |
| `test/M.m.0` or `hotfix/M.m.p` into `main` (the release PR) | No new notes. Check them. | The version's file exists, its Highlights are written (`branch-policy` fails while the template's placeholder is there), it covers every PR in the release PR's `branch-policy` summary, and no other unreleased version's notes are on the branch. Report anything missing; fix it in a `chore/` PR into the test branch, or on the hotfix branch. |
| `sync/`, `repair/`, a PR from `main` | None. | The notes arrive with the release. |

**The template**, as `changelog.template` gives it:

```markdown
# M.m.p

## Highlights

<!-- Summarize this release here. -->

## Changes
```

**Under `## Changes`**, group lines with the same section titles the
`branch-policy` summary uses, so a pasted block fits: `### Breaking changes`,
`### Features`, `### Fixes`, each line `- Title (#N)`, each section only if it
lists something. The summary's own `## PRs in this release` heading is not
pasted. If the file already has another structure, follow it.

**Listing the release's PRs without the run summary.** Each commit subject in
`git log --format=%s origin/main..origin/test/M.m.0` ends `(#N)`; `gh pr view N
--json title,headRefName,labels` gives the title, the kind (its branch prefix)
and whether it is labelled `breaking`. List `feature/`, `bugfix/` and
`testfix/` PRs, and any PR labelled `breaking`.

Never invent an issue or PR number, and never write notes on `dev` or `main`.

## 3. Tell the user

End your final message with a **Change notes** line saying what you wrote and
where, or why there was nothing to write. For example:

- **Change notes:** added `- Fix the period of degenerate CMPRs (#57)` under
  Fixes in `docs/changelog/0.4.0.md`.
- **Change notes:** none yet: this `feature/` PR goes to `dev`, and its line is
  written on the test branch from the PR title, "Add a SAT encoding for
  majority gates". The description has `Fixes #12`. Not breaking.
- **Change notes:** none: a `chore/` PR into `dev` does not appear in the
  release notes.
- **Change notes:** created `docs/changelog/0.1.1.md` for the hotfix; the
  Highlights still need your one-line summary.
- **Change notes:** none: this is a sync PR, and its notes arrive with the
  release.

If you have not opened the PR yourself, still give the title to use, so the
user has it when they open the PR.
