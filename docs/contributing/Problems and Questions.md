# Problems and questions

**I squashed a PR that needed a merge commit.**
CD opens `Repair the squash merge of #N` and merges it once its checks pass. You do
nothing. Tags, the PR from `main`, and the branch's clean-up wait until it has
merged.

**I merged a side branch with a merge commit instead of squashing.**
Nothing breaks. The mainline's history has the branch's individual commits.

**A PR from `main` (or my PR from `dev`) has conflicts.**
Resolve them on a `sync/` branch; see
[Resolve a conflict between mainlines](Syncing%20and%20Conflicts.md#resolve-a-conflict-between-mainlines).

**What version is my install?**
Run `python -c "import FRLab; print(FRLab.__version__)"`. A release or candidate
shows exactly its version; anything else shows the release it follows and its
commit, such as `0.4.0+g0195616` (see [Versions](Releasing.md#versions)).

**My release PR says its branch is out of date.**
A hotfix reached `main` after the test branch was created. Merge the PR from
`main` into the test branch, resolving it on a `sync/` branch if it conflicts.
CD opens that PR when the hotfix ships, and when a test branch is created from
a `dev` that lacks a release.

**Every PR into my new test branch fails.**
The branch breaks a rule in [Start the release](Releasing.md#1-start-the-release), and the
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
[Ship a hotfix](Hotfixes.md). Testers install it by that tag. It is never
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
