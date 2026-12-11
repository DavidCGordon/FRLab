# Release a version

A release goes through six steps. Steps 3 to 5 can repeat and happen in any
order; step 3 is needed only when later work from `dev` must join the release.

## 1. Start the release

1. Choose the version. It has the form `M.m.0` and is higher than the latest
   release. After `0.3.1`, choose `0.4.0` or `1.0.0`.
2. Create the test branch at `dev`'s tip, and push it as it is:
   ```bash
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
   [PRs from main](Syncing%20and%20Conflicts.md#prs-from-main)). Otherwise the push merged no PR, and CD
   does nothing.

Nothing checks the branch when you create it. Every PR into it is checked
instead (see [CI: checks on every PR](CI%20Checks.md)), and fails if:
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

## 2. Start the notes

The branch's name is the release's version: nothing else sets it (see
[Versions](#versions)).

1. Create a side branch from the test branch:
   ```bash
   git fetch origin
   git switch -c chore/notes-0.4.0 --no-track origin/test/0.4.0
   ```
2. Create `docs/changelog/0.4.0.md` from this template:
   ```markdown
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

## 3. Bring in later work from `dev`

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
[Resolve a conflict between mainlines](Syncing%20and%20Conflicts.md#resolve-a-conflict-between-mainlines).

## 4. Fix problems and edit the notes

For a fix:

1. Create a side branch from the test branch:
   ```bash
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

## 5. Try a candidate

Every change to the test branch gets a candidate tag: `v0.4.0-rc1`,
`v0.4.0-rc2`, and so on. Candidates are not published to PyPI; install one by
its tag:
```bash
pip install "frlab @ git+https://github.com/DavidCGordon/FRLab@v0.4.0-rc2"
```
It reports its version as `0.4.0rc2`.

Each candidate is also benchmarked: its tag starts a run of the workflow
Benchmark, **Benchmark: v0.4.0-rc2** in the Actions tab, whose summary
compares the candidate's speed with the latest release before 0.4.0, and
whose artifact `benchmarks` holds the results. A regression found there can
still be fixed before the release ships. See [Benchmarks](Benchmarks.md).

## 6. Ship it

1. Open a PR with base `main` and compare `test/0.4.0`, from
   `https://github.com/DavidCGordon/FRLab/compare/main...test/0.4.0?expand=1&template=release.md&title=Release+0.4.0`,
   which titles it `Release 0.4.0` and fills in the release checklist. Its
   `branch-policy` summary lists the PRs the release holds, to check the notes
   against.
2. When the checks pass, use **Create a merge commit**.
3. **(CD)** On the push to `main`:
   - tags the merge commit `v0.4.0`;
   - opens a PR from `main` into `dev` (see [PRs from main](Syncing%20and%20Conflicts.md#prs-from-main));
   - closes any PRs still open into `test/0.4.0`. The branch stays, as it was
     released, and takes no more changes.
4. **(Publish)** On the tag `v0.4.0` (see [Publishing](CD%20and%20Publishing.md#publishing)):
   - builds the package, which takes its version from the tag;
   - publishes a GitHub Release, `FRLab 0.4.0`, with `docs/changelog/0.4.0.md`
     as its text, less its `# 0.4.0` heading, and the built package attached,
     and closes the issues named by `Fixes #N` in the descriptions of the PRs
     that the release contains;
   - uploads the package to PyPI.

If GitHub says the release PR's branch is out of date, a hotfix reached `main`
after the test branch was created. Merge the PR from `main` into the test
branch first.

## Versions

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
  version, see [Problems and questions](Problems%20and%20Questions.md).

**Installing**

| What | Command |
|---|---|
| the latest release | `pip install frlab` |
| a release | `pip install frlab==0.4.0` |
| a candidate | `pip install "frlab @ git+https://github.com/DavidCGordon/FRLab@v0.4.0-rc2"` |
| any commit | `pip install "frlab @ git+https://github.com/DavidCGordon/FRLab@<commit>"` |

## Release notes

- Each version has one file: `docs/changelog/M.m.p.md`.
- A release's notes are written on its test branch. A hotfix's notes are
  written on its hotfix branch.
- People write the notes. The `branch-policy` summary on every PR into a test
  branch lists the PRs the release holds, to copy from (see
  [CI: checks on every PR](CI%20Checks.md)). A test fix writes its own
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

## Tags and candidates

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
