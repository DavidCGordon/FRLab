# Make a change

1. Create a side branch from `dev`:
   ```bash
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

## PR titles, descriptions and templates

Every commit a PR makes on a mainline is its title and number, `Title (#N)`,
and nothing else; the repository's default commit messages are set so (see
[Repository setup](Repository%20Setup.md)). So the title is the history, and the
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
| `.github/PULL_REQUEST_TEMPLATE/bring-in.md` | `dev` into a test branch | the link in [Bring in later work from `dev`](Releasing.md#3-bring-in-later-work-from-dev) |
| `.github/PULL_REQUEST_TEMPLATE/release.md` | a test branch into `main` | the link in [Ship it](Releasing.md#6-ship-it), which also fills in the title |
| `.github/PULL_REQUEST_TEMPLATE/hotfix.md` | a hotfix into `main` | the link in [Ship a hotfix](Hotfixes.md), which also fills in the title |
| `.github/PULL_REQUEST_TEMPLATE/sync.md` | a `sync/` branch | the link in [Resolve a conflict between mainlines](Syncing%20and%20Conflicts.md#resolve-a-conflict-between-mainlines) |

GitHub has no chooser for PR templates: a named one is used only when the
PR is opened from a link ending `?expand=1&template=<file>`. GitHub reads
templates from `main`, so a change to one takes effect with the next release
or hotfix.

**Run names.** The Actions tab names each run for what started it:
`CI: feature/x -> dev` for a PR (CD's PRs from `main` show their title, such as
`CI: Sync release 0.4.1 -> dev`), `CD: Release 0.4.0 (#20)` for a push, which
shows the pushed commit, `CD: test/0.4.0 (created)` for a test branch's
creation, and `Publish: v0.4.0`.
