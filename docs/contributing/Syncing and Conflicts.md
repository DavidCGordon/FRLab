# Syncing and conflicts

## PRs from main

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

## Resolve a conflict between mainlines

A PR from one mainline into another conflicts when both edited the same lines
since they last shared history. For example, a test fix and a later `dev`
change both edited one function, and the release now comes back into `dev`.

Do not use GitHub's **Resolve conflicts** button on such a PR. Its head is a
mainline, and the button would commit to it, which the rulesets refuse.
Resolve it on a `sync/` branch instead:

1. Create the branch from the **destination**, named for the move, and merge
   the **source** into it:
   ```bash
   git fetch origin
   git switch -c sync/main-to-dev --no-track origin/dev
   git merge origin/main
   ```
   For `dev` into a staged release: `sync/dev-to-0.4.0` from `origin/test/0.4.0`,
   merging `origin/dev`. For `main` into a staged release: `sync/main-to-0.4.0`
   from `origin/test/0.4.0`, merging `origin/main`.
2. Fix the conflicts, then commit and push:
   ```bash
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
[CI: checks on every PR](CI%20Checks.md)).

## Which merge button to use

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
