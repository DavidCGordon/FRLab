# Why the rules are what they are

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

**Why is benchmarking a workflow of its own?**
So that it can start from tags, as Publish does, without being part of
anything that matters more. A benchmark run takes about 110 minutes. Inside CD it
would keep CD busy for its branch that long: CD handles one push per branch at
a time, and GitHub keeps only one run waiting, so a third merge would cancel
the second's run, and with it a candidate tag and a branch's cleanup. Inside
Publish it would stretch what Publish is for, which is publishing releases.
On its own, started by the tags CD pushes, it runs after CD's run has
finished and beside Publish's, and the worst a failure can do is leave one
tag without results.
