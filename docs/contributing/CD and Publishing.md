# CD and publishing

## CD: what happens on a push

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
   `dev` lacked a release (see [PRs from main](Syncing%20and%20Conflicts.md#prs-from-main)).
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

### Which copy runs

GitHub runs a different copy of a workflow file depending on what starts it:

| Workflow | Started by | The copy of the file that runs |
|---|---|---|
| CI | a PR (`pull_request_target`) | `main`'s, whatever the PR's base |
| CD | a push to `dev`, a test branch or `main` | the pushed commit's |
| Publish | a release tag | the tagged commit's, which is on `main` |
| Benchmark | a release or candidate tag | the tagged commit's: on `main`, on a test branch, or, for a candidate an admin tagged by hand, on a hotfix branch |

So every copy that runs arrived through a merged PR, except a hand-tagged
hotfix candidate's Benchmark, which an admin chose to start. CD runs only on branches
that take changes through PRs, and holds the App's key only there; it does
not run on hotfix branches, because people push to those directly, and a copy
of `cd.yml` edited on one would otherwise run with the key. Publish runs only
for release tags, which only CD creates, on commits of `main`. CD's jobs also
check out `main` and run `main`'s copy of the tooling.

A change to CI, or to the tooling, takes effect when it reaches `main`, with
the next release; one that cannot wait ships as a hotfix. Anyone with write
access can still merge their own PR that changes a workflow: requiring reviews
is what narrows that further.

## Publishing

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
   [Repository setup](Repository%20Setup.md)). PyPI never accepts the same version
   twice, so a rerun skips files already there.

Publish holds no secret. Candidates, whether CD tagged them on a test branch or
an admin tagged them by hand on a hotfix branch, are never published: install
one by its tag.

## Benchmarking

The workflow **Benchmark** (`benchmark.yml`) starts for every release tag and
every candidate tag: whatever CD tags, and any hotfix candidate an admin tags
by hand. It builds a wheel from the tagged commit, times it on the library's
main workloads, and compares the results with the release before. The report
is the run's summary, and the results are its artifact `benchmarks`, kept for
90 days. It takes about 110 minutes, holds no secret, can only read, and
publishes nothing.

Nothing waits for it: CD's run has finished by the time a candidate's
benchmark starts, and Publish runs beside a release's. A benchmark that fails
or hangs fails only its own run, and each tag gets a run of its own. See
[Benchmarks](Benchmarks.md).

## Documentation site

- The documentation site is built only from release tags. Nothing from `dev` or
  a test branch is published.
- The site opens at `stable`, the newest release.
- Each release has its own version of the site, in the version menu.
- Candidate tags can build hidden versions, reachable only by link, for checking
  a release's documentation before it ships.
- Every PR builds the documentation with warnings treated as errors, so a
  release's documentation always builds.

The Read the Docs settings that do this are in
[Repository setup](Repository%20Setup.md).
