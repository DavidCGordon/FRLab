# Ship a hotfix

1. Choose the version: the next patch of the latest release. After `0.4.0`, it
   is `0.4.1`.
2. Create the branch from `main`:
   ```bash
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
   ```bash
   git tag v0.4.1-rc1 origin/hotfix/0.4.1
   git push origin v0.4.1-rc1
   ```
   Nothing publishes a candidate, and no tag can be moved or deleted once
   pushed. The tag does start Benchmark, which benchmarks the hotfix against
   the release before (see [Benchmarks](Benchmarks.md)), so tagging one is
   also how to get a hotfix benchmarked before it ships. The copy of
   `benchmark.yml` that runs is the tagged commit's, and hotfix branches take
   pushes directly, so before tagging, check what the branch changes under
   `.github/`. Otherwise, testers install the hotfix by its commit (see
   [Versions](Releasing.md#versions)).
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
[How do I abandon the staged release?](Problems%20and%20Questions.md).
