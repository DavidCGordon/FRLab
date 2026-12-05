<!--
Where this PR goes (docs/Branch and Release Policy.md):
  feature/, bugfix/, chore/  -> dev   (GitHub suggests main; change the base to dev)
  testfix/, chore/           -> the test branch, test/M.m.0
  test/M.m.0, hotfix/M.m.p   -> main, titled "Release M.m.p"
  sync/<source>-to-<dest>    -> its destination, to resolve a conflict between mainlines
Start your branch from the branch it merges into. Merge with the button the
merge-policy check names: "Squash and merge" for a side branch, "Create a merge
commit" for a mainline, sync/ or repair/ branch.
-->

## What and why

## Release notes

<!--
This PR's title is its line in the list of PRs a release brings in. Add the
`breaking` label if it breaks the API. Write "Fixes #N" here to close an issue
when the change is released.
-->
