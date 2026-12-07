<!--
In history: only the title, as the commit "Title (#N)" on dev or the test
branch, and in main's history once the release ships. Nothing below reaches git.

Title: imperative, no period, about 65 characters at most.
- feature/, bugfix/, testfix/: what changes for someone using FRLab
  ("Add …", "Fix …"). It is also this change's line in the release notes.
- chore/: what changes for someone working on FRLab ("Pin ruff to 0.9.4").
-->

## Why

<!-- The problem or the motivation, in a sentence or two. -->

## Review notes

<!-- What a reviewer can't see from the title and the diff. Delete this section if there is nothing. -->

Fixes #
<!--
One "Fixes #N" line per issue this resolves: CD closes it when the release ships. Delete the line if none.
Breaks the API? Add the `breaking` label and a "## Migration" section: what breaks, and how to move to the new API.
testfix/: also add your line under ### Fixes in docs/changelog/M.m.0.md, in this PR.
-->
