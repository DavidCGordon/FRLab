# Repository setup

For maintainers, done once.

**Settings**

- `main` is the default branch.
- Allow squash merging and merge commits. Turn off rebase merging.
- Allow auto-merge. CD turns it on for PRs from `main` and for repair PRs.
- Default commit message, for squash merging and for merge commits alike:
  **Pull request title**. Every commit a PR makes is then `Title (#N)` (see
  [PR titles, descriptions and templates](Making%20a%20Change.md#pr-titles-descriptions-and-templates)).
  CD's auto-merges name their message themselves.
- Turn off automatic deletion of head branches. GitHub's would delete a test
  branch when its release merges. CD deletes side branches itself, and never
  deletes a mainline.
- Require approval to run workflows for all external contributors.
- Add an Actions event policy that allows `pull_request_target`. Since
  2 December 2026, GitHub blocks that trigger in public repositories without
  one, and CI would never run.
- Create the label `breaking`.
- Create an environment `external-pr`, with maintainers as required reviewers
  and no secrets.

**Rulesets**

Eight rulesets, one file each in `.github/rulesets/`, enforce the policy on
GitHub's side. Each row gives the ruleset's name as GitHub shows it.

| Ruleset (file) | Applies to | What it does | Who may bypass it |
|---|---|---|---|
| Main (`main.json`) | `main` | Changes only through a PR, merged with a squash or a merge commit, once `branch-policy` and `tests-passed` pass and the PR is up to date with `main`. No deletion, no force-push. | nobody |
| Dev (`dev.json`) | `dev` | The same, except that a PR need not be up to date with `dev`. | nobody |
| Test branches (`test-branches.json`) | `test/**` | The same as `dev`, but the required checks are not enforced on the push that creates the branch, and the branch may be deleted: anyone with write access creates and deletes test branches. No force-push. | nobody |
| Repair branches: only CD creates them (`repair-branches.json`) | `repair/**` | Only the App may create one. | the App |
| Branch names (`branch-names.json`) | every branch except `main`, `dev`, and the prefixes `test/`, `sync/`, `repair/`, `feature/`, `bugfix/`, `chore/`, `testfix/`, `hotfix/` | No branch of any other name can be created. | nobody |
| Release tags: only CD creates them (`version-tags.json`) | `v*` tags, except `v*-rc*` | Only the App may create a release tag. Pushing one starts Publish, so no person can publish by hand. | the App |
| Candidate tags: CD, or an admin by hand (`candidate-tags.json`) | `v*-rc*` tags | Only the App and repository admins may create a candidate tag; admins do so to share a hotfix for testing (see [Ship a hotfix](Hotfixes.md)). | the App, admins |
| Version tags: never moved or deleted (`version-tags-fixed.json`) | every `v*` tag | No tag may be moved or deleted once pushed. | nobody |

Required checks: `branch-policy`, `tests-passed`, accepted only from GitHub
Actions. `merge-policy` only informs. A mainline's required checks are also
what GitHub's auto-merge waits for: without the `main`, `dev` and test-branch
rulesets, GitHub refuses to turn auto-merge on ("Protected branch rules not
configured for this branch"), and CD's sync job warns instead.

A bypass covers every rule in its ruleset, which is why creating a tag and
moving or deleting one are separate rulesets: the App may create release tags,
but nobody, the App included, may move or delete one, so even a leaked key
cannot repoint a release at different code. Likewise the App bypasses only the
rules for creating `v*` tags and `repair/` branches, and admins only the one for
creating candidate tags. CD never pushes to `dev`, a test branch or `main`, and
never deletes a test branch, so a leaked key cannot change or remove them.

To apply them, the files name the App by the placeholder `BOT_APP_ID`, and
`.github/scripts/apply_rulesets.py` fills in the App's numeric **App ID**, from
the App's settings page (not its Client ID, `Iv…`, which CD uses to mint
tokens):

- `python .github/scripts/apply_rulesets.py OWNER/REPO APP_ID --write DIR`
  writes the filled-in files to `DIR`, outside the clone. Import each under
  Settings → Rules → Rulesets → New ruleset → Import a ruleset, as **Active**.
- `python .github/scripts/apply_rulesets.py OWNER/REPO APP_ID --apply` creates
  or updates them directly, with the GitHub CLI signed in as an admin.

Commit only the placeholder files: `test_rulesets.py` checks them, and GitHub
keeps the applied copies. After a ruleset file changes, apply it again.

**The GitHub App**

The App `frlab-bot` gives CD an identity of its own. GitHub does not run CI on
PRs that a workflow opens with its built-in token, so PRs from `main` opened
that way could never be merged. The App's private key is a repository secret,
and its Client ID a repository variable. It needs read and write access to
contents, pull requests, issues, and workflows (a repair can record changes to
workflow files). It never pushes to `dev`, a test branch, or `main`.

**PyPI**

Publish uploads with PyPI's trusted publishing: PyPI trusts this repository's
`publish.yml` directly, through GitHub's short-lived identity tokens, so there
is no PyPI password or API token to store.

- On PyPI, add a trusted publisher for the project `frlab`: this repository's
  owner and name, exactly as GitHub shows them (PyPI compares both exactly),
  the workflow `publish.yml`, and the environment `pypi`. A project that does
  not exist yet can be registered this way as a "pending" publisher.
- Create an environment `pypi` in this repository, and limit its deployment
  branches and tags to tags matching `v*`. Only Publish's `pypi` job uses it,
  and only that job may request an identity token.
- Set the repository variable `PYPI_PUBLISHING` to `true`. Until it is set,
  Publish's `pypi` job is skipped: the GitHub Release is still published, and
  nothing reaches PyPI.

**Read the Docs**

`.readthedocs.yaml` configures each build: it fetches the full history and
every tag, so `setuptools-scm` finds the version, then installs the package
with its `docs` extra and runs Sphinx on `docs/conf.py`. Which versions are
built and shown is set once, on Read the Docs, when the project is created:

| Setting | Value | Why |
|---|---|---|
| Default version | `stable` | the site's root opens at the newest release |
| `stable` | automatic | Read the Docs points it at the highest release tag, and skips pre-releases such as `-rcN` |
| `latest` | hidden from the version menu | Read the Docs always keeps `latest`, built from the default branch, `main`. Hiding it keeps the menu to tagged releases |
| Automation rule | activate tags matching `^v\d+\.\d+\.\d+$` | every release is built and listed. The predefined SemVer rule would also match candidate tags, so a custom pattern is used |
| Automation rule (optional, for candidates) | for tags matching `^v\d+\.\d+\.\d+-rc\d+$`: activate, and hide | candidates are built, reachable by link, never listed |
| Pull request builds | off | they would publish previews of unreleased work |

Read the Docs hears about every pushed tag, including the ones CD pushes, so
nothing changes per release and no file lists the versions. A published
version's documentation is built from its tag, and tags never move, so it
always describes exactly that version's code. To correct it, see
[Problems and questions](Problems%20and%20Questions.md).

**Packaging**

- `pyproject.toml` declares the version `dynamic`, and lists `setuptools-scm`
  in `[build-system]`, with `version_scheme = "only-version"` and
  `fallback_version = "0+unknown"` under `[tool.setuptools_scm]`.
- `.git_archival.txt` holds the placeholders git fills in when it makes a
  source archive, and `.gitattributes` marks it `export-subst`.
- Every CI and Publish job that builds the package checks out the full
  history, with tags (`fetch-depth: 0`), so `setuptools-scm` can read them.
