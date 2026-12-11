# Workflow security

The repository is public, so anyone can open a PR from a fork, and CD holds the
App's key. Every workflow here runs in GitHub's privileged context: CI on
`pull_request_target` and by hand, CD on `push`, Publish on a tag
`push`. Such runs can reach secrets and a write token. None runs on
`pull_request` or `workflow_run`.

The known attack on this setup, a "pwn request", is any way of making a
privileged workflow act on a PR author's choices. It has three routes, and a
rule closes each:

| Route | How it works | Rule |
|---|---|---|
| Running the PR's code | A privileged job checks out a PR and installs, builds, tests or imports it, so the PR's code runs with whatever the job holds. | Only CI's code checks run a PR's code, and they hold no secret and a token that can only read. `branch-policy` reads the PR's branches, commits and files as git objects, parses them as data, and never checks out the PR. Every CD job checks out `main` and runs `main`'s copy of the tooling, never a PR's (see [Which copy runs](CD%20and%20Publishing.md#which-copy-runs)). |
| Command injection through event text | A PR title or branch name written into a `run:` script with `${{ … }}` is executed by the shell. Git allows `$`, `(`, `)`, `;` and `\|` in branch names, and a fork's branches are not bound by this repository's rulesets, so `feature/$(curl …)` can arrive in a PR. | Event text never appears in a script. It reaches scripts only as environment variables, read by Python as data. `branch-policy` also rejects branch names containing anything but letters, digits, `.`, `_`, `-` and `/`. |
| Trusting what a PR's run produced | A privileged job uses a cache or artifact that a PR's run wrote, or acts on a `workflow_run` event that a fork's PR triggered. | CI's runs can read the default branch's cache, never write it. CD and Publish use no cache. Publish downloads only the artifacts its own run built, and one other: the release before's benchmark results, from that release's own Publish run, which it finds as a push run of `publish.yml` at that tag's commit, so no PR's run can supply it; it reads them as numbers, and runs nothing from them. No workflow runs on `workflow_run`. CD runs on `push`, and a fork cannot push to this repository: a fork's `test/0.4.0` lives in the fork. |

Further layers, so that a single mistake does not expose anything:

- **Narrow credentials.** Each workflow grants its built-in token nothing by
  default (`permissions: {}`), and each job declares only what it needs. Each
  token minted from the App asks only for the permissions its job needs. CD's
  `prepare` job, which only reads, holds no key at all: it uses the run's own
  read-only token. Publish's `benchmark` job runs the tagged commit's code, so
  its token can only read: the code, and the runs whose results it compares
  with. For a candidate tag, Publish runs only that job and the build, neither
  of which can write. `actions/checkout` runs with `persist-credentials:
  false`, so no token is left in `.git/config`.
- **No stored PyPI credential.** Publish uploads through trusted publishing
  (see [Publishing](CD%20and%20Publishing.md#publishing)), with a short-lived identity token that only
  its `pypi` job may request. That job checks out no code.
- **Pinned actions.** Every action is pinned to a commit hash, not a version
  tag: a tag can be moved to point at different code, a commit hash cannot.
  The actions are GitHub's own (`actions/checkout`, `actions/setup-python`,
  `actions/create-github-app-token`, `actions/upload-artifact`,
  `actions/download-artifact`) and PyPA's `pypa/gh-action-pypi-publish`.
- **Checkout refuses fork code where it is unsafe.** From v7,
  `actions/checkout` will not check out a fork's PR code under
  `pull_request_target` unless `allow-unsafe-pr-checkout` is set. Only CI's
  code checks set it, and each of them waits for `branch-policy` and, for a
  fork, the maintainer's approval.
- **Required checks come from GitHub Actions.** The rulesets accept
  `branch-policy` and `tests-passed` only from GitHub Actions, as their source.

**Two approval buttons look alike; press only one.** On a fork's PR, GitHub
can offer two:

- **Review deployments**, on a CI run: CI's own `maintainer approval` job, in
  the environment `external-pr`. Approve it once you have read the PR; it
  starts the code checks.
- **Approve and run workflows**: GitHub's approval for runs on the
  `pull_request` trigger, which the repository requires for all external
  contributors. No workflow here uses that trigger, so the button appears only
  when the PR adds a workflow of its own. Never press it: that workflow would
  run from GitHub Actions too, and could report a check named `tests-passed`.

GitHub's approval setting for forks does not cover `pull_request_target`,
which is why CI has its own approval job. For PRs from this repository's own
branches, whose authors can already push here and edit workflows, the checks
guard against mistakes rather than against the author.

`.github/scripts/tests/spec_tests/test_ci_workflow.py` fails if any of this drifts: a
workflow other than CI, CD and Publish; a secret named in CI or Publish; a CI
job that runs a PR's code without waiting for the policy and the approval; a
write permission beyond the policy's `checks: write` in CI, or beyond what
Publish's release and `pypi` jobs need; a Publish job that runs for a
candidate tag and can write, or one that publishes without checking the tag;
a benchmark baseline taken from any run but the release before's own Publish
run; a CD job that uses the App's key other
than to mint a token, or checks out anything but `main`; a key in CD's
`prepare` job; a CD trigger on a deleted branch; event text written into a
script; or an action not pinned to a commit.
