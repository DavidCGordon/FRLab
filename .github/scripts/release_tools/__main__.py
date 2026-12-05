"""Run one of CI's or CD's jobs: ``python -m release_tools <command>``, with
``PYTHONPATH=.github/scripts``.

The workflows run this from a checkout of ``main``, never from a PR's code.
Every input arrives in an environment variable, never on the command line and
never written into a workflow's script, so text from a GitHub event (a branch
name, a PR title) is only ever read as data. See
``docs/Branch and Release Policy.md``.

Environment, for every command: ``GITHUB_REPOSITORY``, and ``TOKEN`` for the
API and git. Commands that commit also need ``BOT_SLUG``, the App's slug.

================  =============================================================
Command           Further inputs
================  =============================================================
``policy``        ``PR``; ``TOKEN`` here is the run's own token (CI)
``repair``        ``BRANCH``, ``SHA``: the push (CD)
``tag``           ``BRANCH``, ``SHA`` (CD)
``publish``       ``TAG``, ``DIST`` (a directory with the built files); ``TOKEN``
                  here is the run's own token (publish.yml)
``sync``          ``BRANCH``, ``SHA`` (CD)
``cleanup``       ``BRANCH``, ``SHA`` (CD)
``test-deleted``  ``BRANCH``: a test branch was deleted (CD)
================  =============================================================
"""
import base64
import os
import sys
from pathlib import Path

from release_tools.flows import (
    FlowError,
    Repo,
    cd_cleanup,
    cd_publish,
    cd_repair,
    cd_sync,
    cd_tag,
    on_test_branch_deleted,
    policy_verdict,
)
from release_tools.gitcmd import Git
from release_tools.github import Hub

_BUTTONS = {"squash": "Squash and merge", "merge": "Create a merge commit"}


def _repo(committing: bool) -> Repo:
    repository, token = os.environ["GITHUB_REPOSITORY"], os.environ["TOKEN"]
    hub = Hub(repository, token)
    # The token reaches git as an HTTP header from the environment, so it never
    # appears in a command line or in .git/config.
    header = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    env = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
           "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {header}", "GIT_TERMINAL_PROMPT": "0"}
    bot = "people"
    if committing:
        slug = os.environ["BOT_SLUG"]
        bot = f"{slug}[bot]"
        email = f"{hub.user_id(bot)}+{bot}@users.noreply.github.com"
        env |= {"GIT_AUTHOR_NAME": bot, "GIT_AUTHOR_EMAIL": email, "GIT_COMMITTER_NAME": bot,
                "GIT_COMMITTER_EMAIL": email}
    return Repo(Git(os.getcwd(), env), hub, f"https://github.com/{repository}.git", bot)


def _report(lines: list[str]):
    text = "\n".join(lines) or "Nothing to do."
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def _policy() -> list[str]:
    repo = _repo(False)
    pull = repo.hub.pull(int(os.environ["PR"]))
    verdict = policy_verdict(repo, pull)
    # merge-policy only informs: it names the button, whatever the verdict.
    button = _BUTTONS[verdict["merge"]]
    repo.hub.report_check(pull.head_sha, "merge-policy", f"Use: {button}",
                          f"Merge this PR with **{button}** (see \"Which merge button to use\" in "
                          "docs/Branch and Release Policy.md).", "success")
    summary = [verdict["summary"]] if verdict["summary"] else []
    if not verdict["ok"]:
        print("::error::branch-policy failed; the run summary says why.")
        _report(["branch-policy: failed."] + [f"- {problem}" for problem in verdict["problems"]] + summary)
        raise SystemExit(1)
    return [f"branch-policy: passed. Merge with {button}."] + summary


def _run(command: str) -> list[str]:
    env = os.environ
    if command == "policy":
        return _policy()
    if command == "repair":
        return cd_repair(_repo(True), env["BRANCH"], env["SHA"])
    if command == "tag":
        return cd_tag(_repo(False), env["BRANCH"], env["SHA"])[0]
    if command == "publish":
        dist = Path(env.get("DIST", "dist"))
        files = sorted(str(path) for path in dist.glob("*")) if dist.is_dir() else []
        return cd_publish(_repo(False), env["TAG"], files)
    if command == "sync":
        return cd_sync(_repo(False), env["BRANCH"], env["SHA"])
    if command == "cleanup":
        return cd_cleanup(_repo(False), env["BRANCH"], env["SHA"])
    if command == "test-deleted":
        return on_test_branch_deleted(_repo(False), env["BRANCH"])
    raise FlowError(f"Unknown command {command!r}.")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    try:
        _report(_run(argv[1]))
    except FlowError as error:
        print(f"::error::{str(error).splitlines()[0]}")
        _report([str(error)])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
