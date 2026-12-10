"""The rules of ``branch-policy`` that read names, versions and files, and the
merge button each PR takes.

Each function returns a list of problems, each a message telling the author
what to change; an empty list means the PR passes. See "The branches" in
``docs/contributing/index.md``, "Which merge button to use" in
``docs/contributing/Syncing and Conflicts.md`` and "What branch-policy checks"
in ``docs/contributing/CI Checks.md``. The rules that need the repository as a
whole are applied in ``flows.policy_verdict``.
"""
import re

from release_tools import changelog
from release_tools.gitcmd import Git
from release_tools.versions import Version, hotfix_branch_version, staged_branch_version

_DEV_SOURCES = ("feature/", "chore/", "bugfix/")
_TEST_SOURCES = ("testfix/", "chore/")
_NUMBER = r"(?:0|[1-9]\d*)"
# sync/<source>-to-<destination>: from main or dev, into dev or a test branch
# written as its version. Nothing is ever resolved into main.
_SYNC = re.compile(rf"sync/(main|dev)-to-(dev|{_NUMBER}\.{_NUMBER}\.0)")
_REPAIR = re.compile(r"repair/([1-9]\d*)")
# A merge left half-resolved still holds these lines. "=======" alone is not
# searched for: Markdown and reStructuredText use it for headings.
_CONFLICT_MARKER = re.compile(r"^(<<<<<<<|>>>>>>>) ", re.MULTILINE)
# Git allows "$", "(", ")", ";" and "|" in branch names, and a fork's branch
# names are not limited by this repository's rulesets, so "feature/$(...)" can
# arrive in a PR. Only plain names pass; anything else could become a command
# if it ever reached a shell.
_SAFE_NAME = re.compile(r"[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*")


def is_mainline(branch: str) -> bool:
    """Whether a branch is a mainline: ``dev``, ``main``, or a test branch ``test/M.m.0``."""
    return branch in ("dev", "main") or staged_branch_version(branch) is not None


def sync_route(head: str) -> tuple[str, str] | None:
    """The move a ``sync/`` branch names, as (source, destination), or None.

    ``sync/main-to-dev`` is ``("main", "dev")``; ``sync/dev-to-0.4.0`` is
    ``("dev", "test/0.4.0")``. The source is ``main`` or ``dev``, the
    destination ``dev`` or a test branch, and they differ.

    :param head: a branch name
    :type head: str
    :return: the source and destination branches
    :rtype: tuple[str, str] | None
    """
    match = _SYNC.fullmatch(head)
    if match is None:
        return None
    source, destination = match.group(1), match.group(2)
    if destination != "dev":
        destination = f"test/{destination}"
    return None if source == destination else (source, destination)


def repair_branch(number: int) -> str:
    """The branch of the PR that repairs PR ``number``'s mistaken squash."""
    return f"repair/{number}"


def repair_number(head: str) -> int | None:
    """The PR a ``repair/N`` branch repairs, or None for any other branch."""
    match = _REPAIR.fullmatch(head)
    return int(match.group(1)) if match else None


def merge_method(head: str) -> str:
    """The merge button a PR takes: ``"merge"`` (Create a merge commit) or ``"squash"``.

    A merge commit if the PR's head is a mainline, a ``sync/`` branch or a
    ``repair/`` branch, whose history the destination must keep; a squash for
    every other side branch.
    """
    if head in ("dev", "main") or head.startswith(("test/", "sync/", "repair/")):
        return "merge"
    return "squash"


def _named(prefixes: tuple[str, ...], head: str) -> bool:
    return any(head.startswith(prefix) and len(head) > len(prefix) for prefix in prefixes)


def can_judge(base: str, head: str) -> bool:
    """Whether the rest of the policy can read a PR's branches by name.

    It cannot when the source's name is not safe to use, or when the base is
    not a mainline, whose rules the other checks are written for. A PR that
    fails only on its source's prefix is still read, so that every other
    problem is reported with it.
    """
    return is_mainline(base) and _SAFE_NAME.fullmatch(head) is not None


def source_problems(base: str, head: str) -> list[str]:
    """Check that a PR's source branch may target its base: the "Accepts PRs from" column.

    :param base: the PR's base branch
    :type base: str
    :param head: the PR's source branch
    :type head: str
    :return: the problems found
    :rtype: list[str]
    """
    if not _SAFE_NAME.fullmatch(head):
        return [(f"{head!r} is not an allowed branch name: use only letters, digits, "
                 "'.', '_', '-' and '/'")]
    route = sync_route(head)
    synced = route is not None and route[1] == base
    repair = repair_number(head) is not None
    if base == "dev":
        if _named(_DEV_SOURCES, head) or head == "main" or synced or repair:
            return []
        return [f"{head} cannot merge into dev: use a feature/, bugfix/ or chore/ branch"]
    if staged_branch_version(base) is not None:
        if _named(_TEST_SOURCES, head) or head in ("dev", "main") or synced or repair:
            return []
        return [f"{head} cannot merge into {base}: use a testfix/ or chore/ branch made from {base}"]
    if base == "main":
        if staged_branch_version(head) is not None or hotfix_branch_version(head) is not None or repair:
            return []
        return [f"{head} cannot merge into main: only a test branch (test/M.m.0) or a hotfix (hotfix/M.m.p) can"]
    if base.startswith("test/"):
        return [(f"{base} is not of the form test/M.m.0, so it can receive nothing: delete it, and create it "
                 "with a correct name")]
    return [f"{base} is not a mainline"]


def staged_problems(base: str, latest: Version | None, tags: list[str], others: list[str]) -> list[str]:
    """Check that a PR's base is the one staged release.

    A test branch is staged while its version is higher than the latest
    release and has no tag, and at most one may be.

    :param base: the PR's base, a test branch with a valid name
    :type base: str
    :param latest: the latest release, or None before the first
    :type latest: Version | None
    :param tags: the repository's tags
    :type tags: list[str]
    :param others: the other staged test branches
    :type others: list[str]
    :return: the problems found
    :rtype: list[str]
    """
    version = staged_branch_version(base)
    problems = []
    if version.tag in tags:
        problems.append(f"{version} has shipped, and {base} takes no more changes: open the PR into dev instead")
    elif latest is not None and version <= latest:
        problems.append(f"{version} is not higher than the latest release, {latest}: delete {base}, and create "
                        "the test branch with a new version")
    if others:
        problems.append(f"{', '.join(others)} is staged too: ship or delete one of them; after a version "
                        "change, delete the old branch")
    return problems


def foreign_commits(git: Git, base: str, head: str, mainlines: list[str]) -> list[str]:
    """The commits a PR would bring in that are already on another mainline.

    This is the branch-start rule: a side branch must start from the mainline
    it merges into, so it brings in only its own commits. Commits already on
    the PR's own base never count, so a branch updated from its base, or made
    after a sync, passes.

    :param git: the repository
    :type git: Git
    :param base: the PR's base, as a ref
    :type base: str
    :param head: the PR's source, as a ref
    :type head: str
    :param mainlines: refs of the mainlines whose commits the PR may not bring
    :type mainlines: list[str]
    :return: the offending commits
    :rtype: list[str]
    """
    own = set(git.out("rev-list", head, f"^{base}").split())
    foreign = set()
    for mainline in mainlines:
        if git.sha(mainline) == git.sha(base):
            continue
        foreign |= own & set(git.out("rev-list", mainline, f"^{base}").split())
    return sorted(foreign)


def changelog_problems(base: str, changed: list[str], tags: list[str]) -> list[str]:
    """Check that a PR into ``dev`` adds or edits no unreleased version's notes.

    Those are written on the test branch, or the hotfix branch, and reach
    ``dev`` with the PR from ``main`` after the release, once they are final.

    :param base: the PR's base branch
    :type base: str
    :param changed: the paths the PR changes
    :type changed: list[str]
    :param tags: the repository's tags
    :type tags: list[str]
    :return: the problems found
    :rtype: list[str]
    """
    if base != "dev":
        return []
    return [f"{file} is the notes of an unreleased version; edit them on the test branch instead, in a chore/ PR"
            for file in changelog.unreleased(changed, tags)]


def conflict_markers(text: str) -> bool:
    """Whether a file's text still holds the markers of an unresolved merge."""
    return _CONFLICT_MARKER.search(text) is not None


def release_problems(head: str, title: str, latest: Version | None, tags: list[str],
                     head_files: list[str], notes_text: str | None = None) -> list[str]:
    """Check a release PR into ``main``, from a test branch or a hotfix branch.

    :param head: the PR's source branch, ``test/M.m.0`` or ``hotfix/M.m.p``
    :type head: str
    :param title: the PR's title
    :type title: str
    :param latest: the latest release, or None before the first
    :type latest: Version | None
    :param tags: the repository's tags
    :type tags: list[str]
    :param head_files: the release-notes paths on the source branch
    :type head_files: list[str]
    :param notes_text: the release's notes file on the source branch, if it exists
    :type notes_text: str | None
    :return: the problems found
    :rtype: list[str]
    """
    version = staged_branch_version(head) or hotfix_branch_version(head)
    problems = []
    if title.strip() != f"Release {version}":
        problems.append(f"title this PR Release {version}")
    if version.tag in tags:
        problems.append(f"{version.tag} already exists: choose a new version")
        return problems
    if latest is not None and version <= latest:
        problems.append(f"{version} is not higher than the latest release, {latest}: choose a new version")
        return problems
    if hotfix_branch_version(head) is not None:
        if latest is None:
            problems.append("nothing has been released yet, and a hotfix fixes a release: make this change on dev")
        elif version != latest.next_patch():
            problems.append(f"the next hotfix of {latest} is {latest.next_patch()}: rename the branch "
                            f"hotfix/{latest.next_patch()}")
    notes = changelog.path(str(version))
    unreleased = changelog.unreleased(head_files, tags)
    if notes not in unreleased:
        problems.append(f"add {notes} with this release's notes, for example:\n\n" + changelog.template(str(version)))
    elif notes_text is not None and changelog.PLACEHOLDER in notes_text:
        problems.append(f"write the Highlights in {notes}: it still has the template's line "
                        f"{changelog.PLACEHOLDER}")
    leftovers = [file for file in unreleased if file != notes]
    if leftovers:
        problems.append(f"delete {', '.join(leftovers)}: notes left over from a release that never shipped")
    return problems
