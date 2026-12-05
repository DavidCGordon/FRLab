"""Release notes: one Markdown file per version in ``docs/changelog/``.

People write the notes, on the test branch for a release and on the hotfix
branch for a hotfix; the file is published exactly as it stands. The tooling
only reads which files exist, and lists the PRs a PR from ``dev`` brings into
a test branch, for the notes' author to copy from. See "Release notes" in
``docs/Branch and Release Policy.md``.
"""
import re
from dataclasses import dataclass

DIRECTORY = "docs/changelog"

# The PR kinds a block lists, and their section titles, in order. chore/ PRs
# are left out unless they are breaking.
_SECTIONS = {"feature": "Features", "bugfix": "Fixes"}
# A squash commit's subject ends "(#12)"; a merge commit's starts
# "Merge pull request #12 from".
_PR_NUMBER = re.compile(r"\(#(\d+)\)\s*$|^Merge pull request #(\d+) from ")


@dataclass(frozen=True)
class Entry:
    """A merged PR, as a release-notes line.

    :param number: the PR number
    :param title: the PR title
    :param kind: its branch prefix without the slash, such as ``feature``
    :param breaking: whether it carries the ``breaking`` label
    """

    number: int
    title: str
    kind: str
    breaking: bool = False


def path(version: str) -> str:
    """The release-notes file of a version."""
    return f"{DIRECTORY}/{version}.md"


def version_of(file: str) -> str | None:
    """The version a release-notes path belongs to, or None for any other path."""
    match = re.fullmatch(rf"{re.escape(DIRECTORY)}/(\d+\.\d+\.\d+)\.md", file)
    return match.group(1) if match else None


def unreleased(files: list[str], tags: list[str]) -> list[str]:
    """The release-notes files whose version has no release tag.

    :param files: paths in the repository
    :type files: list[str]
    :param tags: the repository's tags
    :type tags: list[str]
    :return: the paths that are drafts
    :rtype: list[str]
    """
    released = set(tags)
    return [file for file in files if (version := version_of(file)) and f"v{version}" not in released]


def pr_number(subject: str) -> int | None:
    """The PR a commit merged, from its subject: ``Title (#12)`` for a squash, or
    ``Merge pull request #12 from ...`` for a merge commit."""
    match = _PR_NUMBER.search(subject)
    return int(match.group(1) or match.group(2)) if match else None


def template(version: str) -> str:
    """A new version's notes, as the policy's template gives them."""
    return f"# {version}\n\n## Highlights\n\n<!-- Summarize this release here. -->\n"


def block(entries: list[Entry], heading: str) -> str:
    """Render PRs as a block of release notes.

    Breaking changes come first, whatever their kind; then features, then
    fixes, each in the order given.

    :param entries: the PRs, oldest first
    :type entries: list[Entry]
    :param heading: the block's heading
    :type heading: str
    :return: the block, or an empty string if none of the PRs is listed
    :rtype: str
    """
    sections = {"Breaking changes": [entry for entry in entries if entry.breaking]}
    for kind, title in _SECTIONS.items():
        sections[title] = [entry for entry in entries if entry.kind == kind and not entry.breaking]
    parts = [
        f"### {title}\n\n" + "".join(f"- {entry.title} (#{entry.number})\n" for entry in listed)
        for title, listed in sections.items() if listed
    ]
    if not parts:
        return ""
    return f"## {heading}\n\n" + "\n".join(parts)

