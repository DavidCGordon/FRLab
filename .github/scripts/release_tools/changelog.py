"""Release notes: one Markdown file per version in ``docs/changelog/``.

People write the notes, on the test branch for a release and on the hotfix
branch for a hotfix. The file is published as it stands, as the docs site's
page and as the GitHub Release's text, without its first heading there,
since the Release's title already names the version. The tooling reads which
files exist and whether the template's placeholder is still there, and lists
the PRs a release holds, for the notes' author to copy from. See "Release
notes" in ``docs/Branch and Release Policy.md``.
"""
import re
from dataclasses import dataclass

DIRECTORY = "docs/changelog"

# The line a new version's notes start with under Highlights; a release PR
# fails while it is still there.
PLACEHOLDER = "<!-- Summarize this release here. -->"

# The PR kinds a block lists, and their section titles. A test fix is a bug
# fix found while the release was staged. chore/ PRs are left out unless they
# are breaking.
_SECTIONS = {"Features": ("feature",), "Fixes": ("bugfix", "testfix")}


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


def template(version: str) -> str:
    """A new version's notes, as the policy's template gives them."""
    return f"# {version}\n\n## Highlights\n\n{PLACEHOLDER}\n\n## Changes\n"


def release_text(notes: str, version: str) -> str:
    """A version's notes as its GitHub Release's text: without the ``# M.m.p`` heading they start with.

    :param notes: the notes file's contents
    :type notes: str
    :param version: the version, ``M.m.p``
    :type version: str
    :return: the text, ending in one newline
    :rtype: str
    """
    lines = notes.strip().splitlines()
    if lines and lines[0].strip() == f"# {version}":
        lines = lines[1:]
    return "\n".join(lines).strip() + "\n"


def block(entries: list[Entry], heading: str) -> str:
    """Render PRs as a block of release notes.

    Breaking changes come first, whatever their kind; then features, then
    fixes (bug fixes and test fixes), each in the order given.

    :param entries: the PRs, oldest first
    :type entries: list[Entry]
    :param heading: the block's heading
    :type heading: str
    :return: the block, or an empty string if none of the PRs is listed
    :rtype: str
    """
    sections = {"Breaking changes": [entry for entry in entries if entry.breaking]}
    for title, kinds in _SECTIONS.items():
        sections[title] = [entry for entry in entries if entry.kind in kinds and not entry.breaking]
    parts = [
        f"### {title}\n\n" + "".join(f"- {entry.title} (#{entry.number})\n" for entry in listed)
        for title, listed in sections.items() if listed
    ]
    if not parts:
        return ""
    return f"## {heading}\n\n" + "\n".join(parts)
