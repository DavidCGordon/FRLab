"""Version numbers, and the branch and tag names that carry them.

A staged release is ``test/M.m.0``, a hotfix is ``hotfix/M.m.p`` with
``p >= 1``, a release is tagged ``vM.m.p``, and a candidate ``vM.m.p-rcN``. No
file holds the version: a package built from a tag takes the tag's (see
"Versions" in ``docs/Branch and Release Policy.md``).
"""
import re
from dataclasses import dataclass

_NUMBER = r"(?:0|[1-9]\d*)"
_VERSION = rf"{_NUMBER}\.{_NUMBER}\.{_NUMBER}"
_CANDIDATE_TAG = re.compile(rf"v({_VERSION})-rc([1-9]\d*)")


@dataclass(frozen=True, order=True)
class Version:
    """A version ``M.m.p``, ordered numerically, so ``0.10.0 > 0.9.0``."""

    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, text: str) -> "Version":
        """Read a version written as ``M.m.p``, with no leading zeros.

        :param text: the version, without a ``v``
        :type text: str
        :return: the version
        :rtype: Version
        :raises ValueError: if ``text`` is not of that form
        """
        if not re.fullmatch(_VERSION, text):
            raise ValueError(f"not a version of the form M.m.p: {text!r}")
        major, minor, patch = (int(part) for part in text.split("."))
        return cls(major, minor, patch)

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    @property
    def tag(self) -> str:
        """The release tag, ``vM.m.p``."""
        return f"v{self}"

    def next_patch(self) -> "Version":
        """The version a hotfix of this release takes, ``M.m.(p+1)``."""
        return Version(self.major, self.minor, self.patch + 1)


def release_versions(tags: list[str]) -> list[Version]:
    """The released versions: every tag of the form ``vM.m.p``, oldest first.

    Candidate tags, ``vM.m.p-rcN``, and any other tag are not releases.

    :param tags: the repository's tags
    :type tags: list[str]
    :return: the versions, in increasing order
    :rtype: list[Version]
    """
    return sorted(Version.parse(tag[1:]) for tag in tags if re.fullmatch(rf"v{_VERSION}", tag))


def latest_release(tags: list[str]) -> Version | None:
    """The latest release, a staged release or a hotfix: the highest ``vM.m.p`` tag.

    :param tags: the repository's tags
    :type tags: list[str]
    :return: the version, or None before the first release
    :rtype: Version | None
    """
    versions = release_versions(tags)
    return versions[-1] if versions else None


def staged_branch_version(branch: str) -> Version | None:
    """Read the version from a staged release's branch name, ``test/M.m.0``.

    :param branch: a branch name
    :type branch: str
    :return: the version, or None if the name is not a valid staged release
    :rtype: Version | None
    """
    match = re.fullmatch(rf"test/({_VERSION})", branch)
    if match is None:
        return None
    version = Version.parse(match.group(1))
    return version if version.patch == 0 else None


def hotfix_branch_version(branch: str) -> Version | None:
    """Read the version from a hotfix branch name, ``hotfix/M.m.p`` with ``p >= 1``.

    :param branch: a branch name
    :type branch: str
    :return: the version, or None if the name is not a valid hotfix
    :rtype: Version | None
    """
    match = re.fullmatch(rf"hotfix/({_VERSION})", branch)
    if match is None:
        return None
    version = Version.parse(match.group(1))
    return version if version.patch >= 1 else None


def next_candidate_tag(version: Version, tags: list[str]) -> str:
    """Name the next candidate tag for a version.

    The number is one more than the highest existing candidate of that version,
    not a count of commits, so it stays unique when one push carries several
    commits, or when an abandoned version is staged again.

    :param version: the version being tested
    :type version: Version
    :param tags: the repository's existing tags
    :type tags: list[str]
    :return: the tag, ``vM.m.p-rcN``
    :rtype: str
    """
    highest = 0
    for tag in tags:
        match = _CANDIDATE_TAG.fullmatch(tag)
        if match is not None and match.group(1) == str(version):
            highest = max(highest, int(match.group(2)))
    return f"{version.tag}-rc{highest + 1}"
