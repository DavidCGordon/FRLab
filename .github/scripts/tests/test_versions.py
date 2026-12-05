"""Versions, and the branch and tag names that carry them.

No file holds the version: it is a tag's (see "Versions" in
docs/Branch and Release Policy.md), so these names are the only places a
version is written.
"""
import pytest
from release_tools.versions import (
    Version,
    hotfix_branch_version,
    latest_release,
    next_candidate_tag,
    release_versions,
    staged_branch_version,
)


def test_versions_parse_strictly_and_order_numerically():
    assert Version.parse("1.4.0") == Version(1, 4, 0)
    assert Version.parse("0.10.0") > Version.parse("0.9.0")
    assert Version.parse("1.4.1").tag == "v1.4.1"
    for bad in ("1.4", "1.4.0.1", "01.4.0", "v1.4.0", "1.4.0rc1"):
        with pytest.raises(ValueError, match="not a version"):
            Version.parse(bad)


@pytest.mark.parametrize(("branch", "staged", "hotfix"), [
    ("test/1.4.0", Version(1, 4, 0), None),
    ("test/1.4.1", None, None),                 # staged releases are always M.m.0
    ("test/1.04.0", None, None),
    ("hotfix/1.4.1", None, Version(1, 4, 1)),
    ("hotfix/1.4.0", None, None),               # patch versions start at 1
    ("feature/1.4.0", None, None),
])
def test_branch_names_carry_versions_only_in_their_valid_forms(branch, staged, hotfix):
    assert staged_branch_version(branch) == staged
    assert hotfix_branch_version(branch) == hotfix


def test_candidate_numbers_follow_the_highest_existing_candidate_of_that_version():
    tags = ["v1.4.0-rc1", "v1.4.0-rc3", "v1.4.1-rc7", "v1.4.0", "v1.4.0-rcx"]

    assert next_candidate_tag(Version(1, 4, 0), tags) == "v1.4.0-rc4"   # rc2 skipped stays skipped
    assert next_candidate_tag(Version(1, 4, 1), tags) == "v1.4.1-rc8"
    assert next_candidate_tag(Version(2, 0, 0), tags) == "v2.0.0-rc1"


def test_only_release_tags_count_as_releases_and_the_latest_is_found_numerically():
    # Candidates and other tags are not releases; hotfixes are.
    tags = ["v0.9.0", "v0.10.0", "v0.10.1", "v0.11.0-rc3", "v1.0", "nightly"]

    assert release_versions(tags) == [Version(0, 9, 0), Version(0, 10, 0), Version(0, 10, 1)]
    assert latest_release(tags) == Version(0, 10, 1)
    assert latest_release(["v0.1.0-rc1"]) is None


def test_a_hotfix_version_is_the_next_patch_of_the_latest_release():
    assert Version(0, 4, 0).next_patch() == Version(0, 4, 1)
    assert Version(0, 4, 1).next_patch() == Version(0, 4, 2)
