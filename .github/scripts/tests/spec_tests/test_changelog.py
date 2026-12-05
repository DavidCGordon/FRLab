"""Release notes: the template, the list of PRs, and which notes are unreleased."""
from release_tools import changelog
from release_tools.changelog import Entry


def test_a_block_lists_breaking_changes_first_then_features_then_fixes():
    entries = [
        Entry(10, "Add a solver", "feature"),
        Entry(11, "Fix seeding", "bugfix"),
        Entry(12, "Rename an argument", "feature", breaking=True),
        Entry(13, "Tidy CI", "chore"),
        Entry(14, "Guard an empty basis", "testfix"),
        Entry(15, "Drop Python 3.11", "chore", breaking=True),
    ]

    assert changelog.block(entries, "Changes") == (
        "## Changes\n\n"
        "### Breaking changes\n\n- Rename an argument (#12)\n- Drop Python 3.11 (#15)\n\n"
        "### Features\n\n- Add a solver (#10)\n\n"
        "### Fixes\n\n- Fix seeding (#11)\n"
    )


def test_drafts_are_the_notes_of_versions_without_a_release_tag():
    files = [changelog.path("1.4.0"), changelog.path("1.4.1"), changelog.path("1.5.0"), "docs/changelog/README.md"]

    assert changelog.unreleased(files, ["v1.4.0", "v1.4.1", "v1.5.0-rc1"]) == [changelog.path("1.5.0")]
    assert changelog.version_of(changelog.path("0.10.0")) == "0.10.0"
    assert changelog.version_of("docs/changelog/README.md") is None


def test_squash_and_merge_commit_subjects_name_their_pr():
    assert changelog.pr_number("Add a solver (#123)") == 123
    # a side branch merged with a merge commit by mistake is still found
    assert changelog.pr_number("Merge pull request #124 from owner/feature/solver") == 124
    # a sync's title, even one that names a PR, is never a squashed PR
    assert changelog.pr_number("Sync: Release 1.4.0 -> dev") is None
    assert changelog.pr_number("Sync: test/1.5.0 -> dev (update (#14))") is None
    assert changelog.pr_number("Sync: Release 1.5.0 -> dev (conflict resolution (#15))") is None


def test_a_list_with_nothing_to_list_is_empty():
    assert changelog.block([changelog.Entry(1, "Tidy CI", "chore")], "Changes") == ""
