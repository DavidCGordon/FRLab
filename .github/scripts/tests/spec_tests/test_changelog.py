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

    # A test fix is a bug fix found while the release was staged: it is listed
    # with the fixes. A chore is listed only if it is breaking.
    assert changelog.block(entries, "Changes") == (
        "## Changes\n\n"
        "### Breaking changes\n\n- Rename an argument (#12)\n- Drop Python 3.11 (#15)\n\n"
        "### Features\n\n- Add a solver (#10)\n\n"
        "### Fixes\n\n- Fix seeding (#11)\n- Guard an empty basis (#14)\n"
    )


def test_drafts_are_the_notes_of_versions_without_a_release_tag():
    files = [changelog.path("1.4.0"), changelog.path("1.4.1"), changelog.path("1.5.0"), "docs/changelog/README.md"]

    assert changelog.unreleased(files, ["v1.4.0", "v1.4.1", "v1.5.0-rc1"]) == [changelog.path("1.5.0")]
    assert changelog.version_of(changelog.path("0.10.0")) == "0.10.0"
    assert changelog.version_of("docs/changelog/README.md") is None


def test_a_new_version_s_notes_have_a_highlights_placeholder_and_a_changes_section():
    assert changelog.template("1.5.0") == (
        "# 1.5.0\n\n## Highlights\n\n<!-- Summarize this release here. -->\n\n## Changes\n"
    )
    assert changelog.PLACEHOLDER in changelog.template("1.5.0")


def test_a_release_s_text_is_its_notes_without_the_version_heading():
    # The GitHub Release's title already names the version.
    notes = "# 1.5.0\n\n## Highlights\n\nFaster solvers.\n\n## Changes\n\n### Fixes\n\n- Fix seeding (#11)\n"

    assert changelog.release_text(notes, "1.5.0") == (
        "## Highlights\n\nFaster solvers.\n\n## Changes\n\n### Fixes\n\n- Fix seeding (#11)\n"
    )
    # Notes that start some other way are published whole.
    assert changelog.release_text("Faster solvers.\n", "1.5.0") == "Faster solvers.\n"


def test_a_list_with_nothing_to_list_is_empty():
    assert changelog.block([changelog.Entry(1, "Tidy CI", "chore")], "Changes") == ""
