"""The rules of branch-policy that read names, versions and files.

Each test is a row, or a group of rows, of "The branches"
(docs/contributing/index.md), "Which merge button to use" (docs/contributing/
Syncing and Conflicts.md) and "What branch-policy checks" (docs/contributing/
CI Checks.md).
The checks that need the repository as a whole (where a branch's commits come
from, what a sync/ or repair/ branch brings) are played end to end in
test_flows.py.
"""
import pytest
from release_tools import changelog
from release_tools.policy import (
    can_judge,
    changelog_problems,
    conflict_markers,
    foreign_commits,
    merge_method,
    release_problems,
    repair_branch,
    repair_number,
    source_problems,
    staged_problems,
    sync_route,
)
from release_tools.versions import Version

from tests.gitrepo import Repo


# The policy reports every problem at once, and stops early only when it
# cannot read the PR's branches by name.
@pytest.mark.parametrize(("base", "head", "readable"), [
    ("dev", "feature/x", True),
    ("dev", "testfix/x", True),                       # a wrong prefix is reported with the rest
    ("test/1.4.0", "feature/x", True),
    ("main", "feature/x", True),
    ("dev", "feature/$(curl x|sh)", False),           # a hostile name is never used
    ("feature/y", "feature/x", False),                # not a mainline
    ("test/1.4.1", "testfix/x", False),               # not a test branch's name
])
def test_the_policy_reads_a_prs_branches_unless_their_names_forbid_it(base, head, readable):
    assert can_judge(base, head) == readable


@pytest.mark.parametrize(("head", "route"), [
    ("sync/main-to-dev", ("main", "dev")),
    ("sync/main-to-0.4.0", ("main", "test/0.4.0")),
    ("sync/dev-to-0.4.0", ("dev", "test/0.4.0")),
    ("sync/dev-to-dev", None),                        # a move needs two mainlines
    ("sync/main-to-main", None),                      # nothing is ever resolved into main
    ("sync/dev-to-main", None),
    ("sync/0.4.0-to-dev", None),                      # a test branch reaches dev through main
    ("sync/main-to-0.4.1", None),                     # a test branch's version ends in .0
    ("sync/main-to-test/0.4.0", None),                # the version alone names a test branch
    ("sync/main-to-dev-2", None),
    ("chore/main-to-dev", None),
])
def test_a_sync_branch_s_name_gives_its_source_and_destination(head, route):
    assert sync_route(head) == route


def test_repair_branches_are_numbered_by_the_pr_they_repair():
    assert repair_branch(12) == "repair/12"
    assert repair_number("repair/12") == 12
    assert repair_number("repair/x") is None
    assert repair_number("sync/main-to-dev") is None


# Row "any: the source branch's name is allowed for the target", from the
# "Accepts PRs from" column of the branch table.
@pytest.mark.parametrize(("base", "head", "allowed"), [
    ("dev", "feature/x", True),
    ("dev", "bugfix/x", True),
    ("dev", "chore/x", True),
    ("dev", "main", True),                            # CD's PR from main
    ("dev", "sync/main-to-dev", True),
    ("dev", "repair/7", True),
    ("dev", "sync/main-to-0.4.0", False),             # its destination is another branch
    ("dev", "sync/dev-to-0.4.0", False),
    ("dev", "feature/", False),                       # a prefix with no name
    ("dev", "testfix/x", False),
    ("dev", "test/1.4.0", False),                     # a release reaches dev only from main
    ("dev", "hotfix/1.4.1", False),
    ("test/1.4.0", "testfix/x", True),
    ("test/1.4.0", "chore/x", True),
    ("test/1.4.0", "dev", True),
    ("test/1.4.0", "main", True),                     # CD's PR from main, after a hotfix
    ("test/1.4.0", "sync/dev-to-1.4.0", True),
    ("test/1.4.0", "sync/main-to-1.4.0", True),
    ("test/1.4.0", "repair/7", True),
    ("test/1.4.0", "sync/dev-to-1.5.0", False),       # another test branch's
    ("test/1.4.0", "sync/main-to-dev", False),
    ("test/1.4.0", "feature/x", False),
    ("test/1.4.0", "bugfix/x", False),
    ("main", "test/1.4.0", True),
    ("main", "hotfix/1.4.1", True),
    ("main", "repair/7", True),
    ("main", "hotfix/1.4.0", False),                  # patch versions start at 1
    ("main", "dev", False),
    ("main", "sync/dev-to-main", False),
    ("main", "feature/x", False),
    ("dev", "feature/ok-name_1.2", True),
    # valid git branch names from a fork that a shell would execute
    ("dev", "feature/$(curl${IFS}x|sh)", False),
    ("dev", "feature/a;b", False),
    ("dev", "feature/`id`", False),
    ("dev", "feature/a|b", False),
])
def test_which_branches_may_target_which_mainline(base, head, allowed):
    assert (source_problems(base, head) == []) == allowed


def test_a_test_branch_with_a_wrong_name_is_named_as_the_problem():
    # Row "into a test branch: its name has the form test/M.m.0". Such a branch
    # is no mainline, so it can receive nothing; the failure says what to do.
    (problem,) = source_problems("test/0.4", "testfix/x")
    assert "test/0.4 is not of the form test/M.m.0" in problem
    assert "delete it" in problem


# "Which merge button to use": a merge commit if the head is a mainline, a
# sync/ branch or a repair/ branch; otherwise a squash.
@pytest.mark.parametrize(("head", "method"), [
    ("feature/x", "squash"),
    ("bugfix/x", "squash"),
    ("chore/x", "squash"),
    ("testfix/x", "squash"),
    ("hotfix/1.4.1", "squash"),
    ("dev", "merge"),
    ("main", "merge"),
    ("test/1.4.0", "merge"),
    ("sync/main-to-dev", "merge"),
    ("sync/dev-to-1.4.0", "merge"),
    ("repair/7", "merge"),
])
def test_each_pr_takes_the_merge_button_of_its_head(head, method):
    assert merge_method(head) == method


def test_a_test_branch_takes_prs_only_while_it_is_the_one_staged_release():
    # Rows "into test/M.m.0: M.m.0 is higher than the latest release, and has
    # no tag" and "no other release is staged".
    latest, tags = Version(1, 3, 1), ["v1.3.0", "v1.3.1", "v1.4.0-rc2"]

    assert staged_problems("test/1.4.0", latest, tags, []) == []
    assert staged_problems("test/2.0.0", None, [], []) == []                 # before any release
    (shipped,) = staged_problems("test/1.3.0", latest, tags, [])
    assert "open the PR into dev instead" in shipped
    (lower,) = staged_problems("test/1.2.0", latest, ["v1.3.1"], [])
    assert "not higher than the latest release, 1.3.1" in lower
    (tagged,) = staged_problems("test/1.5.0", latest, tags + ["v1.5.0"], [])
    assert "open the PR into dev instead" in tagged
    (two,) = staged_problems("test/1.4.0", latest, tags, ["test/2.0.0"])
    assert "test/2.0.0 is staged too" in two


def test_the_branch_start_rule_passes_own_commits_and_rejects_another_mainlines(tmp_path):
    # Row "side branch: it brings only its own commits, none from another
    # mainline". A test branch made from main with dev merged in, and a hotfix
    # synced into it; then people's branches of every kind.
    repo = Repo(tmp_path, {"a": "0\n"})
    repo.branch("dev", "main")
    repo.commit("dev", {"a": "1\n"})
    repo.branch("test/1.0.0", "main")
    repo.git.run("checkout", "-q", "test/1.0.0")
    repo.git.run("merge", "--no-ff", "--no-edit", "-q", "dev")
    repo.commit("test/1.0.0", {"t": "fix\n"})
    repo.branch("hotfix/0.0.1", "main")
    repo.commit("hotfix/0.0.1", {"h": "hot\n"})
    repo.squash("hotfix/0.0.1", "main")
    repo.git.run("checkout", "-q", "test/1.0.0")
    repo.git.run("merge", "--no-ff", "--no-edit", "-q", "main")        # the PR from main
    mainlines = ["main", "dev", "test/1.0.0"]

    repo.branch("feature/ok", "dev")
    repo.commit("feature/ok", {"f": "x\n"})
    repo.branch("feature/updated", "dev")
    repo.commit("feature/updated", {"f2": "y\n"})
    repo.commit("dev", {"d": "later\n"})
    repo.git.run("checkout", "-q", "feature/updated")
    repo.git.run("merge", "--no-ff", "--no-edit", "-q", "dev")          # updated from its own base
    repo.branch("testfix/after-hotfix", "test/1.0.0")
    repo.commit("testfix/after-hotfix", {"t2": "z\n"})
    repo.branch("feature/wrong-base", "test/1.0.0")
    repo.commit("feature/wrong-base", {"w": "q\n"})
    repo.branch("testfix/merged-dev", "test/1.0.0")
    repo.commit("testfix/merged-dev", {"k": "k\n"})
    repo.git.run("merge", "--no-ff", "--no-edit", "-q", "dev")          # dev arrives through a sync/ branch

    assert foreign_commits(repo.git, "dev", "feature/ok", mainlines) == []
    assert foreign_commits(repo.git, "dev", "feature/updated", mainlines) == []
    assert foreign_commits(repo.git, "test/1.0.0", "testfix/after-hotfix", mainlines) == []
    assert foreign_commits(repo.git, "dev", "feature/wrong-base", mainlines)
    assert foreign_commits(repo.git, "test/1.0.0", "testfix/merged-dev", mainlines)


def test_a_pr_into_dev_may_not_add_or_edit_an_unreleased_version_s_notes():
    # Row "into dev: it does not add or edit notes of an unreleased version".
    tags = ["v1.4.0", "v1.5.0-rc2"]
    draft, released = changelog.path("1.5.0"), changelog.path("1.4.0")

    assert changelog_problems("dev", [draft], tags)
    assert changelog_problems("dev", [released], tags) == []
    assert changelog_problems("test/1.5.0", [draft], tags) == []


def test_leftover_conflict_markers_are_found_but_markdown_rules_are_not():
    # Row "sync/ PR: no changed file still holds conflict markers".
    assert conflict_markers("a\n<<<<<<< HEAD\nb\n=======\nc\n>>>>>>> main\n")
    assert not conflict_markers("Title\n=======\n\ntext\n")


def _release(head, title, files=None, latest="1.4.0", tags=("v1.4.0",)):
    # By default the branch carries the notes of the version its name gives.
    return release_problems(head, title, Version.parse(latest) if latest else None, list(tags),
                            files if files is not None else [changelog.path(head.split("/", 1)[1])])


def test_a_release_pr_passes_when_its_title_version_and_notes_are_right():
    assert _release("test/1.5.0", "Release 1.5.0", [changelog.path("1.4.0"), changelog.path("1.5.0")]) == []
    assert _release("hotfix/1.4.1", "Release 1.4.1") == []
    assert _release("test/0.1.0", "Release 0.1.0", latest=None, tags=()) == []   # the first release


@pytest.mark.parametrize(("args", "expected"), [
    # Row "into main: titled Release M.m.p, with the branch's version".
    (("test/1.5.0", "Ship it"), "title this PR Release 1.5.0"),
    # Row "into main: the version is higher than the latest release, and has no tag".
    (("test/1.3.0", "Release 1.3.0"), "is not higher than the latest release"),
    # Row "into main: docs/changelog/M.m.p.md exists, and no other unreleased
    # version's notes exist".
    (("test/1.5.0", "Release 1.5.0", []), "add docs/changelog/1.5.0.md"),
    (("test/1.5.0", "Release 1.5.0", [changelog.path("1.5.0"), changelog.path("1.6.0")]),
     "delete docs/changelog/1.6.0.md"),
    # Row "a hotfix into main: the version is the next patch of the latest release".
    (("hotfix/1.4.2", "Release 1.4.2"), "the next hotfix of 1.4.0 is 1.4.1"),
])
def test_a_release_pr_names_each_problem(args, expected):
    problems = _release(*args)
    assert len(problems) == 1, problems
    assert expected in problems[0]


def test_a_release_pr_is_rejected_while_its_notes_still_have_the_template_s_placeholder():
    # Row "into main: the notes' Highlights are written". Released notes are
    # published as they stand, so a draft cannot ship.
    notes = [changelog.path("1.5.0")]
    draft = release_problems("test/1.5.0", "Release 1.5.0", Version.parse("1.4.0"), ["v1.4.0"], notes,
                             changelog.template("1.5.0"))
    assert len(draft) == 1
    assert "write the Highlights in docs/changelog/1.5.0.md" in draft[0]
    written = changelog.template("1.5.0").replace(changelog.PLACEHOLDER, "Faster solvers.")
    assert release_problems("test/1.5.0", "Release 1.5.0", Version.parse("1.4.0"), ["v1.4.0"], notes, written) == []


def test_a_release_pr_for_a_tagged_version_or_a_hotfix_before_any_release_is_rejected():
    tagged = _release("test/1.5.0", "Release 1.5.0", tags=("v1.4.0", "v1.5.0"))
    assert any("v1.5.0 already exists" in problem for problem in tagged)
    early = _release("hotfix/0.0.1", "Release 0.0.1", latest=None, tags=())
    assert any("nothing has been released" in problem for problem in early)
