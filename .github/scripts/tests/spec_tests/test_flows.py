"""The policy end to end: people's PRs, CI's branch-policy, and CD's reactions.

Each test plays a task or a case from docs/Branch and Release Policy.md against
a mock of GitHub (tests/github_mock.py). A person pushes, opens PRs and
presses merge buttons; CI judges every PR before it merges; CD reacts to every
push as cd.yml's triggers would; GitHub's auto-merge merges what CD left to it.
Each test checks what ends up on the branches, file by file, because the
failures the policy guards against are silent ones.
"""
import pytest
from release_tools import changelog
from release_tools.flows import cd_sync, cd_tag

from tests.github_mock import MockRepository

# Each scenario drives hundreds of git commands across three repositories.
pytestmark = pytest.mark.slow


def _problems(github: MockRepository, number: int) -> str:
    return "\n".join(github.verdict(number)["problems"])


# ── Make a change ────────────────────────────────────────────────────────────

def test_a_change_is_squashed_into_dev_and_cd_deletes_its_branch(tmp_path):
    github = MockRepository(tmp_path)
    github.push("feature/solver", {"solver.py": "x\n"}, start="dev")
    number = github.pr("feature/solver", "dev", "Add a solver")

    assert github.verdict(number) == {"ok": True, "merge": "squash", "problems": [], "summary": ""}
    github.merge(number)

    assert github.read("dev", "solver.py") == "x\n"
    assert len(github.origin.parents("refs/heads/dev")) == 1
    assert not github.exists("feature/solver")
    assert github.failed_runs == []


# ── Start the release ────────────────────────────────────────────────────────

def test_a_release_is_staged_from_dev_and_its_prs_are_listed_for_the_notes(tmp_path):
    github = MockRepository(tmp_path)
    feature = github.side("feature/a", "dev", "Add a", {"a": "x\n"})
    fix = github.side("bugfix/b", "dev", "Fix b", {"b": "x\n"})
    github.side("chore/c", "dev", "Tidy c", {"c": "x\n"})
    merged = github.side("feature/d", "dev", "Add d", {"d": "x\n"}, method="merge")   # the wrong button
    assert not github.exists(f"repair/{merged}")                      # harmless on a side branch

    github.create("test/0.1.0", "dev")

    # Creating the branch makes no commit, and CD tags nothing for it.
    assert github.sha("test/0.1.0") == github.sha("dev")
    assert github.candidates("0.1.0") == []
    # Every PR into the test branch lists the whole release so far, for its notes.
    github.push("chore/notes-0.1.0", {changelog.path("0.1.0"): changelog.template("0.1.0")}, start="test/0.1.0")
    notes = github.pr("chore/notes-0.1.0", "test/0.1.0", "Start the 0.1.0 release notes")
    summary = github.verdict(notes)["summary"]
    for line in (f"- Add a (#{feature})", f"- Fix b (#{fix})", f"- Add d (#{merged})"):
        assert line in summary
    assert "Tidy c" not in summary
    github.merge(notes)
    testfix = github.side("testfix/e", "test/0.1.0", "Fix e", {"e": "x\n"})

    github.push("chore/notes-more", {changelog.path("0.1.0"): "# 0.1.0\n\nA release.\n"}, start="test/0.1.0")
    summary = github.verdict(github.pr("chore/notes-more", "test/0.1.0", "Write the 0.1.0 notes"))["summary"]
    assert f"- Fix e (#{testfix})" in summary                       # a test fix is listed with the fixes
    assert f"- Add a (#{feature})" in summary
    assert github.candidates("0.1.0") == ["v0.1.0-rc1", "v0.1.0-rc2"]
    assert github.failed_runs == []


def test_a_test_branch_made_from_a_dev_that_lacks_a_hotfix_gets_it_by_a_pr_from_main(tmp_path):
    github = MockRepository(tmp_path, {"code": "bug\n"})
    github.release("0.1.0")
    github.auto_merge_paused = True
    github.hotfix("0.1.1", {"code": "fixed\n"})
    (into_dev,) = github.pulls(head="main")                          # not merged yet

    github.create("test/0.2.0", "dev")

    # CD's only work on a creation: the PR from main, as after a hotfix.
    (into_test,) = github.pulls(head="main", base="test/0.2.0")
    assert "0.1.1" in into_test.title                                # it names the release it brings
    assert into_test.auto_merge
    assert github.candidates("0.2.0") == []
    github.auto_merge_paused = False
    github.run_cd()

    assert github.read("test/0.2.0", "code") == "fixed\n"
    assert github.read("dev", "code") == "fixed\n"
    assert github.api.pulls[into_dev.number].state == "merged"
    assert github.failed_runs == []


def test_a_test_branch_that_breaks_a_rule_can_receive_nothing(tmp_path):
    github = MockRepository(tmp_path)
    github.release("0.1.0")

    # Its name; its version; another release staged. CD checks nothing when a
    # branch is created, and deletes nothing: every PR into it fails instead.
    for branch, reason in [("test/0.2", "is not of the form test/M.m.0"),
                           ("test/0.0.0", "not higher than the latest release, 0.1.0")]:
        github.create(branch, "main")
        github.push(f"testfix/into-{branch[5:]}", {"x": "1\n"}, start=branch)
        assert reason in _problems(github, github.pr(f"testfix/into-{branch[5:]}", branch, "Fix")), branch
        assert github.exists(branch)
    github.create("test/0.2.0", "main")
    github.create("test/0.3.0", "main")
    github.push("testfix/two", {"x": "1\n"}, start="test/0.2.0")
    two = github.pr("testfix/two", "test/0.2.0", "Fix")
    assert "test/0.3.0 is staged too" in _problems(github, two)

    github.delete("test/0.3.0")

    assert github.verdict(two)["ok"]
    assert github.failed_runs == []


def test_a_version_change_is_done_by_hand_in_three_steps(tmp_path):
    github = MockRepository(tmp_path)
    github.stage("0.1.0")
    github.push("testfix/pending", {"p": "x\n"}, start="test/0.1.0")
    pending = github.pr("testfix/pending", "test/0.1.0", "Pending fix")

    github.create("test/1.0.0", "test/0.1.0")                       # 1. the new branch
    assert "staged too" in _problems(github, pending)
    github.api.update_pull(pending, base="test/1.0.0")              # 2. Edit, next to the PR's title
    github.delete("test/0.1.0")                                     # 3. the old branch

    assert github.verdict(pending)["ok"]
    github.merge(pending)
    assert github.candidates("1.0.0") == ["v1.0.0-rc1"]
    assert github.failed_runs == []


def test_candidates_start_with_the_first_merged_pr_and_are_never_published(tmp_path):
    github = MockRepository(tmp_path)
    github.create("test/0.1.0", "main")
    assert github.candidates("0.1.0") == []                          # its creation is not tagged

    github.side("chore/notes", "test/0.1.0", "Notes", {changelog.path("0.1.0"): changelog.template("0.1.0")})
    assert github.candidates("0.1.0") == ["v0.1.0-rc1"]
    assert github.sha("refs/tags/v0.1.0-rc1") == github.sha("test/0.1.0")
    github.side("testfix/x", "test/0.1.0", "Fix x", {"x": "1\n"})

    assert github.candidates("0.1.0") == ["v0.1.0-rc1", "v0.1.0-rc2"]
    # only releases reach PyPI, and only a release gets a GitHub Release
    assert github.pypi == []
    assert github.api.releases == []


# ── Bring in more work from dev ──────────────────────────────────────────────

def test_later_work_from_dev_is_brought_in_with_a_merge_commit(tmp_path):
    github = MockRepository(tmp_path)
    first = github.side("feature/a", "dev", "Add a", {"a": "x\n"})
    github.stage("0.1.0")
    later = github.side("feature/e", "dev", "Add e", {"e": "x\n"})

    number = github.pr("dev", "test/0.1.0", "Bring e into 0.1.0")
    verdict = github.verdict(number)
    assert verdict["merge"] == "merge"
    assert f"- Add e (#{later})" in verdict["summary"]
    assert f"- Add a (#{first})" in verdict["summary"]                 # the whole release, as before
    github.merge(number)

    assert github.origin.parents("refs/heads/test/0.1.0")[1] == github.sha("dev")
    assert github.read("test/0.1.0", "e") == "x\n"
    assert github.candidates("0.1.0") == ["v0.1.0-rc1", "v0.1.0-rc2"]
    assert github.exists("dev")                                      # CD never deletes a mainline
    assert github.failed_runs == []


# ── Ship it ──────────────────────────────────────────────────────────────────

def test_a_release_is_merged_tagged_published_and_synced_back_into_dev(tmp_path):
    github = MockRepository(tmp_path, {"a": "0\n", "b": "0\n", "c": "0\n"})
    issue = github.open_issue()
    # Commits carry only their PR's title: the issue is named in the PR's description.
    feature = github.side("feature/a", "dev", "Add a", {"a": "1\n"}, body=f"Fixes #{issue}")
    github.stage("0.1.0", "# 0.1.0\n\nThe first release.\n")
    fix = github.side("testfix/b", "test/0.1.0", "Fix b", {"b": "fix\n"})
    github.side("feature/c", "dev", "Add c", {"c": "1\n"})          # dev moves on
    github.push("testfix/pending", {"p": "x\n"}, start="test/0.1.0")
    pending = github.pr("testfix/pending", "test/0.1.0", "A fix that missed the release")
    head, before = github.sha("test/0.1.0"), github.sha("main")
    release_pr = github.pr("test/0.1.0", "main", "Release 0.1.0")
    summary = github.verdict(release_pr)["summary"]                  # to check the notes against
    assert f"- Add a (#{feature})" in summary
    assert f"- Fix b (#{fix})" in summary
    assert "Add c" not in summary                                    # dev moved on after staging

    release = github.merge(release_pr)

    assert github.origin.parents(release) == [before, head]          # a merge commit
    assert github.sha("refs/tags/v0.1.0") == release
    # The Release's title names the version, so its text drops the notes' heading.
    assert github.api.releases == [{"tag": "v0.1.0", "title": "FRLab 0.1.0", "notes": "The first release.\n"}]
    assert "0.1.0" in github.pypi
    assert github.api.issues[issue] == "closed"
    assert (issue, "Released in v0.1.0.") in github.api.comments
    # the test branch stays, as it was released; the PRs into it are closed
    assert github.sha("test/0.1.0") == head
    assert github.api.pulls[pending].state == "closed"
    # the PR from main merged itself: dev has the test fix and the notes
    assert [github.read("dev", name) for name in "abc"] == ["1\n", "fix\n", "1\n"]
    assert github.read("dev", changelog.path("0.1.0")) == "# 0.1.0\n\nThe first release.\n"
    assert github.contains("dev", release)
    # The PR from main names the release; its merge commit, which CD words, is
    # its title and number alone, like every commit a PR makes.
    (sync,) = [number for number, pull in github.api.pulls.items() if pull.head == "main"]
    assert "0.1.0" in github.api.pulls[sync].title
    assert github.origin.message("refs/heads/dev").strip() == f"{github.api.pulls[sync].title} (#{sync})"
    assert github.origin.out("log", "--first-parent", "--format=%H", "refs/heads/main").split() == [
        release, before]                                             # one commit per release
    assert github.pulls() == []
    assert github.failed_runs == []
    # CD's jobs change nothing when they run again
    assert cd_tag(github.cd, "main", release)[1] is None
    cd_sync(github.cd, "main", release)
    assert github.pulls() == []


def test_a_refused_auto_merge_warns_and_leaves_the_pr_from_main_to_merge_by_hand(tmp_path):
    github = MockRepository(tmp_path)
    github.stage("0.1.0")
    github.push("testfix/pending", {"p": "x\n"}, start="test/0.1.0")
    pending = github.pr("testfix/pending", "test/0.1.0", "A fix that missed the release")
    # What 0.1.0's own release met: the sync job's token could not turn auto-merge on.
    github.api.auto_merge_refusal = "Resource not accessible by integration"

    release = github.ship("0.1.0")

    assert github.sha("refs/tags/v0.1.0") == release
    (from_main,) = github.pulls(head="main", base="dev")
    assert not from_main.auto_merge
    (warning,) = github.warnings
    assert warning.startswith(f"sync: GitHub refused auto-merge for #{from_main.number} "
                              "(Resource not accessible by integration). Merge it by hand")
    assert github.notices == []
    # A warning is not a failure: cleanup still ran after sync.
    assert github.failed_runs == []
    assert github.api.pulls[pending].state == "closed"
    assert not github.contains("dev", release)

    github.merge(from_main.number)                                    # Create a merge commit, by hand

    assert github.contains("dev", release)
    assert github.pulls() == []
    assert github.failed_runs == []


def test_a_release_pr_is_held_until_it_contains_main(tmp_path):
    github = MockRepository(tmp_path, {"code": "bug\n"})
    github.release("0.1.0")
    github.stage("0.2.0")
    github.auto_merge_paused = True

    github.hotfix("0.1.1", {"code": "fixed\n"})                     # during staging

    (sync,) = github.pulls(head="main")
    assert sync.base == "test/0.2.0"
    assert "0.1.1" in sync.title
    assert sync.auto_merge
    assert github.pulls(base="dev") == []                            # dev gets it with the release
    held = github.pr("test/0.2.0", "main", "Release 0.2.0")
    assert "merge the PR from main into the test branch first" in _problems(github, held)
    github.auto_merge_paused = False
    github.run_cd()

    assert github.read("test/0.2.0", "code") == "fixed\n"           # no conflict: no version line
    assert github.verdict(held)["ok"]
    github.merge(held)
    assert github.read("dev", "code") == "fixed\n"
    assert github.pulls() == []
    assert github.failed_runs == []


# ── Ship a hotfix ────────────────────────────────────────────────────────────

def test_a_hotfix_with_nothing_staged_reaches_dev_by_a_pr_from_main(tmp_path):
    github = MockRepository(tmp_path, {"code": "bug\n"})
    github.release("0.1.0")
    github.side("feature/x", "dev", "Add x", {"x": "1\n"})

    github.push("hotfix/0.1.1", {changelog.path("0.1.1"): "# 0.1.1\n", "code": "fixed\n"}, start="main")
    assert github.candidates("0.1.1") == []                          # CD does not run on hotfix pushes
    assert cd_tag(github.cd, "hotfix/0.1.1", github.sha("hotfix/0.1.1"))[1] is None   # nor tags them if run
    # a maintainer may tag a candidate by hand, to share it; nothing publishes it
    github.tag("v0.1.1-rc1", "hotfix/0.1.1")
    assert github.pypi == ["0.1.0"]
    fix = github.ship("0.1.1")

    assert len(github.origin.parents(fix)) == 1                      # squashed
    assert github.sha("refs/tags/v0.1.1") == fix
    assert github.pypi == ["0.1.0", "0.1.1"]
    assert [release["tag"] for release in github.api.releases] == ["v0.1.0", "v0.1.1"]
    assert not github.exists("hotfix/0.1.1")
    assert [github.read("dev", name) for name in ("code", "x")] == ["fixed\n", "1\n"]
    assert github.contains("dev", fix)
    assert github.pulls() == []
    assert github.failed_runs == []


def test_a_second_hotfix_retitles_the_open_pr_from_main_for_itself(tmp_path):
    github = MockRepository(tmp_path, {"code": "bug\n", "more": "bug\n"})
    github.release("0.1.0")
    github.auto_merge_paused = True
    github.hotfix("0.1.1", {"code": "fixed\n"})
    (sync,) = github.pulls(head="main", base="dev")
    assert sync.title == "Sync release 0.1.1 -> dev"

    github.hotfix("0.1.2", {"more": "fixed\n"})

    # The one PR follows main, and is retitled for what it now brings.
    (retitled,) = github.pulls(head="main", base="dev")
    assert retitled.number == sync.number
    assert retitled.title == "Sync release 0.1.2 -> dev"
    assert retitled.auto_merge
    github.auto_merge_paused = False
    github.run_cd()
    assert [github.read("dev", name) for name in ("code", "more")] == ["fixed\n", "fixed\n"]
    # Its merge commit carries the new title too.
    assert github.origin.message("refs/heads/dev").strip() == f"{retitled.title} (#{sync.number})"
    assert github.pulls() == []
    assert github.failed_runs == []


def test_abandoning_a_release_is_only_deleting_its_branch(tmp_path):
    github = MockRepository(tmp_path, {"code": "bug\n"})
    github.release("0.1.0")
    github.stage("0.2.0")
    github.hotfix("0.1.1", {"code": "fixed\n"})
    # The hotfix went only into the staged release, which would bring it to dev.
    assert github.read("test/0.2.0", "code") == "fixed\n"
    assert github.read("dev", "code") == "bug\n"

    github.delete("test/0.2.0")

    # CD does not run on a deleted branch: nothing is opened for dev.
    assert github.read("dev", "code") == "bug\n"
    assert github.pulls() == []
    # A person who wants the hotfix on dev now opens the PR from main into it.
    github.merge(github.pr("main", "dev", "Sync release 0.1.1 -> dev"))
    assert github.read("dev", "code") == "fixed\n"
    assert github.pulls() == []
    assert github.failed_runs == []


# ── Resolve a conflict between mainlines ─────────────────────────────────────

def _test_fix_against_dev(tmp_path) -> MockRepository:
    """A test fix and a later dev change edit one line: the release back into dev conflicts."""
    github = MockRepository(tmp_path, {"l": "0\n", "m": "0\n"})
    github.side("feature/l", "dev", "Change l", {"l": "1\n"})
    github.stage("0.1.0")
    github.bring_dev("0.1.0")
    github.side("testfix/l", "test/0.1.0", "Fix l", {"l": "fix\n"})
    github.side("feature/l2", "dev", "Change l again", {"l": "dev\n"})
    return github


def test_a_conflicting_pr_from_main_is_resolved_on_a_sync_branch(tmp_path):
    github = _test_fix_against_dev(tmp_path)
    github.ship("0.1.0")
    (from_main,) = github.pulls(head="main", base="dev")
    assert from_main.auto_merge                                       # but GitHub never merges a conflict
    assert github.read("dev", "l") == "dev\n"
    # The policy's ordinary case: sync succeeds, and says what to do next.
    assert github.notices == [(f"sync: #{from_main.number} conflicts in l. Resolve it on a branch "
                               f"sync/main-to-dev made from dev; #{from_main.number} then closes by itself.")]
    # The PR itself says what to do, in a comment: its description stays one sentence.
    (comment,) = [text for number, text in github.api.comments if number == from_main.number]
    assert "sync/main-to-dev" in comment
    assert github.warnings == []
    assert github.failed_runs == []

    github.sync("sync/main-to-dev", {"l": "both\n"})

    assert github.read("dev", "l") == "both\n"
    assert github.api.pulls[from_main.number].state == "merged"       # by GitHub, once dev contains main
    assert not github.exists("sync/main-to-dev")
    assert github.pulls() == []
    github.side("feature/m", "dev", "Change m", {"m": "1\n"})
    github.stage("0.2.0")
    github.bring_dev("0.2.0")                                         # the next release starts clean
    assert [github.read("test/0.2.0", name) for name in "lm"] == ["both\n", "1\n"]
    assert github.failed_runs == []


def test_a_conflicting_pr_from_dev_is_resolved_on_a_sync_branch(tmp_path):
    github = MockRepository(tmp_path, {"l": "0\n"})
    github.side("feature/l", "dev", "Change l", {"l": "1\n"})
    github.stage("0.1.0")
    github.side("testfix/l", "test/0.1.0", "Fix l", {"l": "fix\n"})
    github.side("feature/l2", "dev", "Change l again", {"l": "dev\n"})
    staging = github.pr("dev", "test/0.1.0", "Bring l2 into 0.1.0")
    assert github.api.conflicts(staging) == ("l",)

    sync = github.sync("sync/dev-to-0.1.0", {"l": "both\n"})

    assert github.verdict(sync)["merge"] == "merge"
    assert github.api.pulls[staging].state == "merged"
    assert github.read("test/0.1.0", "l") == "both\n"
    assert github.candidates("0.1.0")[-1] == "v0.1.0-rc3"
    github.ship("0.1.0")
    assert github.read("dev", "l") == "both\n"                       # no conflict the second time
    assert github.pulls() == []
    assert github.failed_runs == []


def test_branch_policy_checks_what_a_sync_branch_carries(tmp_path):
    github = _test_fix_against_dev(tmp_path)
    github.auto_merge_paused = True
    github.ship("0.1.0")

    def problems(branch, start, source, files, resolve=True):
        github.merged_into(branch, start, source, files, resolve)
        return _problems(github, github.pr(branch, start, "Sync"))

    # Rows "its name's destination is the PR's base".
    assert "cannot merge into dev" in problems("sync/main-to-0.1.0", "dev", "origin/main", {"l": "both\n"})
    # "no changed file still holds conflict markers".
    assert "l still has conflict markers" in problems("sync/main-to-dev", "dev", "origin/main", {}, resolve=False)
    github.delete("sync/main-to-dev")
    # "it brings nothing else": here, a third mainline's commits.
    github.stage("0.2.0")
    github.merged_into("sync/main-to-dev", "dev", "origin/main", {"l": "both\n"})
    github.merged_into("sync/main-to-dev", "sync/main-to-dev", "origin/test/0.2.0", {})
    assert "not part of this sync" in _problems(github, github.pr("sync/main-to-dev", "dev", "Sync"))
    github.delete("sync/main-to-dev")
    # "it brings commits of the source that the base lacks".
    github.push("sync/main-to-0.2.0", {"x": "1\n"}, start="test/0.2.0")
    assert "nothing to sync" in _problems(github, github.pr("sync/main-to-0.2.0", "test/0.2.0", "Sync"))


# ── Which merge button to use: repairs ───────────────────────────────────────

def test_a_squash_between_mainlines_is_repaired_before_anything_else(tmp_path):
    github = MockRepository(tmp_path, {"a": "0\n"})
    github.stage("0.1.0")
    github.side("feature/a", "dev", "Add a", {"a": "1\n"})
    staging = github.pr("dev", "test/0.1.0", "Bring a into 0.1.0")
    github.auto_merge_paused = True

    github.merge(staging, "squash")                                   # the wrong button

    (repair,) = github.pulls(head=f"repair/{staging}")
    assert f"#{staging}" in repair.title
    # CD's repair commit is one line, like every commit on a mainline.
    (line,) = github.origin.message(f"refs/heads/repair/{staging}").strip().splitlines()
    assert f"#{staging}" in line
    assert repair.auto_merge
    assert github.verdict(repair.number)["merge"] == "merge"
    assert github.candidates("0.1.0") == ["v0.1.0-rc1"]              # no candidate until it is repaired
    github.auto_merge_paused = False
    github.run_cd()

    assert github.candidates("0.1.0") == ["v0.1.0-rc1", "v0.1.0-rc2"]
    assert github.sha("refs/tags/v0.1.0-rc2") == github.sha("test/0.1.0")
    assert github.contains("test/0.1.0", github.api.pulls[staging].head_sha)
    assert github.read("test/0.1.0", "a") == "1\n"                   # the repair changed no files
    github.side("feature/a2", "dev", "Rework a", {"a": "2\n"})
    github.bring_dev("0.1.0")                                         # clean again
    assert github.read("test/0.1.0", "a") == "2\n"
    assert not github.exists(f"repair/{staging}")
    assert github.pulls() == []
    assert github.failed_runs == []


def test_a_repair_whose_auto_merge_is_refused_warns_and_is_merged_by_hand(tmp_path):
    github = MockRepository(tmp_path, {"a": "0\n"})
    github.stage("0.1.0")
    github.side("feature/a", "dev", "Add a", {"a": "1\n"})
    staging = github.pr("dev", "test/0.1.0", "Bring a into 0.1.0")
    github.api.auto_merge_refusal = "Resource not accessible by integration"

    github.merge(staging, "squash")                                   # the wrong button

    (repair,) = github.pulls(head=f"repair/{staging}")
    assert not repair.auto_merge
    (warning,) = github.warnings
    assert warning.startswith(f"repair: GitHub refused auto-merge for #{repair.number}")
    assert github.failed_runs == []
    assert github.candidates("0.1.0") == ["v0.1.0-rc1"]              # still waiting for the repair

    github.merge(repair.number)                                       # Create a merge commit, by hand

    assert github.candidates("0.1.0") == ["v0.1.0-rc1", "v0.1.0-rc2"]
    assert github.contains("test/0.1.0", github.api.pulls[staging].head_sha)
    assert not github.exists(f"repair/{staging}")
    assert github.pulls() == []
    assert github.failed_runs == []


def test_a_squashed_release_is_repaired_then_tagged_and_synced(tmp_path):
    github = MockRepository(tmp_path, {"a": "0\n", "code": "bug\n"})
    github.release("0.1.0")
    github.side("feature/a", "dev", "Add a", {"a": "1\n"})
    github.stage("0.2.0")
    github.bring_dev("0.2.0")
    head = github.sha("test/0.2.0")
    release_pr = github.pr("test/0.2.0", "main", "Release 0.2.0")
    github.auto_merge_paused = True

    squash = github.merge(release_pr, "squash")

    assert not github.exists("refs/tags/v0.2.0")
    assert github.pulls(head="main") == []                            # nothing synced from it yet
    (repair,) = github.pulls(head=f"repair/{release_pr}")
    assert repair.base == "main"
    # main holds an untagged release: a hotfix must wait for the repair
    github.push("hotfix/0.1.1", {changelog.path("0.1.1"): "# 0.1.1\n", "code": "fixed\n"}, start="main")
    hotfix = github.pr("hotfix/0.1.1", "main", "Release 0.1.1")
    assert f"repair #{repair.number}" in _problems(github, hotfix)
    github.api.update_pull(hotfix, state="closed")
    github.auto_merge_paused = False
    github.run_cd()

    # main: the squash, then the repair PR's merge, whose repair commit records
    # the release head without changing files
    release = github.sha("main")
    first, repair_commit = github.origin.parents(release)
    assert first == squash
    assert github.origin.parents(repair_commit) == [squash, head]
    assert github.origin.tree(release) == github.origin.tree(squash)
    assert github.sha("refs/tags/v0.2.0") == release
    assert github.read("dev", "a") == "1\n"
    assert github.contains("dev", release)
    assert github.pulls() == []
    assert github.failed_runs == []


# ── Problems and questions ───────────────────────────────────────────────────

def test_a_released_test_branch_stays_and_refuses_prs(tmp_path):
    github = MockRepository(tmp_path)
    github.release("0.1.0")
    released = github.sha("test/0.1.0")

    github.push("testfix/late", {"late": "x\n"}, start="test/0.1.0")
    late = github.pr("testfix/late", "test/0.1.0", "Too late")
    assert "0.1.0 has shipped" in _problems(github, late)
    github.stage("0.2.0")                                             # it is not staged
    github.ship("0.2.0")

    assert github.sha("test/0.1.0") == released
    assert github.exists("test/0.2.0")
    assert github.candidates("0.1.0") == ["v0.1.0-rc1"]
    assert github.failed_runs == []


def test_a_side_branch_made_from_another_mainline_is_rejected(tmp_path):
    github = MockRepository(tmp_path)
    github.stage("0.1.0")
    github.push("feature/wrong", {"w": "x\n"}, start="test/0.1.0")

    assert "start it from dev" in _problems(github, github.pr("feature/wrong", "dev", "Wrong base"))
