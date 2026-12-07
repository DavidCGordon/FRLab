"""The git behaviour the policy rests on, shown on throwaway repositories.

Squash into a mainline; merge commit between mainlines ("Why merge commits
between mainlines?" in docs/Branch and Release Policy.md). These tests play
that rule over whole release cycles, and show what goes wrong without it, and
what the repair commit restores. A squash here is what GitHub's squash button
makes; a merge, what its merge button makes. Each test checks file contents:
the failures a merge commit prevents are silent ones.
"""
from tests.gitrepo import Repo


def merge(repo: Repo, source: str, target: str, message: str = "merge") -> str:
    """Merge ``source`` into ``target`` with a merge commit, as GitHub's merge button does."""
    repo.git.run("checkout", "-q", target)
    repo.git.run("reset", "-q", "--hard")
    repo.git.run("merge", "--no-ff", "-q", "-m", message, source)
    return repo.git.sha("HEAD")


def test_merge_commits_between_mainlines_stay_clean_across_release_cycles(tmp_path):
    # Three cycles. In each, the test branch is created from dev, dev re-edits
    # a line that is already staged and reverts another, which a later PR
    # brings in, a test fix lands, the release is merged into main and back
    # into dev; in the first, a hotfix ships during staging. Every merge is
    # clean, nothing a test fix or hotfix did is undone, and main's first
    # parents are one commit per release and per hotfix.
    repo = Repo(tmp_path, {name: "0\n" for name in "abcdh"})
    repo.branch("dev", "main")
    for k in (1, 2, 3):
        test = f"test/0.{k}.0"
        repo.commit("dev", {"a": f"f{k}\n", "d": f"d{k}\n"})
        repo.branch(test, "dev")
        repo.commit(test, {"b": f"t{k}\n"})                                  # a test fix
        repo.commit("dev", {"a": f"late{k}\n", "d": f"d{k - 1}\n" if k > 1 else "0\n"})   # re-edit, revert
        merge(repo, "dev", test, f"Bring the re-edit into 0.{k}.0")
        if k == 1:                                                           # a hotfix during staging
            repo.branch("hotfix/0.0.1", "main")
            repo.commit("hotfix/0.0.1", {"h": "fixed\n"})
            repo.squash("hotfix/0.0.1", "main", "Release 0.0.1 (#1)")
            merge(repo, "main", test, "Sync release 0.0.1 -> test")
        repo.commit("dev", {"c": f"g{k}\n"})                                 # dev moves on
        merge(repo, test, "main", f"Release 0.{k}.0")
        merge(repo, "main", "dev", f"Sync release 0.{k}.0 -> dev")

    assert [repo.read("dev", name) for name in "abcdh"] == ["late3\n", "t3\n", "g3\n", "d2\n", "fixed\n"]
    assert [repo.read("main", name) for name in "abcdh"] == ["late3\n", "t3\n", "g2\n", "d2\n", "fixed\n"]
    first_parents = repo.git.out("log", "--first-parent", "--format=%s", "main").splitlines()
    assert first_parents == ["Release 0.3.0", "Release 0.2.0", "Release 0.1.0", "Release 0.0.1 (#1)", "initial"]


def test_a_squash_between_mainlines_makes_the_next_merge_conflict(tmp_path):
    # Why a squash between mainlines needs a repair: the destination gets the
    # changes without the history, so the next merge compares against an older
    # common ancestor, and a line dev edited again conflicts with itself.
    repo = Repo(tmp_path, {"a": "0\n"})
    repo.branch("dev", "main")
    repo.commit("dev", {"a": "1\n"})
    repo.branch("test/0.1.0", "main")
    repo.squash("dev", "test/0.1.0", "Bring dev in (#2)")                    # the wrong button
    repo.commit("dev", {"a": "2\n"})

    assert repo.git.merge("test/0.1.0", "dev").conflicts == ("a",)


def test_a_squash_between_mainlines_silently_undoes_a_revert(tmp_path):
    # The worse failure: dev reverts a change that was squashed into the test
    # branch. From the older common ancestor the revert looks like no change at
    # all, so the squashed change wins, and nothing conflicts. A merge commit
    # keeps the revert.
    repo = Repo(tmp_path, {"a": "0\n"})
    repo.branch("dev", "main")
    repo.commit("dev", {"a": "1\n"})
    repo.branch("test/squashed", "main")
    repo.squash("dev", "test/squashed", "Bring dev in (#2)")                  # the wrong button
    repo.branch("test/merged", "main")
    merge(repo, "dev", "test/merged")                                        # the right one
    repo.commit("dev", {"a": "0\n"})                                         # dev reverts it

    squashed, merged = repo.git.merge("test/squashed", "dev"), repo.git.merge("test/merged", "dev")

    assert squashed.conflicts == ()
    assert repo.read(squashed.tree, "a") == "1\n"                            # the revert is undone
    assert repo.read(merged.tree, "a") == "0\n"


def test_a_repair_commit_restores_the_history_a_squash_left_out(tmp_path):
    # The repair: a commit with the destination's files exactly, whose second
    # parent is the squashed PR's head. It changes nothing, and the next merge
    # starts from the right place again.
    repo = Repo(tmp_path, {"a": "0\n"})
    repo.branch("dev", "main")
    head = repo.commit("dev", {"a": "1\n"})
    repo.branch("test/0.1.0", "main")
    squash = repo.squash("dev", "test/0.1.0", "Bring dev in (#2)")
    repair = repo.git.commit(repo.git.tree(squash), [squash, head], "History repair for #2\n")
    repo.move("test/0.1.0", repair)
    repo.commit("dev", {"a": "2\n"})

    assert repo.git.tree(repair) == repo.git.tree(squash)
    merged = repo.git.merge("test/0.1.0", "dev")
    assert merged.conflicts == ()
    assert repo.read(merged.tree, "a") == "2\n"


def test_a_merge_commit_on_a_side_branch_harms_nothing(tmp_path):
    # The reverse mistake: a feature branch merged with a merge commit. dev's
    # history gains the branch's individual commits, and nothing else changes:
    # the files are the squash's, and later merges are as clean as ever.
    repo = Repo(tmp_path, {"a": "0\n", "b": "0\n"})
    repo.branch("dev", "main")
    repo.branch("feature/x", "dev")
    repo.commit("feature/x", {"a": "wip\n"}, "wip")
    repo.commit("feature/x", {"a": "done\n"}, "done")
    squashed = repo.git.merge("dev", "feature/x").tree
    merge(repo, "feature/x", "dev", "Merge pull request #3 from feature/x")
    repo.branch("test/0.1.0", "main")
    merge(repo, "dev", "test/0.1.0")
    repo.commit("dev", {"b": "later\n"})

    assert repo.git.tree("dev~1") == squashed
    assert repo.git.merge("test/0.1.0", "dev").conflicts == ()
    assert {"wip", "done", "Merge pull request #3 from feature/x"} <= set(
        repo.git.out("log", "--format=%s", "dev").splitlines())
