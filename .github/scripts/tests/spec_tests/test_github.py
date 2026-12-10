"""The GitHub API calls the tooling makes, checked without a network.

``Hub`` reaches GitHub through the ``gh`` command line. These tests replace
that one call with a recorder, so they check the requests made and how the
answers are read, which is where a mistake would otherwise only show on GitHub.
"""
from release_tools.github import Hub


def _pull_data(**changes):
    data = {"number": 7, "node_id": "PR_node7", "title": "Sync release 0.4.0 -> dev", "body": None,
            "state": "open", "merged_at": None, "merge_commit_sha": None, "auto_merge": None, "labels": [],
            "head": {"ref": "sync/main-to-dev", "sha": "a" * 40, "repo": {"full_name": "o/r"}},
            "base": {"ref": "dev", "repo": {"full_name": "o/r"}}}
    data.update(changes)
    return data


def _hub(answers):
    """A Hub whose gh calls are recorded, answered from ``answers`` in order."""
    hub = Hub("o/r", "token")
    calls = []

    def fake_gh(*args, body=None, parse=True):
        calls.append((args, body))
        return answers.pop(0) if answers else None
    hub._gh = fake_gh
    return hub, calls


def test_a_pull_request_reads_its_state_merge_commit_and_auto_merge():
    merged = _pull_data(state="closed", merged_at="2026-11-25T00:00:00Z", merge_commit_sha="b" * 40,
                        auto_merge={"merge_method": "merge"})
    hub, calls = _hub([merged, _pull_data(state="closed"), _pull_data(head={"ref": "feature/x", "sha": "c" * 40,
                                                                          "repo": {"full_name": "fork/r"}})])

    pull = hub.pull(7)
    assert (pull.state, pull.merge_sha, pull.auto_merge, pull.node_id) == ("merged", "b" * 40, True, "PR_node7")
    assert calls[0][0][:4] == ("api", "--method", "GET", "repos/o/r/pulls/7")
    assert hub.pull(7).state == "closed"                       # closed without merging
    assert hub.pull(7).from_fork


def test_auto_merge_is_turned_on_with_a_merge_commit_and_off_by_the_pr_s_node():
    hub, calls = _hub([_pull_data(), None, _pull_data(), None])

    hub.enable_auto_merge(7, "Sync release 0.4.0 -> dev (#7)")
    hub.disable_auto_merge(7)

    (enable, _), (disable, _) = calls[1], calls[3]
    assert enable[:2] == ("api", "graphql")
    assert "enablePullRequestAutoMerge" in " ".join(enable)
    assert "mergeMethod: MERGE" in " ".join(enable)
    assert "id=PR_node7" in enable
    # The merge commit is the headline alone, as every commit on a mainline is.
    assert "headline=Sync release 0.4.0 -> dev (#7)" in enable
    assert 'commitBody: ""' in " ".join(enable)
    assert "disablePullRequestAutoMerge" in " ".join(disable)
    assert "id=PR_node7" in disable


def test_closing_an_issue_comments_and_closes_only_an_open_issue():
    hub, calls = _hub([{"number": 3, "state": "open"}, None, None])
    assert hub.close_issue(3, "Released in v0.4.0.") is True
    assert [args[2:4] for args, _ in calls] == [("GET", "repos/o/r/issues/3"), ("POST", "repos/o/r/issues/3/comments"),
                                                ("PATCH", "repos/o/r/issues/3")]
    assert calls[1][1] == {"body": "Released in v0.4.0."}
    assert calls[2][1] == {"state": "closed", "state_reason": "completed"}

    # already closed, or a pull request rather than an issue: left alone
    for answer in ({"number": 3, "state": "closed"}, {"number": 3, "state": "open", "pull_request": {}}):
        hub, calls = _hub([answer])
        assert hub.close_issue(3, "x") is False
        assert len(calls) == 1
