"""Delta: CD no longer reacts to a deleted test branch.

Migration guarded: abandoning a staged release used to start CD's
``test-deleted`` job, on a ``delete`` trigger, which opened a PR from ``main``
into ``dev``. Abandoning is now only deleting the branch; a person opens that
PR if they want it (docs/contributing/Problems and Questions.md, "How do I
abandon the staged release?"). The intended behavior is specified in
``spec_tests/test_ci_workflow.py`` and ``spec_tests/test_flows.py``; this file
only checks that no piece of the old mechanism is left behind.

Delete this file once the change is on ``main``.
"""
import release_tools.__main__ as cli
from release_tools import flows

from tests.spec_tests.test_ci_workflow import CD, _trigger


def test_cd_has_no_delete_trigger():
    assert "delete" not in _trigger(CD)


def test_the_test_deleted_job_and_command_are_gone():
    assert "test-deleted" not in CD.read_text(encoding="utf-8")
    assert "test-deleted" not in (cli.__doc__ or "")
    assert not hasattr(flows, "on_test_branch_deleted")
