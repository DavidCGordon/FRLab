"""The rulesets in .github/rulesets/, against "Repository setup" in
docs/Branch and Release Policy.md.

What matters most is what the App may do without a PR: CD never pushes to,
creates or deletes a mainline, so the App bypasses only the rules for creating
v* tags and creating repair/ branches. Then even a leaked key cannot change or
remove a mainline, or move a release tag. Besides the App, only repository
admins bypass anything: they may create candidate tags by hand, to share a
hotfix for testing, but never a release tag, which starts publishing.
"""
import json
from pathlib import Path

RULESETS = Path(__file__).resolve().parents[2] / "rulesets"
ACTIONS = 15368                  # GitHub Actions' App ID: the source of every required check
APP = {"actor_id": "BOT_APP_ID", "actor_type": "Integration", "bypass_mode": "always"}
ADMIN = {"actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "always"}


def _rulesets() -> dict[str, dict]:
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(RULESETS.glob("*.json"))}


def _rules(ruleset: dict) -> dict[str, dict]:
    return {rule["type"]: rule.get("parameters", {}) for rule in ruleset["rules"]}


def _targets(ruleset: dict) -> list[str]:
    return ruleset["conditions"]["ref_name"]["include"]


def _branch_ruleset(ref: str) -> dict:
    (ruleset,) = [r for r in _rulesets().values() if _targets(r) == [ref] and "pull_request" in _rules(r)]
    return ruleset


def _checks(rules: dict) -> list[tuple[str, int]]:
    return sorted((check["context"], check["integration_id"])
                  for check in rules["required_status_checks"]["required_status_checks"])


def test_the_app_bypasses_only_tag_creation_and_repair_branch_creation():
    bypassed = {(tuple(_targets(r)), tuple(sorted(_rules(r)))) for r in _rulesets().values() if APP in r["bypass_actors"]}

    assert bypassed == {(("refs/tags/v*",), ("creation",)), (("refs/tags/v*-rc*",), ("creation",)),
                        (("refs/heads/repair/**",), ("creation",))}
    for ruleset in _rulesets().values():
        assert ruleset["bypass_actors"] in ([], [APP], [APP, ADMIN]), ruleset["name"]


def test_only_the_app_creates_a_release_tag_and_admins_may_create_a_candidate_tag():
    tags = {tuple(_targets(r)): r for r in _rulesets().values() if sorted(_rules(r)) == ["creation"]
            and _targets(r)[0].startswith("refs/tags/")}

    release = tags[("refs/tags/v*",)]
    assert release["conditions"]["ref_name"]["exclude"] == ["refs/tags/v*-rc*"]
    assert release["bypass_actors"] == [APP]                       # a release tag starts publishing
    assert tags[("refs/tags/v*-rc*",)]["bypass_actors"] == [APP, ADMIN]


def test_nobody_may_move_or_delete_a_version_tag():
    (fixed,) = [r for r in _rulesets().values() if _targets(r) == ["refs/tags/v*"] and "update" in _rules(r)]
    assert sorted(_rules(fixed)) == ["deletion", "update"]
    assert fixed["conditions"]["ref_name"]["exclude"] == []        # candidates included
    assert fixed["bypass_actors"] == []


def test_main_takes_prs_up_to_date_with_main_and_is_never_deleted_or_force_pushed():
    ruleset = _branch_ruleset("refs/heads/main")
    rules = _rules(ruleset)

    # Squash for hotfixes; a merge commit for releases and repairs.
    assert sorted(rules["pull_request"]["allowed_merge_methods"]) == ["merge", "squash"]
    assert rules["required_status_checks"]["strict_required_status_checks_policy"] is True
    assert _checks(rules) == [("branch-policy", ACTIONS), ("tests-passed", ACTIONS)]
    assert {"deletion", "non_fast_forward"} <= set(rules)
    assert "required_linear_history" not in rules                  # releases are merge commits


def test_dev_and_test_branches_take_both_merge_methods_through_prs_only():
    for ref in ("refs/heads/dev", "refs/heads/test/**"):
        rules = _rules(_branch_ruleset(ref))
        assert sorted(rules["pull_request"]["allowed_merge_methods"]) == ["merge", "squash"], ref
        assert rules["pull_request"]["required_approving_review_count"] == 0, ref
        assert _checks(rules) == [("branch-policy", ACTIONS), ("tests-passed", ACTIONS)], ref
        assert "non_fast_forward" in rules, ref
    assert "deletion" in _rules(_branch_ruleset("refs/heads/dev"))
    test = _rules(_branch_ruleset("refs/heads/test/**"))
    # Anyone with write access creates and deletes test branches; a new one has
    # no checks yet.
    assert "deletion" not in test
    assert "creation" not in test
    assert test["required_status_checks"]["do_not_enforce_on_create"]
    assert not [r for r in _rulesets().values() if "refs/heads/test/**" in _targets(r) and "pull_request" not in _rules(r)]


def test_only_the_app_creates_repair_branches_and_other_names_cannot_be_created():
    (repairs,) = [r for r in _rulesets().values() if _targets(r) == ["refs/heads/repair/**"]]
    assert sorted(_rules(repairs)) == ["creation"]
    assert repairs["bypass_actors"] == [APP]
    (names,) = [r for r in _rulesets().values() if _targets(r) == ["~ALL"]]
    assert sorted(_rules(names)) == ["creation"]
    assert sorted(names["conditions"]["ref_name"]["exclude"]) == sorted(
        f"refs/heads/{name}" for name in ("main", "dev", "test/**", "sync/**", "repair/**", "feature/**",
                                          "bugfix/**", "chore/**", "testfix/**", "hotfix/**"))
    assert names["bypass_actors"] == []


def test_merge_policy_informs_and_is_not_required():
    for ruleset in _rulesets().values():
        rules = _rules(ruleset)
        if "required_status_checks" in rules:
            contexts = [check["context"] for check in rules["required_status_checks"]["required_status_checks"]]
            assert "merge-policy" not in contexts
