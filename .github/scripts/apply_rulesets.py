"""Fill in FRLab Bot's App ID, and apply the rulesets in ``.github/rulesets/``.

The ruleset files hold the placeholder ``BOT_APP_ID`` wherever the App is
named: the bypass lists that let CD create ``v*`` tags and ``repair/``
branches, which is all it may do without a PR. ``15368`` in them is GitHub
Actions' own App ID, the source of the required checks ``branch-policy`` and
``tests-passed``; actor ``5`` of type ``RepositoryRole`` is the repository's
admins, who may also create candidate tags by hand. Rulesets are described in
"Repository setup" in ``docs/Branch and Release Policy.md``, and
``tests/spec_tests/test_rulesets.py`` checks the files against it.

Usage, with the numeric App ID from FRLab Bot's settings page:

    python .github/scripts/apply_rulesets.py OWNER/REPO APP_ID --write DIR
        writes the filled-in files to DIR, to import one by one under
        Settings → Rules → Rulesets → New ruleset → Import a ruleset

    python .github/scripts/apply_rulesets.py OWNER/REPO APP_ID --apply
        creates or updates each ruleset by name, with the GitHub CLI (`gh`)
        signed in as a repository admin. A ruleset of any other name already
        on the repository is left alone: delete it by hand if it is obsolete.
"""
import json
import subprocess
import sys
from pathlib import Path

RULESETS = Path(__file__).resolve().parent.parent / "rulesets"


def fill(value, app_id: int):
    """Replace every ``"BOT_APP_ID"`` in a parsed ruleset with the App ID."""
    if value == "BOT_APP_ID":
        return app_id
    if isinstance(value, dict):
        return {key: fill(item, app_id) for key, item in value.items()}
    if isinstance(value, list):
        return [fill(item, app_id) for item in value]
    return value


def gh(*args: str, body=None):
    result = subprocess.run(["gh", *args], input=None if body is None else json.dumps(body).encode(),
                            capture_output=True, check=True)
    return json.loads(result.stdout) if result.stdout.strip() else None


def main(argv: list[str]) -> int:
    if len(argv) not in (4, 5) or argv[3] not in ("--write", "--apply"):
        print(__doc__)
        return 2
    repository, app_id = argv[1], int(argv[2])
    rulesets = {path.name: fill(json.loads(path.read_text(encoding="utf-8")), app_id)
                for path in sorted(RULESETS.glob("*.json"))}
    if argv[3] == "--write":
        out = Path(argv[4])
        out.mkdir(parents=True, exist_ok=True)
        for name, ruleset in rulesets.items():
            (out / name).write_text(json.dumps(ruleset, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {len(rulesets)} rulesets to {out}.")
        return 0
    existing = {ruleset["name"]: ruleset["id"] for ruleset in gh("api", f"repos/{repository}/rulesets")}
    for ruleset in rulesets.values():
        if ruleset["name"] in existing:
            gh("api", "--method", "PUT", f"repos/{repository}/rulesets/{existing[ruleset['name']]}",
               "--input", "-", body=ruleset)
            print(f"Updated {ruleset['name']}.")
        else:
            gh("api", "--method", "POST", f"repos/{repository}/rulesets", "--input", "-", body=ruleset)
            print(f"Created {ruleset['name']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
