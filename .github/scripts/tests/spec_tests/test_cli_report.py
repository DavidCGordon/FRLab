"""What a CD job prints: its summary, and an annotation for each notice or warning.

A job fails only by raising FlowError. A notice (a case the policy expects a
person to finish) or a warning (one that needs a person but loses nothing)
leaves the job successful, and shows on the run's page as an annotation. See
"PRs from main" in docs/contributing/Syncing and Conflicts.md.
"""
import release_tools.__main__ as cli
from release_tools.flows import NOTICE, WARNING


def test_notices_and_warnings_become_annotations_and_the_summary_keeps_every_line(tmp_path, monkeypatch, capsys):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    lines = ["Opened #4, from main into dev.",
             f"{WARNING}GitHub refused auto-merge for #4 (Resource not accessible by integration).",
             f"{NOTICE}#5 conflicts in l."]

    cli._report(lines)

    printed = capsys.readouterr().out.splitlines()
    assert "::warning::GitHub refused auto-merge for #4 (Resource not accessible by integration)." in printed
    assert "::notice::#5 conflicts in l." in printed
    assert not [line for line in printed if line.startswith("::error::")]
    assert summary.read_text(encoding="utf-8").splitlines() == lines


def test_a_job_that_only_warns_succeeds(monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(cli, "_run", lambda command: [f"{WARNING}GitHub refused auto-merge for #4 (x)."])

    assert cli.main(["release_tools", "sync"]) == 0
    assert "::warning::GitHub refused auto-merge for #4 (x)." in capsys.readouterr().out.splitlines()
