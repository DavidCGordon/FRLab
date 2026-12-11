"""The invariants that keep the three workflows safe to run, read from their files.

CI runs on pull_request_target, so its jobs run main's copy of ci.yml, and its
code checks then run the PR's code. That is safe only while no job can reach
anything worth taking: no secrets, and a token that can only read. A fork's
code also waits for a maintainer's approval. The one write access, checks:
write to post merge-policy, is held only by a job that never checks out the
PR.

CD holds the App's key. It runs only for branches that take changes through
PRs, so the copy of cd.yml that runs arrived through a merged PR; it runs
main's copy of the tooling, never a PR's code, and never writes event text (a
branch name, a PR title) into a shell script.

publish.yml runs for a release tag, so the copy that runs is a release
commit's, on main, and for a candidate tag, for which it only builds and
benchmarks, with tokens that can only read. It holds no secret: the GitHub Release uses its run's own
token, and PyPI trusts it through a short-lived identity token, only in the
upload job. See docs/contributing/: "CI: checks on every PR" (CI Checks.md),
"CD: what happens on a push" and "Publishing" (CD and Publishing.md), and
Repository Setup.md.

These tests read the workflows as text, so they need nothing beyond pytest.
"""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORKFLOWS = ROOT / ".github" / "workflows"
CI, CD, PUBLISH = WORKFLOWS / "ci.yml", WORKFLOWS / "cd.yml", WORKFLOWS / "publish.yml"
MAIN = Path(__file__).resolve().parents[2] / "release_tools" / "__main__.py"


def _jobs(path: Path) -> dict[str, list[str]]:
    """Each job's lines, by name: a key indented two spaces under ``jobs:``."""
    lines = path.read_text(encoding="utf-8").splitlines()
    body = lines[lines.index("jobs:") + 1:]
    starts = [i for i, line in enumerate(body) if re.fullmatch(r"  [\w-]+:", line)]
    return {body[start].strip()[:-1]: body[start:end] for start, end in zip(starts, [*starts[1:], len(body)], strict=True)}


def _code(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#")]


def _trigger(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return text[text.index("\non:\n"):text.index("\npermissions:")]


def _grants(job: list[str]) -> list[str]:
    """What a job's ``permissions:`` grants its built-in token."""
    declared = [i for i, line in enumerate(job) if re.fullmatch(r"    permissions:.*", line)]
    assert len(declared) == 1, f"{job[0].strip()} must declare its permissions"
    first = job[declared[0]].split(":", 1)[1].strip()
    if first:
        assert first == "{}", f"{job[0].strip()}: permissions {first}"
        return []
    grants = []
    for line in job[declared[0] + 1:]:
        if not line.startswith("      "):
            break
        if not line.lstrip().startswith("#"):
            grants.append(line.strip())
    return grants


def _writes(job: list[str]) -> list[str]:
    return [grant for grant in _grants(job) if not grant.endswith(": read")]


def _run_blocks(path: Path) -> list[str]:
    """The text of every ``run:`` script."""
    blocks, lines = [], path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        match = re.match(r"(\s*)(- )?run: ?(.*)$", line)
        if not match:
            continue
        indent = len(match.group(1)) + (2 if match.group(2) else 0)
        if match.group(3).strip() not in ("|", ">", "|-", ">-"):
            blocks.append(match.group(3))
            continue
        script = []
        for following in lines[i + 1:]:
            if following.strip() and len(following) - len(following.lstrip()) <= indent:
                break
            script.append(following)
        blocks.append("\n".join(script))
    return blocks


def test_only_ci_cd_and_publish_exist():
    assert sorted(path.name for path in WORKFLOWS.glob("*.y*ml")) == ["cd.yml", "ci.yml", "publish.yml"]


# ── CI ───────────────────────────────────────────────────────────────────────

def test_ci_names_no_secret():
    assert not [line for line in _code(CI) if "secrets." in line or "secrets[" in line]


def test_every_ci_job_that_checks_out_a_pr_waits_for_the_policy_and_a_maintainer():
    jobs = _jobs(CI)
    running = [name for name, job in jobs.items() if any("allow-unsafe-pr-checkout: true" in line for line in job)]
    assert running
    for name in running:
        assert "    needs: [policy, approval]" in jobs[name], name
    assert "    environment: external-pr" in jobs["approval"]


def test_every_ci_job_s_token_can_only_read_but_the_policy_s_checks():
    assert "permissions: {}" in CI.read_text(encoding="utf-8").splitlines()     # the default: nothing
    for name, job in _jobs(CI).items():
        if name == "policy":
            # It posts merge-policy, and runs only main's code: its checkout
            # names no ref and does not opt into a PR's code.
            assert _writes(job) == ["checks: write"]
            assert not [line for line in job if "ref:" in line or "allow-unsafe-pr-checkout" in line]
        else:
            assert not _writes(job), name


def test_ci_runs_every_test_spec_and_delta_alike():
    # A delta test guards its change until the change is released, so CI runs
    # it on every PR beside the spec tests. CI runs plain `pytest` from the
    # root, which collects everything under pyproject's testpaths: nothing in
    # the invocation or the configuration may narrow that.
    runs = [line.strip() for script in _run_blocks(CI) for line in script.splitlines()
            if re.match(r"\s*(python -m )?pytest\s", line)]
    assert len(runs) == 1, runs
    arguments = runs[0].split("|")[0].split("pytest", 1)[1].split()
    assert all(argument.startswith("-") for argument in arguments), runs[0]   # no paths
    for narrowing in ("-m", "-k", "--ignore", "--deselect", "--lf", "-x"):
        assert narrowing not in arguments, runs[0]
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]
    assert not re.search(r"(^|\s)(-m|-k|--ignore|--deselect)", config.get("addopts", ""))
    assert "norecursedirs" not in config
    testpaths = [ROOT / path for path in config["testpaths"]]
    for tree in ("test", ".github/scripts/tests"):
        for kind in ("spec_tests", "delta_tests"):
            folder = ROOT / tree / kind
            assert folder.is_dir(), folder
            assert any(folder.is_relative_to(path) for path in testpaths), folder


def test_ci_runs_the_suite_across_the_runner_s_cores():
    # pytest-xdist, from the dev extra the test job installs. Parallel runs
    # change only the wall time: the same tests run, under the same checks.
    runs = [line.strip() for script in _run_blocks(CI) for line in script.splitlines()
            if re.match(r"\s*(python -m )?pytest\s", line)]
    assert "--numprocesses=auto" in runs[0].split()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert any(requirement.startswith("pytest-xdist") for requirement in project["optional-dependencies"]["dev"])
    assert 'pip install -e ".[dev]"' in "\n".join(_jobs(CI)["test"])


def test_ci_tests_every_supported_python_and_every_other_job_runs_the_newest():
    # The matrix runs from requires-python's floor to the newest supported
    # version, the classifiers name exactly those versions, and the newest is
    # the default: every job outside the matrix, in all three workflows, runs it.
    matrix = re.search(r"^        python-version: \[(.*)\]$", CI.read_text(encoding="utf-8"), re.MULTILINE)
    assert matrix
    versions = [version.strip().strip('"') for version in matrix.group(1).split(",")]
    assert versions == sorted(versions, key=lambda version: tuple(map(int, version.split("."))))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["requires-python"] == f">={versions[0]}"
    classified = [classifier.rsplit(" :: ", 1)[1] for classifier in project["classifiers"]
                  if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", classifier)]
    assert classified == versions
    for path in (CI, CD, PUBLISH):
        pinned = re.findall(r'python-version: "([\d.]+)"', path.read_text(encoding="utf-8"))
        assert pinned, path.name
        assert set(pinned) == {versions[-1]}, path.name


def test_ci_runs_only_on_prs_and_by_hand_and_builds_with_the_tags():
    text = CI.read_text(encoding="utf-8")
    assert "workflow_call" not in text
    for name in ("test", "package", "docs"):
        assert "fetch-depth: 0" in "\n".join(_jobs(CI)[name]), name          # setuptools-scm reads the tags


# ── CD ───────────────────────────────────────────────────────────────────────

def test_cd_runs_only_for_branches_that_take_changes_through_prs():
    # Not on hotfix branches, which people push to directly: the copy of cd.yml
    # that runs, and holds the App's key, always arrived through a merged PR.
    # A push is its only trigger: abandoning a staged release starts nothing.
    trigger = _trigger(CD)
    assert re.findall(r"^  (\w+):", trigger, re.MULTILINE) == ["push"]
    assert 'branches: [main, dev, "test/**"]' in trigger
    assert "hotfix" not in trigger
    assert sorted(_jobs(CD)) == ["cleanup", "prepare", "repair", "sync", "tag"]


def test_cd_holds_the_app_key_only_where_it_mints_a_token_and_runs_main_s_tooling():
    for name, job in _jobs(CD).items():
        text = "\n".join(job)
        secrets = [line for line in job if "secrets." in line]
        if name == "prepare":
            # It only reads, with the run's own token, and holds no key.
            assert not secrets
            assert "TOKEN: ${{ github.token }}" in text
        else:
            assert secrets, name
        assert all("private-key: ${{ secrets.RELEASE_BOT_PRIVATE_KEY }}" in line for line in secrets), name
        assert "allow-unsafe-pr-checkout" not in text, name
        assert "pull_request" not in text, name
        checkouts = [i for i, line in enumerate(job) if "uses: actions/checkout@" in line]
        assert checkouts, name
        for i in checkouts:
            assert "          ref: main" in job[i + 1:i + 6], name
        assert not _writes(job), name


def test_cd_jobs_that_turn_on_auto_merge_mint_a_token_allowed_to():
    # cd_repair and cd_sync turn on auto-merge. GitHub refuses that, with
    # "Resource not accessible by integration", to an App token that cannot
    # write contents, even though the job itself pushes nothing.
    jobs = _jobs(CD)
    for name in ("repair", "sync"):
        assert "          permission-contents: write" in jobs[name], name
        assert "          permission-pull-requests: write" in jobs[name], name


def test_cd_runs_its_jobs_in_order_and_one_run_per_branch_at_a_time():
    jobs = _jobs(CD)
    needs = {name: "".join(line for line in job if line.startswith("    needs:")) for name, job in jobs.items()}
    assert "repair" in needs["tag"]
    assert "tag" in needs["sync"]
    assert "sync" in needs["cleanup"]
    text = CD.read_text(encoding="utf-8")
    assert "group: cd-${{ github.ref }}" in text
    assert "cancel-in-progress: false" in text


def test_cd_skips_everything_on_a_deleted_branch_and_only_there():
    # Every later job needs prepare's outputs, so skipping prepare skips them
    # all. A test branch's creation is not skipped: made from a dev that lacks
    # a release on main, it needs the PR from main.
    condition = "".join(line for line in _jobs(CD)["prepare"] if line.startswith("    if:"))
    assert condition.strip() == "if: ${{ !github.event.deleted }}"


def test_cd_runs_a_job_only_when_prepare_says_it_has_something_to_do():
    # A job prepare leaves out shows as skipped. One that runs after a skipped
    # job still runs, but never after a failed or cancelled one.
    jobs = _jobs(CD)
    for name in ("repair", "tag", "sync", "cleanup"):
        job = jobs[name]
        condition = "".join(line for line in job if line.startswith("    if:"))
        assert "prepare" in "".join(line for line in job if line.startswith("    needs:")), name
        assert f"needs.prepare.outputs.{name} == 'true'" in condition, name
        assert f"      {name}: ${{{{ steps.plan.outputs.{name} }}}}" in jobs["prepare"], name
        if name != "repair":
            assert "!cancelled() && !failure()" in condition, name


# ── publish.yml ──────────────────────────────────────────────────────────────

def test_publish_starts_for_release_and_candidate_tags_and_publishes_only_releases():
    # A candidate, v0.4.0-rc2, is built and benchmarked; only a release is
    # published, and the two jobs that publish check the tag themselves.
    trigger = _trigger(PUBLISH)
    assert "tags: ['v[0-9]+.[0-9]+.[0-9]+', 'v[0-9]+.[0-9]+.[0-9]+-rc[0-9]+']" in trigger
    assert "branches" not in trigger
    jobs = _jobs(PUBLISH)
    for name in ("release", "pypi"):
        assert "!contains(github.ref_name, '-rc')" in "\n".join(jobs[name]), name
    # What runs for a candidate can write nothing.
    for name, job in jobs.items():
        if "!contains(github.ref_name, '-rc')" not in "\n".join(job):
            assert name in ("build", "benchmark"), name
            assert not _writes(job), name


def test_publishing_holds_no_secret_and_writes_only_where_it_must():
    assert not [line for line in _code(PUBLISH) if "secrets." in line or "secrets[" in line]
    jobs = _jobs(PUBLISH)
    assert sorted(jobs) == ["benchmark", "build", "pypi", "release"]
    assert _writes(jobs["build"]) == []
    # The GitHub Release, and closing the issues it fixes, with the run's own token.
    assert sorted(_writes(jobs["release"])) == ["contents: write", "issues: write"]
    # PyPI's trusted publishing: a short-lived identity token, in this job only.
    assert _writes(jobs["pypi"]) == ["id-token: write"]
    # The benchmarks run the tagged commit's code, so they can only read: the
    # code, and the runs whose results they compare with.
    assert sorted(_grants(jobs["benchmark"])) == ["actions: read", "contents: read"]


def test_the_benchmarks_time_the_built_wheel_against_the_release_before_s_own_run():
    # See docs/contributing/Benchmarks.md. The benchmark job installs the wheel
    # this run built -- what a release ships -- and runs the tagged commit's
    # benchmarks/ against it, inside a limit that a 30-minute budget allows.
    jobs = _jobs(PUBLISH)
    benchmark = "\n".join(jobs["benchmark"])
    assert "needs: build" in benchmark
    assert "ref: ${{ github.ref }}" in benchmark
    assert "fetch-depth: 0" in benchmark                                  # the tags, to find the release before
    assert "name: dist" in benchmark
    assert re.search(r'pip install "\$RUNNER_TEMP"/dist/\*\.whl', benchmark)
    assert "python -m benchmarks run" in benchmark
    assert "timeout-minutes: 30" in benchmark
    assert "cache" not in benchmark                                       # Publish uses no cache
    # The results are this run's artifact, kept as long as GitHub allows, and
    # the baseline is the release before's: only from a push run of this
    # workflow at that tag's commit, so a PR's CI run cannot supply one.
    assert "name: benchmarks" in benchmark
    assert "retention-days: 90" in benchmark
    assert "--workflow publish.yml --event push" in benchmark
    assert 'select(.headSha == \\"$commit\\")' in benchmark
    assert "gh run download" in benchmark
    assert "gh release" not in benchmark                                  # nothing is attached to a Release


def test_the_package_is_built_once_from_the_tag_and_pypi_waits_until_it_is_set_up():
    jobs = _jobs(PUBLISH)
    build = "\n".join(jobs["build"])
    assert "ref: ${{ github.ref }}" in build
    assert "fetch-depth: 0" in build                                      # setuptools-scm reads the tags
    for name in ("release", "pypi"):
        assert "needs: build" in "\n".join(jobs[name]), name
    release = "\n".join(jobs["release"])
    assert "ref: main" in release                                         # main's copy of the tooling
    pypi = "\n".join(jobs["pypi"])
    assert "vars.PYPI_PUBLISHING == 'true'" in pypi                       # off until PyPI is set up
    assert "environment: pypi" in pypi
    assert "skip-existing: true" in pypi                                  # a failed upload can be rerun
    assert "actions/checkout" not in pypi                                 # it runs no code of its own


# ── All three ────────────────────────────────────────────────────────────────

def test_no_workflow_writes_event_text_into_a_shell_script():
    # Event text reaches scripts only as environment variables, read as data.
    for path in (CI, CD, PUBLISH):
        for script in _run_blocks(path):
            assert "github.event" not in script, (path.name, script)
            assert "github.head_ref" not in script, (path.name, script)
            assert "github.ref" not in script, (path.name, script)
    for path in (CD, PUBLISH):
        assert not [script for script in _run_blocks(path) if "${{" in script], path.name


def test_every_action_is_pinned_to_a_commit():
    for path in (CI, CD, PUBLISH):
        for line in _code(path):
            if "uses:" in line:
                assert re.search(r"uses: [\w./-]+@[0-9a-f]{40}( |$)", line), (path.name, line)


def test_every_command_a_workflow_runs_exists():
    commands = set(re.findall(r"^``([\w-]+)``", MAIN.read_text(encoding="utf-8"), re.MULTILINE))
    used = set()
    for path in (CI, CD, PUBLISH):
        used |= set(re.findall(r"python -m release_tools ([\w-]+)", path.read_text(encoding="utf-8")))
    assert used == {"policy", "prepare", "repair", "tag", "publish", "sync", "cleanup"}
    assert used <= commands
