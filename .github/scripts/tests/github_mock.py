"""A mock of GitHub, for playing the branch and release policy end to end.

``MockRepository`` is a repository on GitHub with a person working on it and CD
reacting, as in production:

- a bare repository holds GitHub's copy, and ``MockGitHub`` answers the API
  calls the tooling makes, with the same methods as ``release_tools.github.Hub``;
- ``MockGitHub`` also does what GitHub does by itself: its merge buttons squash
  or make a merge commit, whose message is the repository's default, the PR's
  title and number; it marks a PR merged once its base contains its head, and
  closes one whose head or base branch is deleted; and it merges a PR with
  auto-merge on once branch-policy passes, unless the PR has conflicts, with
  the headline auto-merge was turned on with. While its
  ``auto_merge_refusal`` is set, it refuses to turn auto-merge on;
- a person's clone pushes branches, opens PRs and presses merge buttons. CI's
  branch-policy judges every PR before it is merged, as the required check
  would;
- every push to ``dev``, a test branch or ``main`` starts CD's jobs as
  ``.github/workflows/cd.yml`` does: prepare works out which of repair, tag,
  sync and clean up the push needs, and those run in order, each only if no
  job before it failed. A job prepare skips is run anyway, and must change
  nothing, so a wrong skip fails the scenario. A deleted branch starts nothing;
- every release tag pushed, by CD or a person, starts ``publish.yml``: the
  GitHub Release, and the upload to PyPI. Candidate tags start nothing, and
  neither do CD's ``repair/`` branches.

So a scenario test does only what a person would do, and checks what ends up
on the branches.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

from release_tools import changelog
from release_tools.flows import (
    NOTICE,
    WARNING,
    FlowError,
    Repo,
    cd_cleanup,
    cd_prepare,
    cd_publish,
    cd_repair,
    cd_sync,
    cd_tag,
    policy_verdict,
)
from release_tools.gitcmd import Git
from release_tools.github import GitHubError, PullRequest
from release_tools.policy import sync_route
from release_tools.versions import Version

from tests.gitrepo import Repo as Clone

BOT = "frlab-bot[bot]"
# publish.yml's trigger: release tags only, never candidates.
RELEASE_TAG = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+")


@dataclass(frozen=True)
class Event:
    """Something that starts a workflow run: a push to a branch, a deleted
    branch, or a pushed tag (whose name is in ``branch``)."""

    kind: str                     # "push", "delete" or "tag"
    branch: str
    sha: str = ""


class _CDClone(Repo):
    """CD's clone. A tag it pushes is an event, as on GitHub: a release tag starts publish.yml."""

    events: list[Event]

    def push(self, *refspecs: str):
        super().push(*refspecs)
        for spec in refspecs:
            source, ref = spec.split(":", 1)
            if source and ref.startswith("refs/tags/"):
                self.events.append(Event("tag", ref.removeprefix("refs/tags/"), self.git.sha(source)))


@dataclass
class _Pull:
    head: str
    base: str
    title: str
    body: str
    head_sha: str
    state: str = "open"
    labels: set[str] = field(default_factory=set)
    auto_merge: bool = False
    merge_sha: str | None = None
    headline: str | None = None       # the merge commit's message auto-merge was turned on with


class MockGitHub:
    """GitHub's API, kept in memory and acting on a bare repository.

    :param origin: the bare repository that plays GitHub's copy
    :type origin: Git
    """

    def __init__(self, origin: Git):
        self.origin = origin
        # While set, turning on auto-merge fails with this message, as GitHub
        # refuses it to a token without the permission, or without the setting.
        self.auto_merge_refusal: str | None = None
        self.pulls: dict[int, _Pull] = {}
        self.issues: dict[int, str] = {}                  # number -> "open" or "closed"
        self.comments: list[tuple[int, str]] = []
        self.releases: list[dict] = []
        self.checks: list[tuple[str, str, str]] = []      # (commit, name, title)

    # ── What GitHub does by itself ───────────────────────────────────────────

    def new_issue(self) -> int:
        """Open an issue. Issues and PRs share one sequence of numbers."""
        number = max([0, *self.pulls, *self.issues]) + 1
        self.issues[number] = "open"
        return number

    def follow_branches(self):
        """Move each open PR's head with its branch; mark it merged once its base
        contains its head, and close it if its head or base was deleted."""
        for number, pull in self.pulls.items():
            if pull.state != "open":
                continue
            head, base = f"refs/heads/{pull.head}", f"refs/heads/{pull.base}"
            if not self.origin.exists(head) or not self.origin.exists(base):
                pull.state, pull.auto_merge = "closed", False
                continue
            pull.head_sha = self.origin.sha(head)
            self.origin.run("update-ref", f"refs/pull/{number}/head", pull.head_sha)
            if self.origin.is_ancestor(pull.head_sha, base):
                pull.state, pull.merge_sha, pull.auto_merge = "merged", self.origin.sha(base), False

    def conflicts(self, number: int) -> tuple[str, ...]:
        """The paths a PR would conflict in, as GitHub's merge box shows them."""
        pull = self.pulls[number]
        return self.origin.merge(f"refs/heads/{pull.base}", pull.head_sha).conflicts

    def press_merge(self, number: int, method: str, auto: bool = False) -> str:
        """Press a PR's merge button: ``"squash"`` (Squash and merge) or ``"merge"`` (Create a merge commit).

        :param auto: GitHub's auto-merge presses it, with the headline it was turned on with
        :type auto: bool
        :return: the commit made on the PR's base
        :rtype: str
        """
        self.follow_branches()
        pull = self.pulls[number]
        assert pull.state == "open", f"#{number} is {pull.state}"
        assert not self.conflicts(number), f"#{number} conflicts in {self.conflicts(number)}"
        base = self.origin.sha(f"refs/heads/{pull.base}")
        tree = self.origin.merge(base, pull.head_sha).tree
        # The repository's default message, for both buttons: the PR's title and number.
        message = pull.headline if auto and pull.headline else f"{pull.title} (#{number})"
        parents = [base] if method == "squash" else [base, pull.head_sha]
        commit = self.origin.commit(tree, parents, message + "\n")
        self.origin.run("update-ref", f"refs/heads/{pull.base}", commit)
        pull.state, pull.merge_sha, pull.auto_merge = "merged", commit, False
        return commit

    # ── The API, as release_tools.github.Hub offers it ───────────────────────

    def _view(self, number: int) -> PullRequest:
        pull = self.pulls[number]
        return PullRequest(number, pull.head, pull.base, pull.title, pull.body, pull.head_sha, sorted(pull.labels),
                           False, pull.state, pull.merge_sha, pull.auto_merge, f"PR_{number}")

    def open_pulls(self) -> list[PullRequest]:
        self.follow_branches()
        return [self._view(number) for number, pull in self.pulls.items() if pull.state == "open"]

    def pull(self, number: int) -> PullRequest:
        self.follow_branches()
        if number not in self.pulls:
            raise GitHubError(f"no PR #{number}")
        return self._view(number)

    def pull_for_number(self, number: int) -> PullRequest | None:
        return self.pull(number) if number in self.pulls else None

    def create_pull(self, head: str, base: str, title: str, body: str) -> int:
        self.follow_branches()
        sha = self.origin.sha(f"refs/heads/{head}")
        if self.origin.is_ancestor(sha, f"refs/heads/{base}"):
            raise GitHubError(f"No commits between {base} and {head}")
        number = max([0, *self.pulls, *self.issues]) + 1
        self.pulls[number] = _Pull(head, base, title, body, sha)
        self.origin.run("update-ref", f"refs/pull/{number}/head", sha)
        return number

    def update_pull(self, number: int, **fields):
        pull = self.pulls[number]
        if fields.pop("state", None) == "closed":
            pull.state, pull.auto_merge = "closed", False
        for name, value in fields.items():
            setattr(pull, name, value)

    def comment(self, number: int, text: str):
        self.comments.append((number, text))

    def set_label(self, number: int, label: str, present: bool):
        if present:
            self.pulls[number].labels.add(label)
        else:
            self.pulls[number].labels.discard(label)

    def report_check(self, sha: str, name: str, title: str, summary: str, conclusion: str):
        self.checks.append((sha, name, title))

    def enable_auto_merge(self, number: int, headline: str):
        if self.pulls[number].state != "open":
            raise GitHubError("Pull request is not open")
        if self.auto_merge_refusal is not None:
            raise GitHubError(f"gh api graphql -f failed:\ngh: {self.auto_merge_refusal}")
        self.pulls[number].auto_merge, self.pulls[number].headline = True, headline

    def disable_auto_merge(self, number: int):
        if not self.pulls[number].auto_merge:
            raise GitHubError("Auto merge is not enabled")
        self.pulls[number].auto_merge, self.pulls[number].headline = False, None

    def close_issue(self, number: int, text: str) -> bool:
        if self.issues.get(number) != "open":
            return False
        self.issues[number] = "closed"
        self.comments.append((number, text))
        return True

    def commit_pulls(self, sha: str) -> list[PullRequest]:
        self.follow_branches()
        return [self._view(number) for number, pull in self.pulls.items() if pull.merge_sha == sha]

    def user_id(self, login: str) -> int:
        return 1

    def create_release(self, tag: str, title: str, notes: str, files: list[str]):
        self.releases.append({"tag": tag, "title": title, "notes": notes})


class MockRepository:
    """A repository on the mock GitHub, a person working on it, and CD reacting to both.

    ``main`` and ``dev`` start at one commit holding ``README.md`` and
    ``files``. No tag exists yet: nothing has been released.

    :param root: an empty directory
    :type root: Path
    :param files: further files of the first commit, path to contents
    :type files: dict[str, str] | None

    Attributes a test reads or sets:

    - ``api``: the ``MockGitHub``, for its PRs, issues, comments and releases;
    - ``cd``: CD's clone, to run a CD job directly;
    - ``origin``: GitHub's copy, as plain git;
    - ``pypi``: every version publish.yml uploaded to PyPI, in order;
    - ``failed_runs``: the message of every CD job that failed, as the Actions
      tab would show it;
    - ``notices``, ``warnings``: the annotations of CD jobs that succeeded;
    - ``failing_jobs``: CD jobs whose runs fail, such as ``"tag"``;
    - ``auto_merge_paused``: while set, GitHub's auto-merge waits.
    """

    def __init__(self, root: Path, files: dict[str, str] | None = None):
        (root / "person").mkdir()
        self.person = Clone(root / "person", {"README.md": "FRLab\n", **(files or {})})
        self.person.git.run("branch", "dev")
        origin_path = root / "origin.git"
        self.person.git.run("clone", "-q", "--bare", str(self.person.path), str(origin_path))
        self.person.git.run("remote", "add", "origin", str(origin_path))
        self.person.git.run("fetch", "-q", "origin")
        self.origin = Git(origin_path, self.person.git.env)
        cd_path = root / "cd"
        self.person.git.run("clone", "-q", str(origin_path), str(cd_path))
        cd_env = {**self.person.git.env, "GIT_AUTHOR_NAME": BOT, "GIT_COMMITTER_NAME": BOT}
        self.api = MockGitHub(self.origin)
        self.cd = _CDClone(Git(cd_path, cd_env), self.api, str(origin_path), BOT)
        self._events: list[Event] = []
        self.cd.events = self._events
        self.cd.refresh()
        self.pypi: list[str] = []
        self.failed_runs: list[str] = []
        self.notices: list[str] = []
        self.warnings: list[str] = []
        self.failing_jobs: set[str] = set()
        self.auto_merge_paused = False

    # ── What a person does ───────────────────────────────────────────────────

    def push(self, branch: str, files: dict[str, str | None], start: str | None = None,
             message: str | None = None) -> str:
        """Commit file changes on a branch, creating it from ``start``, and push it.

        :return: the pushed commit
        :rtype: str
        """
        git = self.person.git
        git.run("fetch", "-q", "origin")
        created = not self.exists(branch)
        git.run("checkout", "-q", "-B", branch, f"origin/{start if created else branch}")
        sha = self.person.commit(branch, files, message or f"work on {branch}")
        git.run("push", "-q", "origin", f"{branch}:refs/heads/{branch}")
        self._events.append(Event("push", branch, sha))
        self.run_cd()
        return sha

    def create(self, branch: str, at: str):
        """Create a branch at a branch's tip or a commit: ``git push origin <at>:refs/heads/<branch>``."""
        sha = self.sha(at)
        self.person.git.run("fetch", "-q", "origin")
        self.person.git.run("push", "-q", "origin", f"{sha}:refs/heads/{branch}")
        self._events.append(Event("push", branch, sha))
        self.run_cd()

    def delete(self, branch: str):
        """Delete a branch: ``git push origin --delete <branch>``."""
        self.person.git.run("push", "-q", "origin", "--delete", branch)
        self._events.append(Event("delete", branch))
        self.run_cd()

    def merged_into(self, branch: str, start: str, source: str, files: dict[str, str],
                    resolve: bool = True) -> str:
        """Create a branch from ``start``, merge ``source`` into it, fix ``files``, commit, and push.

        This is how a ``sync/`` branch is made. With ``resolve`` unset, the merge
        is committed as it stands, conflict markers and all.

        :return: the pushed commit
        :rtype: str
        """
        git = self.person.git
        git.run("fetch", "-q", "--tags", "origin")
        git.run("checkout", "-q", "-B", branch, f"origin/{start}")
        git.run("merge", "--no-ff", "--no-edit", "-q", source, check=False)
        if resolve:
            for name, text in files.items():
                (self.person.path / name).write_text(text, encoding="utf-8", newline="\n")
        git.run("add", "-A")
        git.run("commit", "-q", "--no-edit", check=False)          # nothing to commit if it merged cleanly
        git.run("push", "-q", "origin", f"{branch}:refs/heads/{branch}")
        sha = git.sha("HEAD")
        self._events.append(Event("push", branch, sha))
        self.run_cd()
        return sha

    def sync(self, branch: str, files: dict[str, str]) -> int:
        """Resolve a conflict between mainlines, as the policy's steps say.

        ``branch`` names the move, such as ``sync/main-to-dev``: it is made from
        the destination, merges the source, gets ``files`` as the resolution,
        and is merged into the destination by its PR with a merge commit.

        :return: the sync PR
        :rtype: int
        """
        source, destination = sync_route(branch)
        self.merged_into(branch, destination, f"origin/{source}", files)
        number = self.pr(branch, destination, f"Resolve {source} into {destination}")
        self.merge(number)
        return number

    def pr(self, head: str, base: str, title: str, body: str = "") -> int:
        """Open a PR; returns its number."""
        return self.api.create_pull(head, base, title, body)

    def verdict(self, number: int) -> dict:
        """What CI's branch-policy says about a PR."""
        return policy_verdict(self.cd, self.api.pull(number))

    def merge(self, number: int, method: str | None = None) -> str:
        """Merge a PR once branch-policy passes, with the button merge-policy names.

        ``method`` presses another button instead, to make a mistake on
        purpose. A PR into ``main`` must also be up to date with ``main``, as
        its ruleset requires.

        :return: the commit made on the PR's base
        :rtype: str
        """
        verdict = self.verdict(number)
        assert verdict["ok"], verdict["problems"]
        pull = self.api.pull(number)
        if pull.base == "main":
            assert self.contains(pull.head, self.sha("main")), f"#{number} is not up to date with main"
        commit = self.api.press_merge(number, method or verdict["merge"])
        self._events.append(Event("push", pull.base, commit))
        self.run_cd()
        return commit

    def side(self, head: str, base: str, title: str, files: dict[str, str | None], body: str = "",
             method: str | None = None) -> int:
        """A side branch made from its mainline, with one commit, merged by its PR; returns the PR."""
        self.push(head, files, start=base)
        number = self.pr(head, base, title, body)
        self.merge(number, method)
        return number

    def tag(self, tag: str, at: str):
        """Tag a commit by hand and push the tag, as a maintainer may for a candidate."""
        sha = self.sha(at)
        self.person.git.run("fetch", "-q", "origin")
        self.person.git.run("push", "-q", "origin", f"{sha}:refs/tags/{tag}")
        self._events.append(Event("tag", tag, sha))
        self.run_cd()

    def open_issue(self) -> int:
        """Open an issue; returns its number."""
        return self.api.new_issue()

    # ── A release, by the policy's steps ─────────────────────────────────────

    def stage(self, version: str, notes: str | None = None, at: str = "dev"):
        """Create the test branch at dev's tip, then start its notes in a chore/ PR.

        By default the notes are the template with its Highlights written, as a
        release PR requires.
        """
        self.create(f"test/{version}", at)
        written = changelog.template(version).replace(changelog.PLACEHOLDER, f"Highlights of {version}.")
        self.side(f"chore/notes-{version}", f"test/{version}", f"Start the {version} release notes",
                  {changelog.path(version): notes or written})

    def bring_dev(self, version: str) -> int | None:
        """Merge dev into the test branch by its PR, if dev has anything the branch lacks."""
        if self.contains(f"test/{version}", self.sha("dev")):
            return None
        number = self.pr("dev", f"test/{version}", f"Bring the latest dev into {version}")
        self.merge(number)
        return number

    def ship(self, version: str) -> str:
        """Open the release PR from the test or hotfix branch, and merge it into main.

        :return: the commit made on main
        :rtype: str
        """
        branch = f"test/{version}" if Version.parse(version).patch == 0 else f"hotfix/{version}"
        return self.merge(self.pr(branch, "main", f"Release {version}"))

    def release(self, version: str):
        """A whole release: stage it from dev, ship it."""
        self.stage(version)
        self.ship(version)

    def hotfix(self, version: str, files: dict[str, str]) -> str:
        """A hotfix branch made from main, with its notes and ``files``, shipped.

        :return: the commit made on main
        :rtype: str
        """
        self.push(f"hotfix/{version}", {changelog.path(version): f"# {version}\n\nA fix.\n", **files}, start="main")
        return self.ship(version)

    # ── CD, started as cd.yml's triggers start it ────────────────────────────

    def run_cd(self):
        """Run CD for every pending event, and let GitHub's auto-merge act, until nothing is left."""
        for _ in range(200):
            if self._events:
                self._react(self._events.pop(0))
            elif not self._auto_merge():
                return
        raise AssertionError("CD never settled")

    def _run(self, job: str, call):
        """Run one CD job; returns (succeeded, its result).

        A failed job is recorded in ``failed_runs``; a succeeded job's notice
        and warning lines, in ``notices`` and ``warnings``.
        """
        if job in self.failing_jobs:
            self.failed_runs.append(f"{job}: the run failed")
            return False, None
        try:
            result = call()
        except FlowError as error:
            self.failed_runs.append(f"{job}: {error}")
            return False, None
        # cd_prepare and cd_tag return their lines first in a tuple.
        lines = result[0] if isinstance(result, tuple) else result
        self.notices += [f"{job}: {line.removeprefix(NOTICE)}" for line in lines if line.startswith(NOTICE)]
        self.warnings += [f"{job}: {line.removeprefix(WARNING)}" for line in lines if line.startswith(WARNING)]
        return True, result

    def _state(self) -> tuple:
        """Everything a CD job can change: GitHub's refs, and its PRs and comments."""
        refs = self.origin.out("for-each-ref", "--format=%(refname) %(objectname)")
        pulls = sorted((number, pull.state, pull.auto_merge) for number, pull in self.api.pulls.items())
        return refs, pulls, len(self.api.comments)

    def _react(self, event: Event):
        branch, sha = event.branch, event.sha
        if event.kind == "delete":
            return                                  # cd.yml has no delete trigger
        if event.kind == "tag":
            # publish.yml: its build job builds the tagged commit, which
            # setuptools-scm gives the tag's version; then the GitHub Release,
            # and the upload to PyPI.
            if RELEASE_TAG.fullmatch(branch):
                ok, _ = self._run("publish", lambda: cd_publish(self.cd, branch, []))
                if ok:
                    self.pypi.append(branch[1:])
            return
        if not (branch in ("dev", "main") or branch.startswith("test/")):
            return
        ok, prepared = self._run("prepare", lambda: cd_prepare(self.cd, branch, sha))
        if not ok:
            return
        _, plan = prepared
        jobs = {"repair": lambda: cd_repair(self.cd, branch, sha), "tag": lambda: cd_tag(self.cd, branch, sha),
                "sync": lambda: cd_sync(self.cd, branch, sha), "cleanup": lambda: cd_cleanup(self.cd, branch, sha)}
        for job, call in jobs.items():
            if not plan[job]:
                # cd.yml skips it. Its own logic must agree there is nothing to do.
                before = self._state()
                call()
                assert self._state() == before, f"prepare skipped {job} on {branch}, which had work to do"
                continue
            ok, _ = self._run(job, call)
            if not ok:
                return

    def _auto_merge(self) -> bool:
        """Merge one PR whose auto-merge is on, whose checks pass, and which has no conflicts."""
        if self.auto_merge_paused:
            return False
        for pull in self.api.open_pulls():
            if pull.auto_merge and not self.api.conflicts(pull.number) and self.verdict(pull.number)["ok"]:
                commit = self.api.press_merge(pull.number, "merge", auto=True)
                self._events.append(Event("push", pull.base, commit))
                return True
        return False

    # ── Reading GitHub's copy ────────────────────────────────────────────────

    def _ref(self, name: str) -> str:
        """A branch's ref if ``name`` is a branch; otherwise ``name`` as given, a ref or a commit."""
        return f"refs/heads/{name}" if self.origin.exists(f"refs/heads/{name}") else name

    def exists(self, ref: str) -> bool:
        """Whether a branch, or a ref such as ``refs/tags/v0.1.0``, exists."""
        return self.origin.exists(self._ref(ref))

    def sha(self, ref: str) -> str:
        """The commit a branch, a ref or a commit names."""
        return self.origin.sha(self._ref(ref))

    def read(self, branch: str, path: str) -> str | None:
        """A file on a branch, or None if it is absent."""
        return self.origin.read(f"refs/heads/{branch}", path)

    def contains(self, branch: str, commit: str) -> bool:
        """Whether a branch's history contains a commit."""
        return self.origin.is_ancestor(commit, f"refs/heads/{branch}")

    def pulls(self, head: str | None = None, base: str | None = None) -> list[PullRequest]:
        """The open PRs, optionally only those from ``head`` or into ``base``."""
        return [pull for pull in self.api.open_pulls()
                if (head is None or pull.head == head) and (base is None or pull.base == base)]

    def candidates(self, version: str) -> list[str]:
        """A version's candidate tags, in order: ``v0.1.0-rc2`` before ``v0.1.0-rc10``."""
        return sorted(self.origin.tags(f"v{version}-rc*"), key=lambda tag: int(tag.rsplit("rc", 1)[1]))
