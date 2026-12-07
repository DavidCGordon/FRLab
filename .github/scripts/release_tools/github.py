"""The GitHub API, as the release tooling uses it.

Calls go through the ``gh`` command line, which GitHub's runners include, with
the token passed in the environment, never on a command line. The tooling only
sees the ``Hub`` methods below; the tests replace them with an in-memory
stand-in.
"""
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field


class GitHubError(RuntimeError):
    """A GitHub API call failed."""


@dataclass
class PullRequest:
    """The fields of a pull request the release tooling uses.

    ``state`` is ``"open"``, ``"closed"`` (without merging) or ``"merged"``;
    ``merge_sha`` is the commit a merged PR made on its base, and
    ``auto_merge`` whether GitHub will merge it once its checks pass.
    """

    number: int
    head: str
    base: str
    title: str
    body: str
    head_sha: str
    labels: list[str] = field(default_factory=list)
    from_fork: bool = False
    state: str = "open"
    merge_sha: str | None = None
    auto_merge: bool = False
    node_id: str = ""


class Hub:
    """GitHub, reached through ``gh api``.

    :param repository: ``owner/name``
    :type repository: str
    :param token: the token every call uses
    :type token: str
    """

    def __init__(self, repository: str, token: str):
        self.repository = repository
        self._env = {**os.environ, "GH_TOKEN": token}

    def _gh(self, *args: str, body=None, parse: bool = True):
        result = subprocess.run(
            ["gh", *args], input=None if body is None else json.dumps(body).encode("utf-8"),
            capture_output=True, env=self._env, check=False,
        )
        if result.returncode != 0:
            raise GitHubError(f"gh {' '.join(args[:3])} failed:\n{result.stderr.decode('utf-8', 'replace').strip()}")
        text = result.stdout.decode("utf-8")
        return json.loads(text) if parse and text.strip() else None

    def _api(self, method: str, path: str, body=None):
        args = ["api", "--method", method, f"repos/{self.repository}/{path}",
                "-H", "Accept: application/vnd.github+json"]
        if body is not None:
            args += ["--input", "-"]
        return self._gh(*args, body=body)

    @staticmethod
    def _pull(data) -> PullRequest:
        head_repo = (data["head"].get("repo") or {}).get("full_name")
        state = "merged" if data.get("merged_at") else data["state"]
        return PullRequest(
            number=data["number"], head=data["head"]["ref"], base=data["base"]["ref"],
            title=data["title"], body=data.get("body") or "", head_sha=data["head"]["sha"],
            labels=[label["name"] for label in data.get("labels", [])],
            from_fork=head_repo != data["base"]["repo"]["full_name"],
            state=state, merge_sha=data.get("merge_commit_sha") if state == "merged" else None,
            auto_merge=data.get("auto_merge") is not None, node_id=data.get("node_id", ""),
        )

    def open_pulls(self) -> list[PullRequest]:
        """Every open pull request."""
        return [self._pull(data) for data in self._api("GET", "pulls?state=open&per_page=100")]

    def pull(self, number: int) -> PullRequest:
        """One pull request."""
        return self._pull(self._api("GET", f"pulls/{number}"))

    def pull_labels(self, number: int) -> list[str]:
        """The labels on a pull request."""
        return [label["name"] for label in self._api("GET", f"issues/{number}/labels")]

    def create_pull(self, head: str, base: str, title: str, body: str) -> int:
        """Open a pull request; returns its number."""
        return self._api("POST", "pulls", {"head": head, "base": base, "title": title, "body": body})["number"]

    def update_pull(self, number: int, **fields):
        """Change a pull request's ``title``, ``body``, ``base`` or ``state``."""
        self._api("PATCH", f"pulls/{number}", fields)

    def comment(self, number: int, text: str):
        """Comment on a pull request."""
        self._api("POST", f"issues/{number}/comments", {"body": text})

    def set_label(self, number: int, label: str, present: bool):
        """Add a label to a pull request, or remove it."""
        if present:
            self._api("POST", f"issues/{number}/labels", {"labels": [label]})
        elif label in self.pull_labels(number):
            self._api("DELETE", f"issues/{number}/labels/{label}")

    def report_check(self, sha: str, name: str, title: str, summary: str, conclusion: str):
        """Report a finished check on a commit, as this token's App.

        A required check blocks merging unless its conclusion is "success",
        "neutral" or "skipped". "action_required" blocks it, and GitHub shows
        it as a warning whose title and summary explain what to do.
        """
        self._api("POST", "check-runs", {"name": name, "head_sha": sha, "status": "completed",
                                         "conclusion": conclusion,
                                         "output": {"title": title, "summary": summary}})

    def enable_auto_merge(self, number: int, headline: str):
        """Have GitHub merge a pull request with a merge commit once its required checks pass.

        The merge commit's message is ``headline`` alone, whatever the
        repository's default commit message is.
        """
        self._auto_merge(number, "mutation($id: ID!, $headline: String!) { enablePullRequestAutoMerge("
                                 "input: {pullRequestId: $id, mergeMethod: MERGE, commitHeadline: $headline, "
                                 'commitBody: ""}) { clientMutationId } }', headline=headline)

    def disable_auto_merge(self, number: int):
        """Stop GitHub merging a pull request by itself."""
        self._auto_merge(number, "mutation($id: ID!) { disablePullRequestAutoMerge("
                                 "input: {pullRequestId: $id}) { clientMutationId } }")

    def _auto_merge(self, number: int, mutation: str, **variables: str):
        # Auto-merge is set only through GraphQL, which names a PR by its node ID.
        node = self.pull(number).node_id
        fields = [arg for name, value in variables.items() for arg in ("-f", f"{name}={value}")]
        self._gh("api", "graphql", "-f", f"query={mutation}", "-f", f"id={node}", *fields)

    def close_issue(self, number: int, text: str) -> bool:
        """Comment on an open issue and close it as completed.

        A closed issue, or a number that names a pull request, is left alone.

        :return: whether the issue was closed
        :rtype: bool
        """
        issue = self._api("GET", f"issues/{number}")
        if issue.get("state") != "open" or "pull_request" in issue:
            return False
        self._api("POST", f"issues/{number}/comments", {"body": text})
        self._api("PATCH", f"issues/{number}", {"state": "closed", "state_reason": "completed"})
        return True

    def commit_pulls(self, sha: str) -> list[PullRequest]:
        """The pull requests a commit belongs to, such as the PR a squash commit merged."""
        return [self._pull(data) for data in self._api("GET", f"commits/{sha}/pulls")]

    def user_id(self, login: str) -> int:
        """A GitHub account's numeric ID, which its commit email address embeds."""
        return self._gh("api", f"users/{login}")["id"]

    def pull_for_number(self, number: int) -> PullRequest | None:
        """A pull request by number, or None if there is none."""
        try:
            return self.pull(number)
        except GitHubError:
            return None

    def create_release(self, tag: str, title: str, notes: str, files: list[str]):
        """Publish a GitHub Release for an existing tag, with files attached."""
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as handle:
            handle.write(notes)
        try:
            self._gh("release", "create", tag, *files, "--repo", self.repository,
                     "--title", title, "--notes-file", handle.name, "--verify-tag", parse=False)
        finally:
            os.unlink(handle.name)
