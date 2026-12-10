"""CD's jobs on each push, and branch-policy's verdict on a PR.

Each function follows "CD: what happens on a push" in
``docs/contributing/CD and Publishing.md`` or "What branch-policy checks" in
``docs/contributing/CI Checks.md``. They work on a local clone
whose ``origin/*`` refs mirror the repository, and publish with ordinary
pushes: never forced. CD pushes only tags and ``repair/`` branches, and deletes
only side branches: it never pushes to, creates or deletes a mainline.

For each push, ``cd_prepare`` first works out which of CD's jobs have
something to do, and changes nothing. The jobs it names then run in order, and
the others are skipped: ``cd_repair``, ``cd_tag``, ``cd_sync``, ``cd_cleanup``.
A push that merged no PR has nothing to do, except the push that creates a
test branch from a ``dev`` that lacks a release on ``main``: that release is
brought in by a PR from ``main``, as after a hotfix.
Each job's decision is one function, ``_repair_plan``, ``_tag_plan``,
``_sync_plan`` or ``_cleanup_plan``, that both ``cd_prepare`` and the job call,
so the two cannot disagree. Each job still works out what to do from the
repository alone, so running one again changes nothing, and each waits while
a repair is pending. A release tag that ``cd_tag`` pushes starts
``publish.yml``, which builds the package from the tag and runs
``cd_publish``.

A job fails, by raising ``FlowError``, only when it could not do its work. A
case the policy expects a person to finish, such as a PR from ``main`` that
conflicts, is a line starting ``NOTICE``; one that needs a person but loses
nothing, such as an auto-merge GitHub refused, is a line starting ``WARNING``.
The job then succeeds, and the run shows the line as an annotation.
"""
import re
from dataclasses import dataclass

from release_tools import changelog
from release_tools.gitcmd import Git
from release_tools.github import GitHubError, Hub, PullRequest
from release_tools.policy import (
    can_judge,
    changelog_problems,
    conflict_markers,
    foreign_commits,
    is_mainline,
    merge_method,
    release_problems,
    repair_branch,
    repair_number,
    source_problems,
    staged_problems,
    sync_route,
)
from release_tools.versions import (
    Version,
    hotfix_branch_version,
    latest_release,
    next_candidate_tag,
    staged_branch_version,
)

_CLOSES = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?) #(\d+)\b", re.IGNORECASE)
_POLICY = "docs/contributing/Syncing and Conflicts.md"


class FlowError(RuntimeError):
    """CD cannot go ahead. The message says why, and what to do."""


# Prefixes of a job's summary lines that the run also shows as annotations.
NOTICE = "Notice: "
WARNING = "Warning: "


@dataclass
class Repo:
    """The repository CD and CI work on.

    :param git: a local clone; ``origin/*`` refs mirror the repository
    :param hub: the GitHub API
    :param remote: the URL (or, in tests, path) to fetch from and push to
    :param bot: the App's commit name
    """

    git: Git
    hub: Hub
    remote: str
    bot: str

    def refresh(self):
        """Mirror the repository's branches and tags."""
        self.git.run("fetch", "--quiet", "--prune", "--force", self.remote,
                     "+refs/heads/*:refs/remotes/origin/*", "+refs/tags/*:refs/tags/*")

    def fetch_pull(self, number: int) -> str:
        """Fetch a PR's head commit, which outlives its branch, and return it."""
        self.git.run("fetch", "--quiet", self.remote, f"refs/pull/{number}/head")
        return self.git.sha("FETCH_HEAD")

    def tip(self, branch: str) -> str | None:
        """A branch's commit, or None if it does not exist."""
        ref = f"refs/remotes/origin/{branch}"
        return self.git.sha(ref) if self.git.exists(ref) else None

    def branches(self) -> list[str]:
        """The repository's branch names."""
        return self.git.out("for-each-ref", "--format=%(refname:lstrip=3)", "refs/remotes/origin").splitlines()

    def push(self, *refspecs: str):
        """Publish ref updates atomically, never forcing, then refresh."""
        result = self.git.run("push", "--atomic", "--porcelain", self.remote, *refspecs, check=False)
        if result.returncode != 0:
            raise FlowError("A branch moved while CD ran, so nothing was changed; run the job again.\n"
                            + result.stdout + result.stderr)
        self.refresh()

    def open_pulls(self) -> list[PullRequest]:
        """The open PRs from this repository's own branches."""
        return [pull for pull in self.hub.open_pulls() if not pull.from_fork]

    def latest(self) -> Version | None:
        """The latest release, from the tags; None before the first."""
        return latest_release(self.git.tags())


def staged_branches(repo: Repo) -> list[str]:
    """The staged releases: test branches whose version is higher than the latest release, and untagged."""
    latest, tags = repo.latest(), repo.git.tags()
    return [branch for branch in repo.branches()
            if (version := staged_branch_version(branch)) is not None
            and (latest is None or version > latest) and version.tag not in tags]


def _enable_auto_merge(repo: Repo, number: int, title: str) -> str | None:
    """Turn on auto-merge for a PR; return GitHub's reason if it refuses, else None.

    The merge commit will be ``title (#number)``, like every commit a PR makes
    on a mainline. A refusal is not a failure: the PR is open, and a person
    can merge it.
    """
    try:
        repo.hub.enable_auto_merge(number, f"{title} (#{number})")
    except GitHubError as error:
        # The gh CLI's last line is GitHub's message, such as
        # "gh: Resource not accessible by integration".
        reasons = [line.strip() for line in str(error).splitlines() if line.strip()]
        return reasons[-1].removeprefix("gh: ") if reasons else "no reason given"
    return None


# ── Which PR a push merged ───────────────────────────────────────────────────

def merged_pull(repo: Repo, branch: str, sha: str) -> PullRequest | None:
    """The PR whose merge made the pushed commit ``sha`` on ``branch``, if any.

    When a merge also completes another PR, as merging a ``sync/`` branch
    completes the PR it resolved, GitHub marks both merged at that commit; the
    one merged with its button is the one whose head is not a mainline.
    """
    pulls = [pull for pull in repo.hub.commit_pulls(sha)
             if pull.state == "merged" and pull.merge_sha == sha and pull.base == branch]
    pulls.sort(key=lambda pull: is_mainline(pull.head))
    return pulls[0] if pulls else None


def _needs_repair(repo: Repo, pull: PullRequest) -> bool:
    """Whether a merged PR needed a merge commit but was squashed."""
    return merge_method(pull.head) == "merge" and len(repo.git.parents(pull.merge_sha)) == 1


def _acting(repo: Repo, pull: PullRequest) -> PullRequest:
    """The PR a merge acts for: a repair acts for the PR it repairs."""
    number = repair_number(pull.head)
    return repo.hub.pull(number) if number is not None else pull


def _settled(repo: Repo, branch: str, sha: str) -> tuple[PullRequest | None, PullRequest | None]:
    """The PR a push merged and the one it acts for, or Nones if there is none
    or it waits for a repair."""
    repo.refresh()
    pull = merged_pull(repo, branch, sha)
    if pull is None or _needs_repair(repo, pull):
        return None, None
    return pull, _acting(repo, pull)


# ── CD: prepare ──────────────────────────────────────────────────────────────

JOBS = ("repair", "tag", "sync", "cleanup")


def cd_prepare(repo: Repo, branch: str, sha: str) -> tuple[list[str], dict[str, bool]]:
    """Work out which of CD's jobs a push needs, changing nothing.

    ``cd.yml`` runs the jobs this names, in order, and shows the others as
    skipped. Each answer comes from the function the job itself decides with,
    so a job this skips would have had nothing to do.

    :param repo: the repository
    :type repo: Repo
    :param branch: the branch pushed to
    :type branch: str
    :param sha: the pushed commit
    :type sha: str
    :return: summary lines, and for each job in ``JOBS`` whether it runs
    :rtype: tuple[list[str], dict[str, bool]]
    """
    plan = dict.fromkeys(JOBS, False)
    repo.refresh()
    pull = merged_pull(repo, branch, sha)
    if pull is None:
        lines = [f"{sha[:12]} on {branch} merged no PR."]
        destination, _, why = _sync_plan(repo, branch, None)
        plan["sync"] = destination is not None
        return lines + [f"Sync: {why}"], plan
    lines = [f"{sha[:12]} merged #{pull.number}, {pull.head} into {branch}."]
    squashed, why = _repair_plan(repo, branch, sha)
    if why is not None:
        plan["repair"] = squashed is not None
        return lines + [f"Repair: {why}", "Tag, sync and clean up: wait for the repair's merge."], plan
    acting = _acting(repo, pull)
    tag, why = _tag_plan(repo, branch, sha, pull, acting)
    plan["tag"] = tag is not None
    lines.append(f"Tag: {why}")
    destination, _, why = _sync_plan(repo, branch, acting)
    plan["sync"] = destination is not None
    lines.append(f"Sync: {why}")
    actions = _cleanup_plan(repo, branch, pull, acting)
    plan["cleanup"] = bool(actions)
    lines.append("Clean up: " + ("; ".join(action[-1] for action in actions) if actions else "nothing to clean up."))
    return lines, plan


# ── CD: repair ───────────────────────────────────────────────────────────────

def _repair_plan(repo: Repo, branch: str, sha: str) -> tuple[PullRequest | None, str | None]:
    """The PR whose squash a push needs repaired, and a line on it; a None line if nothing needs repairing.

    A PR whose repair is already open needs nothing more: the PR is None, the
    line says so.
    """
    pull = merged_pull(repo, branch, sha)
    if pull is None or not _needs_repair(repo, pull):
        return None, None
    repair = repair_branch(pull.number)
    if repo.tip(repair) is not None:
        return None, f"#{pull.number} is being repaired on {repair}."
    return pull, f"#{pull.number} was squashed but needed a merge commit: open its repair."


def cd_repair(repo: Repo, branch: str, sha: str) -> list[str]:
    """Repair a PR that needed a merge commit but was squashed.

    The repair is a PR, ``Repair the squash merge of #N`` from ``repair/N``,
    with one commit, ``Record the merge #N should have made``: the squash's
    files exactly, with the squashed PR's head as its second parent. It
    changes no files, and records the history the squash left out. CD turns on
    auto-merge for it; the later jobs wait until it has merged. If GitHub
    refuses auto-merge, the job warns, and a person merges the repair with a
    merge commit.

    :param repo: the repository
    :type repo: Repo
    :param branch: the branch pushed to
    :type branch: str
    :param sha: the pushed commit
    :type sha: str
    :return: summary lines
    :rtype: list[str]
    """
    repo.refresh()
    pull, why = _repair_plan(repo, branch, sha)
    if pull is None:
        return [why] if why is not None else []
    git, repair = repo.git, repair_branch(pull.number)
    if not git.exists(pull.head_sha):
        repo.fetch_pull(pull.number)
    # Like every commit on a mainline, one line; the PR says why it exists.
    commit = git.commit(git.tree(sha), [sha, pull.head_sha], f"Record the merge #{pull.number} should have made\n")
    repo.push(f"{commit}:refs/heads/{repair}")
    title = f"Repair the squash merge of #{pull.number}"
    number = repo.hub.create_pull(repair, branch, title,
                                  f"#{pull.number} needed a merge commit but was squashed, so `{branch}` has its "
                                  "changes but not its history. This PR records the history, changes no files, and "
                                  f"merges itself once its checks pass. See \"Which merge button to use\" in "
                                  f"`{_POLICY}`.")
    lines = [f"#{pull.number} was squashed but needed a merge commit: opened #{number} to repair it."]
    refused = _enable_auto_merge(repo, number, title)
    if refused is not None:
        lines.append(f"{WARNING}GitHub refused auto-merge for #{number} ({refused}). Merge it by hand with "
                     f"Create a merge commit once its checks pass; CD then tags, syncs and cleans up for "
                     f"#{pull.number}.")
    return lines


# ── CD: tag, then publish ────────────────────────────────────────────────────

def cd_tag(repo: Repo, branch: str, sha: str) -> tuple[list[str], str | None]:
    """Tag a candidate or a release.

    - A PR merged into a staged test branch: the next candidate of its version.
      A test branch's creation merges no PR, so it is not tagged.
    - A test branch or a hotfix merged into ``main``, or the repair of one:
      the release, ``vM.m.p``, on the pushed commit. Pushing a release tag
      starts ``publish.yml``.

    Nothing else is tagged: CD does not run on hotfix branches, whose
    candidates, if wanted, a maintainer tags by hand.

    :param repo: the repository
    :type repo: Repo
    :param branch: the branch pushed to
    :type branch: str
    :param sha: the pushed commit
    :type sha: str
    :return: summary lines, and the new tag, or None if nothing was tagged
    :rtype: tuple[list[str], str | None]
    """
    pull, acting = _settled(repo, branch, sha)
    if pull is None:
        return ["No PR to tag for."], None
    tag, why = _tag_plan(repo, branch, sha, pull, acting)
    if tag is None:
        return [why[0].upper() + why[1:]], None
    repo.push(f"{sha}:refs/tags/{tag}")
    return [f"Tagged {sha[:12]} as {tag}."], tag


def _tag_plan(repo: Repo, branch: str, sha: str, pull: PullRequest,
              acting: PullRequest) -> tuple[str | None, str]:
    """The tag a settled push needs, or None, and a line saying why."""
    tags = repo.git.tags()
    tag = None
    if branch in staged_branches(repo):
        tag = next_candidate_tag(staged_branch_version(branch), tags)
    elif branch == "main":
        version = staged_branch_version(acting.head) or hotfix_branch_version(acting.head)
        if version is not None and version.tag not in tags:
            tag = version.tag
    if tag is None:
        return None, f"nothing to tag for #{pull.number}."
    existing = [name for name in repo.git.out("tag", "--points-at", sha).splitlines() if name.startswith("v")]
    if existing:
        return None, f"{sha[:12]} is already {existing[0]}."
    return tag, f"tag {sha[:12]} as {tag}."


def cd_publish(repo: Repo, tag: str, files: list[str]) -> list[str]:
    """Publish a release's GitHub Release, and close the issues it fixes.

    ``publish.yml`` runs this when a release tag is pushed, after building the
    package from the tag, and uploads the build to PyPI itself. The GitHub
    Release has the release's notes as its text, without their first heading,
    and the built files attached. A release from a test branch also closes the
    issues named by ``Fixes #N`` in the descriptions of the PRs it brought; a
    hotfix PR's own close through GitHub, which closes them when a PR merges
    into the default branch. Commits carry only their PR's title, so the
    descriptions are read from GitHub. A candidate tag is never published.

    :param repo: the repository
    :type repo: Repo
    :param tag: the tag ``cd_tag`` made
    :type tag: str
    :param files: the built sdist and wheel, to attach
    :type files: list[str]
    :return: summary lines
    :rtype: list[str]
    """
    repo.refresh()
    if "-rc" in tag:
        return [f"{tag} is a candidate: candidates are never published."]
    git, version = repo.git, tag[1:]
    sha = git.sha(tag)
    notes = git.read(sha, changelog.path(version))
    text = changelog.release_text(notes, version) if notes is not None else f"FRLab {version}\n"
    lines = [f"Published {tag}."]
    pull = merged_pull(repo, "main", sha)
    acting = _acting(repo, pull) if pull is not None else None
    if acting is not None and staged_branch_version(acting.head) is not None:
        brought = git.out("rev-list", "--reverse", sha, f"^{sha}^1").split()
        descriptions = "\n".join(merged.body for merged in _merged_pulls(repo, brought))
        for number in sorted({int(found) for found in _CLOSES.findall(descriptions)}):
            if repo.hub.close_issue(number, f"Released in {tag}."):
                lines.append(f"Closed #{number}.")
    repo.hub.create_release(tag, f"FRLab {version}", text, files)
    return lines


def _merged_pulls(repo: Repo, commits: list[str]) -> list[PullRequest]:
    """The PRs whose merges made these commits, in the commits' order.

    Every commit on a mainline was made by a PR's merge button (or by CD's
    repair), so this finds each change's PR without reading commit messages.
    """
    pulls = []
    for commit in commits:
        pulls += [pull for pull in repo.hub.commit_pulls(commit) if pull.state == "merged" and pull.merge_sha == commit]
    return pulls


# ── CD: sync ─────────────────────────────────────────────────────────────────

def cd_sync(repo: Repo, branch: str, sha: str) -> list[str]:
    """Open the PR from ``main`` that brings a release or a hotfix back.

    - A release reached ``main``: into ``dev``.
    - A hotfix reached ``main``: into the staged release, or ``dev`` if none.
    - A PR from ``main``, or a ``sync/main-to-…`` PR, merged into a branch
      that still lacks ``main``'s tip (``main`` moved meanwhile): the next PR
      into that branch.
    - A test branch was created from a ``dev`` that lacks ``main``'s tip,
      such as a hotfix whose PR into ``dev`` has not merged yet: into the test
      branch.

    The PR is titled ``Sync release M.m.p -> <branch>``, for the latest
    release. If one is already open and a newer release reaches ``main``, the
    open PR follows ``main`` by itself, and is retitled for the newer release.

    :param repo: the repository
    :type repo: Repo
    :param branch: the branch pushed to
    :type branch: str
    :param sha: the pushed commit
    :type sha: str
    :return: summary lines
    :rtype: list[str]
    """
    repo.refresh()
    pull = merged_pull(repo, branch, sha)
    if pull is not None and _needs_repair(repo, pull):
        return []
    destination, existing, why = _sync_plan(repo, branch, _acting(repo, pull) if pull is not None else None)
    if destination is None:
        return [why[0].upper() + why[1:]]
    if existing is not None:
        return _retitle_sync(repo, existing, _sync_version(repo, branch, pull), destination)
    return _sync_from_main(repo, _sync_version(repo, branch, pull), destination)


def _sync_version(repo: Repo, branch: str, pull: PullRequest | None) -> Version | None:
    """The release a PR from ``main`` brings: the one this push made, or else the latest.

    A release merged into ``main`` is tagged after this is first asked, by
    ``cd_prepare``, so its version comes from its branch's name.
    """
    if branch == "main" and pull is not None:
        acting = _acting(repo, pull)
        version = staged_branch_version(acting.head) or hotfix_branch_version(acting.head)
        if version is not None:
            return version
    return repo.latest()


def _sync_title(version: Version | None, destination: str) -> str:
    """The title of the PR from ``main`` into ``destination``, such as ``Sync release 0.4.1 -> dev``."""
    return f"Sync release {version} -> {destination}" if version is not None else f"Sync main -> {destination}"


def _sync_plan(repo: Repo, branch: str,
               acting: PullRequest | None) -> tuple[str | None, PullRequest | None, str]:
    """The branch a push needs a PR from ``main`` into, or None; the open PR to
    retitle instead of opening one, or None; and a line saying why.

    ``acting`` is the PR the push acts for, or None for a push that merged no
    PR, such as the one creating a test branch. A branch that already
    contains ``main`` needs no PR. Nor does one whose PR from ``main`` is open,
    titled for the latest release: that PR's head is ``main`` itself, so it
    follows ``main``.
    """
    destination = None
    if acting is None:
        if branch in staged_branches(repo):
            destination = branch
    elif branch == "main":
        if staged_branch_version(acting.head) is not None:
            destination = "dev"
        elif hotfix_branch_version(acting.head) is not None:
            staged = staged_branches(repo)
            destination = staged[0] if len(staged) == 1 else "dev"
    else:
        route = sync_route(acting.head)
        if acting.head == "main" or (route is not None and route[0] == "main"):
            destination = branch
    if destination is None:
        if acting is None:
            return None, None, "nothing to do."
        return None, None, f"#{acting.number} brings nothing back from main."
    if repo.git.is_ancestor(repo.tip("main"), repo.tip(destination)):
        return None, None, f"{destination} already contains main."
    title = _sync_title(_sync_version(repo, branch, acting if branch == "main" else None), destination)
    for pull in repo.open_pulls():
        if pull.head == "main" and pull.base == destination:
            if pull.title == title:
                return None, None, f"the PR from main into {destination}, #{pull.number}, is open; it follows main."
            return destination, pull, f"retitle #{pull.number}, which follows main, {title}."
    return destination, None, f"open a PR from main into {destination}, {title}."


def _sync_from_main(repo: Repo, version: Version | None, destination: str) -> list[str]:
    """Open a PR from ``main`` itself into ``destination``, with auto-merge.

    Only failing to open the PR fails the job. If it conflicts, a comment on
    the PR and a notice name the paths and the ``sync/`` branch that resolves
    them, as the policy expects. If GitHub refuses auto-merge for a PR that
    does not conflict, a warning says to merge it by hand.
    """
    title = _sync_title(version, destination)
    try:
        number = repo.hub.create_pull("main", destination, title, _sync_body(version, destination))
    except GitHubError as error:
        raise FlowError(f"Could not open the PR from main into {destination}: {error}") from error
    lines = [f"Opened #{number}, {title}."]
    # Auto-merge is turned on even for a conflict: once a sync/ branch resolves
    # it, GitHub marks the PR merged, and if main moved meanwhile, auto-merge
    # brings the rest without anyone pressing a button.
    refused = _enable_auto_merge(repo, number, title)
    conflicts = repo.git.merge(repo.tip(destination), repo.tip("main")).conflicts
    if conflicts:
        name = "dev" if destination == "dev" else staged_branch_version(destination)
        repo.hub.comment(number, f"This PR conflicts in {', '.join(f'`{path}`' for path in conflicts)}. Make a "
                                 f"branch `sync/main-to-{name}` from `{destination}`, merge `main` into it, resolve "
                                 f"the conflicts, and open its PR into `{destination}`, titled `{title}`. Once that "
                                 f"merges, this PR closes by itself. See \"Resolve a conflict between mainlines\" "
                                 f"in `{_POLICY}`.")
        lines.append(f"{NOTICE}#{number} conflicts in {', '.join(conflicts)}. Resolve it on a branch "
                     f"sync/main-to-{name} made from {destination}; #{number} then closes by itself."
                     + (f" GitHub also refused auto-merge ({refused})." if refused is not None else ""))
    elif refused is not None:
        lines.append(f"{WARNING}GitHub refused auto-merge for #{number} ({refused}). Merge it by hand with "
                     "Create a merge commit once its checks pass.")
    return lines


def _retitle_sync(repo: Repo, pull: PullRequest, version: Version | None, destination: str) -> list[str]:
    """Retitle an open PR from ``main`` for a newer release, and its merge commit with it."""
    title = _sync_title(version, destination)
    repo.hub.update_pull(pull.number, title=title, body=_sync_body(version, destination))
    lines = [f"Retitled #{pull.number}, which follows main, {title}."]
    # Auto-merge holds the merge commit's headline it was turned on with.
    if pull.auto_merge:
        try:
            repo.hub.disable_auto_merge(pull.number)
        except GitHubError:
            pass                                    # GitHub turned it off meanwhile: it is turned on below
    refused = _enable_auto_merge(repo, pull.number, title)
    if refused is not None:
        lines.append(f"{WARNING}GitHub refused auto-merge for #{pull.number} ({refused}). Merge it by hand with "
                     "Create a merge commit once its checks pass.")
    return lines


def _sync_body(version: Version | None, destination: str) -> str:
    """The description of the PR from ``main`` into ``destination``."""
    shipped = f"release {version}" if version is not None else "what has shipped"
    return f"Brings {shipped} from `main` into `{destination}`. It merges itself once its checks pass."


# ── CD: clean up ─────────────────────────────────────────────────────────────

def cd_cleanup(repo: Repo, branch: str, sha: str) -> list[str]:
    """Delete a merged PR's side branch; after a release, close the PRs into its test branch.

    A repair's merge also cleans up for the PR it repaired. A branch that moved
    on after its merge is left alone, and a mainline is never deleted: a
    released test branch stays as it was released.

    :param repo: the repository
    :type repo: Repo
    :param branch: the branch pushed to
    :type branch: str
    :param sha: the pushed commit
    :type sha: str
    :return: summary lines
    :rtype: list[str]
    """
    pull, acting = _settled(repo, branch, sha)
    if pull is None:
        return []
    lines = []
    for action in _cleanup_plan(repo, branch, pull, acting):
        if action[0] == "close":
            _, number, merged, _ = action
            repo.hub.comment(number, f"Closed: {merged.head} shipped in #{merged.number}, and takes "
                                     "no more changes. Open this change against dev instead.")
            repo.hub.update_pull(number, state="closed")
            lines.append(f"Closed #{number}.")
        else:
            _, head, _ = action
            repo.push(f":refs/heads/{head}")
            lines.append(f"Deleted {head}.")
    return lines


def _cleanup_plan(repo: Repo, branch: str, pull: PullRequest, acting: PullRequest) -> list[tuple]:
    """What cleaning up after a settled push does, in order.

    Each action is ``("close", number, shipped_pull, line)`` for a PR into a
    test branch that has just shipped, or ``("delete", branch, line)`` for a
    merged side branch that has not moved since; ``line`` says it in words.
    """
    actions = []
    for merged in {pull.number: pull, acting.number: acting}.values():
        if staged_branch_version(merged.head) is not None and branch == "main":
            for other in repo.open_pulls():
                if other.base == merged.head:
                    actions.append(("close", other.number, merged, f"close #{other.number}, into {merged.head}"))
        if merged.from_fork or is_mainline(merged.head) or merged.head.startswith("test/"):
            continue
        if repo.tip(merged.head) == merged.head_sha:
            actions.append(("delete", merged.head, f"delete {merged.head}"))
    return actions


# ── CI: branch-policy ────────────────────────────────────────────────────────

def policy_verdict(repo: Repo, pull: PullRequest) -> dict:
    """Judge a PR, reading it only as git objects and text.

    CI runs this first on every PR, from ``main``'s copy of this code, so it
    never checks out, installs or runs anything from the PR.

    :param repo: the repository
    :type repo: Repo
    :param pull: the PR
    :type pull: PullRequest
    :return: ``{"ok": bool, "merge": "squash" | "merge", "problems": [...],
        "summary": str}``; the summary lists, for a PR into a test branch and
        for a test branch's release PR, the PRs the release holds
    :rtype: dict
    """
    problems = source_problems(pull.base, pull.head)
    method = merge_method(pull.head)
    if not can_judge(pull.base, pull.head):
        return {"ok": False, "merge": method, "problems": problems, "summary": ""}
    repo.refresh()
    git = repo.git
    head = repo.fetch_pull(pull.number)
    base = f"refs/remotes/origin/{pull.base}"
    route, repaired = sync_route(pull.head), repair_number(pull.head)
    side = not is_mainline(pull.head) and route is None and repaired is None
    tags, latest = git.tags(), repo.latest()
    staged = staged_branches(repo)
    summary = ""

    if side:
        others = [branch for branch in ["main", "dev", *staged] if branch != pull.base]
        if foreign_commits(git, base, head, [f"refs/remotes/origin/{branch}" for branch in others]):
            problems.append(f"this branch brings in commits already on another mainline: start it from "
                            f"{pull.base}, and move your commits onto it")
    if pull.base == "dev":
        problems += changelog_problems("dev", git.changed_files(git.out("merge-base", base, head), head), tags)
    if staged_branch_version(pull.base) is not None:
        problems += staged_problems(pull.base, latest, tags, [branch for branch in staged if branch != pull.base])
        summary = _release_summary(repo, head)
    if route is not None and route[1] == pull.base:
        problems += _sync_problems(repo, route[0], base, head)
    if repaired is not None:
        problems += _repair_problems(repo, pull, base, head, repaired)
    if pull.base == "main" and repaired is None:
        version = staged_branch_version(pull.head) or hotfix_branch_version(pull.head)
        if version is not None:
            problems += release_problems(pull.head, pull.title, latest, tags, git.files(head, changelog.DIRECTORY),
                                         git.read(head, changelog.path(str(version))))
        if staged_branch_version(pull.head) is not None:
            summary = _release_summary(repo, head)
        if staged_branch_version(pull.head) is not None and not git.is_ancestor(repo.tip("main"), head):
            problems.append("this branch does not contain main's tip, which has a hotfix: merge the PR from main "
                            "into the test branch first")
        for other in repo.open_pulls():
            if other.base == "main" and repair_number(other.head) is not None:
                problems.append(f"main holds a release that is not tagged yet: wait for its repair #{other.number}, "
                                "which merges itself")
    return {"ok": not problems, "merge": method, "problems": problems, "summary": summary}


def _sync_problems(repo: Repo, source: str, base: str, head: str) -> list[str]:
    """A ``sync/`` branch brings the source's commits the base lacks, and nothing else."""
    git = repo.git
    source_tip = repo.tip(source)
    if source_tip is None:
        return [f"{source} does not exist"]
    brought = git.out("rev-list", head, f"^{base}").split()
    if not [commit for commit in brought if git.is_ancestor(commit, source_tip)]:
        return [f"this branch brings no commit of {source} that the base lacks: there is nothing to sync; close it"]
    problems = []
    own = set(git.first_parent_chain(base, head))
    stray = [commit for commit in brought if commit not in own and not git.is_ancestor(commit, source_tip)]
    if stray:
        problems.append(f"this branch brings {len(stray)} commit(s) that are not part of this sync, neither "
                        f"{source}'s nor made on it: create it from the destination, and merge only {source}")
    for path in git.changed_files(git.out("merge-base", base, head), head):
        content = git.read(head, path)
        if content is not None and conflict_markers(content):
            problems.append(f"{path} still has conflict markers")
    return problems


def _repair_problems(repo: Repo, pull: PullRequest, base: str, head: str, number: int) -> list[str]:
    """A ``repair/N`` branch is one commit that records #N's head without changing files."""
    git = repo.git
    squashed = repo.hub.pull_for_number(number)
    if (squashed is None or squashed.state != "merged" or squashed.base != pull.base
            or merge_method(squashed.head) != "merge" or len(git.parents(squashed.merge_sha)) != 1):
        return [f"#{number} is not a PR squashed into {pull.base} that needed a merge commit"]
    chain = git.first_parent_chain(base, head)
    parents = git.parents(chain[0]) if len(chain) == 1 else []
    if not (len(parents) == 2 and parents[1] == squashed.head_sha and git.tree(chain[0]) == git.tree(parents[0])):
        return [f"this branch must be one commit that records {squashed.head_sha[:12]} without changing any files"]
    return []


def _release_summary(repo: Repo, head: str) -> str:
    """The PRs a staged release holds once this PR merges, for its notes.

    Everything on ``head`` that ``main`` lacks: the feature/, bugfix/ and
    testfix/ PRs, and any PR labelled ``breaking``. The list is the whole
    release so far, whichever PR into the test branch, or the release PR,
    shows it.
    """
    commits = repo.git.out("rev-list", "--reverse", head, f"^{repo.tip('main')}").split()
    entries = [changelog.Entry(merged.number, merged.title, merged.head.split("/", 1)[0], "breaking" in merged.labels)
               for merged in _merged_pulls(repo, commits)]
    return (changelog.block(entries, "PRs in this release")
            or "This release holds no feature/, bugfix/ or testfix/ PR yet.")
