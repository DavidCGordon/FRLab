"""A thin wrapper around the git command line.

Every change the release tooling makes is built from plain git objects: merges
are computed with ``git merge-tree`` and commits written with
``git commit-tree``, so nothing touches a working tree or an index, and a
result can be inspected before any branch is moved.
"""
import os
import subprocess
import tempfile
from dataclasses import dataclass


class GitError(RuntimeError):
    """A git command failed."""


@dataclass(frozen=True)
class MergeResult:
    """The outcome of merging two commits without touching any branch.

    ``tree`` always exists; where ``conflicts`` names a path, that file holds
    conflict markers in it.
    """

    tree: str
    conflicts: tuple[str, ...]


@dataclass(frozen=True)
class Author:
    """Who wrote a commit, kept when the tooling rewrites one."""

    name: str
    email: str
    date: str


class Git:
    """Run git in one repository.

    :param cwd: the repository's directory
    :type cwd: str | os.PathLike
    :param env: environment variables added to every command, such as the
        committer identity
    :type env: dict[str, str] | None
    """

    def __init__(self, cwd, env: dict[str, str] | None = None):
        self.cwd = cwd
        self.env = {**os.environ, **(env or {})}

    def run(self, *args: str, input: str | None = None, check: bool = True,
            env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        """Run a git command and return its completed process.

        :param args: the git arguments
        :type args: str
        :param input: text passed on standard input
        :type input: str | None
        :param check: raise if the command fails
        :type check: bool
        :param env: extra environment for this command only
        :type env: dict[str, str] | None
        :return: the completed process, with text output
        :rtype: subprocess.CompletedProcess
        :raises GitError: if ``check`` is set and the command fails
        """
        # Bytes, not text mode: text mode on Windows would turn "\n" into
        # "\r\n" in everything written to git, file contents included.
        raw = subprocess.run(
            ["git", "-c", "core.quotePath=false", *args],
            cwd=self.cwd, input=None if input is None else input.encode("utf-8"),
            capture_output=True, env={**self.env, **(env or {})}, check=False,
        )
        result = subprocess.CompletedProcess(
            raw.args, raw.returncode,
            raw.stdout.decode("utf-8"), raw.stderr.decode("utf-8", errors="replace"),
        )
        if check and result.returncode != 0:
            raise GitError(f"git {' '.join(args)} failed:\n{result.stderr.strip()}")
        return result

    def out(self, *args: str, **kwargs) -> str:
        """Run a git command and return its standard output, stripped.

        :param args: the git arguments
        :type args: str
        :return: the output
        :rtype: str
        """
        return self.run(*args, **kwargs).stdout.strip()

    def sha(self, ref: str) -> str:
        """Resolve a ref to the commit it names."""
        return self.out("rev-parse", "--verify", f"{ref}^{{commit}}")

    def exists(self, ref: str) -> bool:
        """Whether a ref names a commit."""
        return self.run("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False).returncode == 0

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        """Whether ``ancestor`` is contained in ``descendant``'s history."""
        result = self.run("merge-base", "--is-ancestor", ancestor, descendant, check=False)
        if result.returncode not in (0, 1):
            raise GitError(result.stderr.strip())
        return result.returncode == 0

    def tags(self, pattern: str = "v*") -> list[str]:
        """The repository's tags matching a glob pattern."""
        return self.out("tag", "--list", pattern).splitlines()

    def parents(self, commit: str) -> list[str]:
        """A commit's parents, first parent first."""
        return self.out("rev-list", "--parents", "-n", "1", commit).split()[1:]

    def tree(self, commit: str) -> str:
        """The tree a commit records."""
        return self.out("rev-parse", f"{commit}^{{tree}}")

    def message(self, commit: str) -> str:
        """A commit's full message."""
        return self.run("log", "-1", "--format=%B", commit).stdout.rstrip("\n") + "\n"

    def author(self, commit: str) -> Author:
        """Who wrote a commit, and when."""
        name, email, date = self.out("log", "-1", "--format=%an%x00%ae%x00%aI", commit).split("\x00")
        return Author(name, email, date)

    def read(self, ref: str, path: str) -> str | None:
        """A file's contents at a commit or tree, or None if it is absent there."""
        result = self.run("cat-file", "-p", f"{ref}:{path}", check=False)
        return result.stdout if result.returncode == 0 else None

    def files(self, ref: str, directory: str) -> list[str]:
        """The paths of the files directly in a directory at a commit."""
        listing = self.out("ls-tree", "--name-only", ref, f"{directory.rstrip('/')}/")
        return listing.splitlines()

    def first_parent_chain(self, base: str, tip: str) -> list[str]:
        """The commits from ``base`` (exclusive) to ``tip`` along first parents, oldest first."""
        return self.out("rev-list", "--first-parent", "--reverse", f"{base}..{tip}").split()

    def changed_files(self, old: str, new: str) -> list[str]:
        """The paths that differ between two commits."""
        return self.out("diff", "--name-only", "--no-renames", old, new).splitlines()

    def merge(self, ours: str, theirs: str) -> MergeResult:
        """Merge two commits in memory, as ``git merge`` would.

        :param ours: the destination side; conflict markers label it first
        :type ours: str
        :param theirs: the side being merged in
        :type theirs: str
        :return: the merged tree, and the paths left in conflict
        :rtype: MergeResult
        :raises GitError: if git cannot compute the merge at all
        """
        result = self.run("merge-tree", "--write-tree", "--name-only", "--no-messages", ours, theirs, check=False)
        if result.returncode not in (0, 1):
            raise GitError(f"git merge-tree failed:\n{result.stderr.strip()}")
        tree, *conflicts = result.stdout.splitlines()
        return MergeResult(tree, tuple(path for path in conflicts if path))

    def commit(self, tree: str, parents: list[str], message: str, author: Author | None = None) -> str:
        """Write a commit object without moving any branch.

        :param tree: the tree the commit records
        :type tree: str
        :param parents: its parents, first parent first
        :type parents: list[str]
        :param message: its message
        :type message: str
        :param author: who wrote it; the configured identity if None
        :type author: Author | None
        :return: the new commit
        :rtype: str
        """
        env = None
        if author is not None:
            env = {"GIT_AUTHOR_NAME": author.name, "GIT_AUTHOR_EMAIL": author.email, "GIT_AUTHOR_DATE": author.date}
        parent_args = [arg for parent in parents for arg in ("-p", parent)]
        return self.out("commit-tree", tree, *parent_args, "-F", "-", input=message, env=env)

    def replace_file(self, tree: str, path: str, content: str | None) -> str:
        """Return a tree equal to ``tree`` except for one file.

        :param tree: the starting tree
        :type tree: str
        :param path: the file's path
        :type path: str
        :param content: the file's new contents, or None to remove it
        :type content: str | None
        :return: the new tree
        :rtype: str
        """
        with tempfile.TemporaryDirectory() as scratch:
            index = {"GIT_INDEX_FILE": os.path.join(scratch, "index")}
            self.run("read-tree", tree, env=index)
            if content is None:
                self.run("update-index", "--force-remove", path, env=index)
            else:
                blob = self.out("hash-object", "-w", "--stdin", input=content)
                self.run("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", env=index)
            return self.out("write-tree", env=index)
