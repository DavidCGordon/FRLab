"""A throwaway git repository for the release-tooling tests.

Every test builds branch histories from scratch, so this sits in one place
rather than being repeated. The repository ignores the user's and the system's
git configuration, so settings such as commit signing or Windows line-ending
conversion cannot change a test's outcome.
"""
from pathlib import Path

from release_tools.gitcmd import Git

IDENTITY = {
    "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@example.com",
}


class Repo:
    """A repository whose ``main`` starts with one commit holding ``files``.

    :param root: an empty directory for the repository
    :type root: Path
    :param files: the first commit's files, path to contents
    :type files: dict[str, str]
    """

    def __init__(self, root: Path, files: dict[str, str]):
        self.path = root / "repo"
        self.path.mkdir()
        config = root / "gitconfig"
        config.write_text("", encoding="utf-8")
        self.git = Git(self.path, {"GIT_CONFIG_GLOBAL": str(config), "GIT_CONFIG_NOSYSTEM": "1", **IDENTITY})
        self.git.run("init", "-q", "-b", "main")
        self._write(files)
        self.git.run("add", "-A")
        self.git.run("commit", "-q", "-m", "initial")

    def _write(self, files: dict[str, str | None]):
        for name, content in files.items():
            file = self.path / name
            if content is None:
                file.unlink()
                continue
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(content, encoding="utf-8", newline="\n")

    def _checkout(self, branch: str):
        # move() can repoint the checked-out branch without touching the
        # working files; resetting stops the next commit from undoing it.
        self.git.run("checkout", "-q", branch)
        self.git.run("reset", "-q", "--hard")

    def commit(self, branch: str, files: dict[str, str | None], message: str = "change") -> str:
        """Commit file changes on a branch; None deletes a file. Returns the commit."""
        self._checkout(branch)
        self._write(files)
        self.git.run("add", "-A")
        self.git.run("commit", "-q", "-m", message)
        return self.git.sha("HEAD")

    def branch(self, name: str, start: str) -> str:
        """Create a branch at ``start``. Returns its commit."""
        self.git.run("branch", name, start)
        return self.git.sha(name)

    def squash(self, source: str, target: str, message: str = "squash") -> str:
        """Squash-merge ``source`` into ``target``, as GitHub's squash button does."""
        self._checkout(target)
        self.git.run("merge", "--squash", "-q", source)
        self.git.run("commit", "-q", "-m", message)
        return self.git.sha("HEAD")

    def move(self, branch: str, commit: str):
        """Point a branch at a commit, as the bot's push does."""
        self.git.run("update-ref", f"refs/heads/{branch}", commit)

    def read(self, ref: str, path: str) -> str | None:
        """A file's contents at a ref, or None if absent there."""
        return self.git.read(ref, path)
