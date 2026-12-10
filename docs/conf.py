"""Sphinx configuration for the FRLab documentation.

Build from the repository root with::

    pip install -e ".[docs]"
    sphinx-build -b html docs docs/_build/html

The prose is Markdown, read through MyST, and written so that GitHub renders it
too: the ``source-read`` hooks below translate what the two read differently.
The API reference under ``api/`` is generated from the docstrings on every
build and is not checked in.

Hosted docs are built only from release and candidate tags. Each build's title
names its tag, and links that leave ``docs/`` point at the commit being built,
so the docs for a release never send readers to newer code. See "Documentation
site" in ``contributing/CD and Publishing.md``.
"""
import os
import re
import subprocess
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as distribution_version
from pathlib import Path
from urllib.parse import quote, unquote

DOCS = Path(__file__).resolve().parent


def built_ref():
    """Name the git branch or tag this build is made from.

    Read the Docs states it in ``READTHEDOCS_GIT_IDENTIFIER``; a local build
    asks git for the current branch, and falls back to ``main`` outside a clone.

    :return: the branch or tag name
    :rtype: str
    """
    if "READTHEDOCS_GIT_IDENTIFIER" in os.environ:
        return os.environ["READTHEDOCS_GIT_IDENTIFIER"]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=DOCS, capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "main"
    return result.stdout.strip()


REF = built_ref()
# A pull-request preview on Read the Docs is named by its PR number, which is no
# git ref; its commit hash is, and is exact for every other build too.
REPO_URL = (
    "https://github.com/DavidCGordon/FRLab/blob/"
    + os.environ.get("READTHEDOCS_GIT_COMMIT_HASH", REF) + "/"
)

project = "FRLab"
author = "David Gordon"
copyright = "David Gordon"
# The version is the git tag's, which the installed distribution reports (the
# docs build installs the package, for the API reference). Sphinx shows it in
# the API reference's metadata.
try:
    release = version = distribution_version("FRLab")
except PackageNotFoundError:
    release = version = "0+unknown"

extensions = [
    "myst_parser",
    "sphinx.ext.apidoc",
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

# The documents write math as $...$ and $$...$$, and GitHub renders that too.
myst_enable_extensions = ["dollarmath", "amsmath"]
# Headings down to this level get anchors, so links of the form Doc.md#section resolve.
myst_heading_anchors = 4

exclude_patterns = ["_build"]

# One page per module, generated from src/. Several packages have no
# __init__.py (Cryptanalysis/Attacks, Tools/AlgClosure), hence the namespaces.
apidoc_modules = [
    {
        "path": "../src/FRLab",
        "destination": "api",
        "separate_modules": True,
        "module_first": True,
        "implicit_namespaces": True,
        # A package that re-exports a class would otherwise document it a
        # second time; each object appears on the page of the module defining it.
        "automodule_options": {"members", "undoc-members", "show-inheritance", "ignore-module-all"},
    },
]
autodoc_member_order = "bysource"
# The docstrings mark code with single backticks, as Markdown does.
default_role = "code"
autodoc_typehints = "description"



def link_outside_docs(app, docname, source):
    """Point links that leave ``docs/`` at the repository.

    The documents link to source files, tests, agent files and the README by
    relative path, which works on GitHub but names nothing inside the built
    site. A link to a module or package of the library goes to its page in the
    API reference, which ``apidoc`` has written by the time pages are read;
    any other goes to the file on GitHub. Images are left alone: Sphinx copies
    those in from wherever they are.
    """
    folder = (DOCS / docname).parent
    package = DOCS.parent / "src"

    def link(match):
        target = (folder / unquote(match.group(2))).resolve()
        if DOCS in target.parents or not target.exists():
            return match.group(0)
        if package in target.parents:
            parts = target.relative_to(package).with_suffix("").parts
            if parts[-1] == "__init__":
                parts = parts[:-1]
            page = DOCS / "api" / (".".join(parts) + ".rst")
            if page.exists():
                return match.group(1) + "(" + quote(Path(os.path.relpath(page, folder)).as_posix()) + ")"
        return match.group(1) + "(" + REPO_URL + quote(target.relative_to(DOCS.parent).as_posix()) + (match.group(3) or "") + ")"

    source[0] = re.sub(r"((?<!!)\[[^\]\n]*\])\((\.\.[^()#\s]*)(#[^()\s]*)?\)", link, source[0])


FENCE = re.compile(r"^((?:[ \t]*>[ \t]?)*[ \t]*)(`{3,}|~{3,})(.*)$")


def read_github_math(app, docname, source):
    """Turn the math syntax GitHub needs into the syntax MyST reads.

    GitHub applies Markdown inside ``$...$`` before it renders the math: a
    ``_`` in one formula and a ``_`` in the next become italics, and ``\\,``
    or ``\\{`` lose their backslash. So the documents write inline math as
    ``$`...`$`` and display math as a ``math`` code block, the two forms
    GitHub renders without reading the TeX as Markdown. MyST reads neither:
    this turns them into ``$...$`` and ``$$...$$``. Other code blocks are left
    as they are. MyST does not take a blockquote's ``>`` off the lines of a
    ``$$`` block, so display math inside a blockquote becomes one line.
    """
    out = []
    fence = None
    for line in source[0].split("\n"):
        match = FENCE.match(line)
        if fence is not None:
            prefix, marker, is_math, body = fence
            if match and match.group(2).startswith(marker) and not match.group(3).strip():
                if not is_math:
                    out.append(line)
                elif ">" in prefix:
                    out.append(prefix + "$$" + " ".join(body) + "$$")
                else:
                    # A fence interrupts a paragraph on GitHub; a $$ line does
                    # not in MyST, so the blank lines keep the block a block.
                    out += ["", prefix + "$$"] + body + [prefix + "$$", ""]
                fence = None
            elif is_math:
                body.append(re.sub(r"^(?:[ \t]*>[ \t]?)+", "", line).strip() if ">" in prefix else line)
            else:
                out.append(line)
        elif match:
            is_math = match.group(3).strip() == "math"
            fence = (match.group(1), match.group(2), is_math, [])
            if not is_math:
                out.append(line)
        else:
            out.append(re.sub(r"\$`([^`\n]+)`\$", r"$\1$", line))
    source[0] = "\n".join(out)


def unwrap_environments(app, docname, source):
    """Take the ``$$`` off display math that is a single AMS environment.

    GitHub needs display math around ``\\begin{align*}``. Sphinx wraps any ``$$``
    block containing a line break in a ``split`` environment, and ``align``
    inside ``split`` is an error in MathJax ("Erroneous nesting of equation
    structures"). Without the ``$$``, MyST's ``amsmath`` extension passes the
    environment through as it stands.
    """
    source[0] = re.sub(
        r"^([ \t]*)\$\$[ \t]*\n\s*(\\begin\{(align|gather|multline|alignat|flalign|equation)\*?\}.*?\\end\{\3\*?\})\s*\n[ \t]*\$\$[ \t]*$",
        r"\1\2",
        source[0],
        flags=re.DOTALL | re.MULTILINE,
    )


def add_listed_pages(app, docname, source):
    """Put the pages a document lists into the site's navigation.

    A page that heads a group of pages lists them as Markdown links, which
    GitHub can follow, each list just after a line ``<!-- toctree -->``. This
    appends a hidden toctree naming the same pages in the same order, so the
    sidebar nests them under the page. The first link of each item names the
    page.
    """
    lines = source[0].split("\n")
    entries = []
    for start, marker in enumerate(lines):
        if marker != "<!-- toctree -->":
            continue
        listed = False
        for line in lines[start + 1:]:
            if not line.strip():
                if listed:
                    break
                continue
            item = re.match(r"^[-*] \[[^\]]*\]\(([^)#\s]+)\.md\)", line)
            if item:
                entries.append(unquote(item.group(1)))
                listed = True
            elif not line.startswith(" "):
                break
    if entries:
        source[0] += "\n\n```{toctree}\n:hidden:\n\n" + "\n".join(entries) + "\n```\n"


def skip_reexports(app, what, name, obj, skip, options):
    """Document each object once, on the page of the module that defines it.

    ``FRLab`` re-exports the ``FeedbackRegister`` class, whose name is also that
    of the module it lives in, so documenting it under the package as well
    gives two objects the address ``FRLab.FeedbackRegister``.
    """
    current = app.env.temp_data.get("autodoc:module")
    if what == "module" and current and getattr(obj, "__module__", current) != current:
        return True
    return skip


def write_changelog_index(app):
    """Generate the Changelog page: every version's release notes, newest first.

    ``changelog/`` holds one file per version, ``M.m.p.md`` (see "Release
    notes" in ``contributing/Releasing.md``). Versions are sorted as numbers,
    so 0.10.0 comes after 0.9.0. The page is regenerated on every build and is
    not checked in, so it always lists exactly the files present.
    """
    folder = DOCS / "changelog"
    folder.mkdir(exist_ok=True)
    versions = sorted(
        (tuple(int(part) for part in file.stem.split(".")) for file in folder.glob("*.md")
         if re.fullmatch(r"\d+\.\d+\.\d+", file.stem)),
        reverse=True,
    )
    lines = ["# Changelog", "", "The release notes of every version, newest first.", ""]
    if versions:
        lines += ["```{toctree}", ":maxdepth: 1", ""] + [".".join(map(str, v)) for v in versions] + ["```"]
    else:
        lines.append("No releases yet.")
    text = "\n".join(lines) + "\n"
    index = folder / "index.md"
    if not index.exists() or index.read_text(encoding="utf-8") != text:
        index.write_text(text, encoding="utf-8")


def setup(app):
    app.connect("builder-inited", write_changelog_index)
    app.connect("source-read", link_outside_docs)
    app.connect("source-read", read_github_math)
    app.connect("source-read", unwrap_environments)
    app.connect("source-read", add_listed_pages)
    app.connect("autodoc-skip-member", skip_reexports)


html_theme = "furo"
# Hosted docs are built only from version tags: releases (v1.4.0) and
# candidates (v1.4.0-rc2), each named by its tag. Branch names never start with
# "v". main always holds the newest release, so it is named by the version
# setuptools-scm reads from its tag. Any other build, a local one on dev for
# instance, describes unreleased work, whatever version it last recorded.
if REF.startswith("v"):
    html_title = f"FRLab {REF[1:]}"
elif REF == "main":
    html_title = f"FRLab {release}"
else:
    html_title = "FRLab (unreleased)"
