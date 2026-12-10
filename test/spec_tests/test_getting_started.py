"""The Getting Started series runs as written and prints what its pages say.

Each page continues the ones before it, so a series is run as a reader would
run it: every ```python block of every page, in reading order, in one
namespace. The pages write no explanatory comments inside code, so every
comment line of a block (`# <text>`) is a line of the output the block must
print, in order. A block with no comment lines must still run; its output, if
any, is shown on the page in a ```text block, because it contains timings.

The order of the pages is the order of the list under the `<!-- toctree -->`
marker of `docs/getting-started/index.md`, the same list the site's sidebar is
built from. The cryptanalysis series uses objects from the basics series, so
it runs after it.
"""
import contextlib
import io
import re
from pathlib import Path
from urllib.parse import unquote

import pytest

GETTING_STARTED = Path(__file__).resolve().parents[2] / "docs" / "getting-started"


@pytest.mark.slow
@pytest.mark.parametrize("series", [["basics"], ["basics", "cryptanalysis"]], ids=["basics", "cryptanalysis"])
def test_every_block_prints_what_its_page_says(series, tmp_path, monkeypatch):
    # The pages save files (Output and Saving), so run where they can.
    monkeypatch.chdir(tmp_path)
    index = (GETTING_STARTED / "index.md").read_text(encoding="utf-8")
    pages = [
        GETTING_STARTED / unquote(link)
        for link in re.findall(r"^- \[[^\]]*\]\(([^)#\s]+\.md)\)", index, flags=re.MULTILINE)
        if unquote(link).split("/")[0] in series
    ]
    assert pages, "no pages listed for " + ", ".join(series)

    namespace = {"__name__": "__getting_started__"}
    for page in pages:
        blocks = re.findall(r"^```python\n(.*?)^```", page.read_text(encoding="utf-8"), flags=re.DOTALL | re.MULTILINE)
        for number, block in enumerate(blocks, 1):
            expected = [
                line.strip()[2:] if line.strip().startswith("# ") else line.strip()[1:]
                for line in block.split("\n")
                if line.strip().startswith("#")
            ]
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(compile(block, f"{page.name} block {number}", "exec"), namespace)
            if expected:
                actual = [line.rstrip() for line in printed.getvalue().rstrip("\n").split("\n")]
                assert actual == expected, f"{page.relative_to(GETTING_STARTED)}, block {number}"
