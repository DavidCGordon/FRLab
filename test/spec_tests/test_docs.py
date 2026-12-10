"""The documentation's own invariants: what holds for every page, not for one module.

The published pages are explainers, so none of them carries an open question:
`docs/contributing/writing-standards/Applying These Standards.md` allows
`**OPEN:**` markers in drafts only, and a page is finished when none remain.
The bibliography page is generated from `bibliography.bib`, and the two must
agree, since pages cite entries by linking the page's headings.
"""
import importlib.util
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_no_published_page_has_an_open_question():
    # contributing/ is where the standards describe the marker itself
    pages = [p for p in DOCS.rglob("*.md") if "_build" not in p.parts and "contributing" not in p.parts]
    marked = [str(p.relative_to(DOCS)) for p in pages if "**OPEN:**" in p.read_text(encoding="utf-8")]
    assert marked == []


def test_bibliography_page_matches_the_bib_file():
    spec = importlib.util.spec_from_file_location("make_bibliography", DOCS / "theory" / "make_bibliography.py")
    make_bibliography = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_bibliography)
    bib = (DOCS / "theory" / "bibliography.bib").read_text(encoding="utf-8")
    page = (DOCS / "theory" / "Bibliography.md").read_text(encoding="utf-8")
    # regenerate with: python docs/theory/make_bibliography.py
    assert page == make_bibliography.render(bib)
