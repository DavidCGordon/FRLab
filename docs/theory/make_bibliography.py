"""Write ``Bibliography.md`` from ``bibliography.bib``.

The ``.bib`` file is the source: run ``python docs/theory/make_bibliography.py``
after editing it. Each entry becomes a heading named by its key, so a page cites
an entry by linking ``Bibliography.md#<key in lower case>``; the heading anchor
is the same on GitHub and on the documentation site.
``test/spec_tests/test_docs.py`` checks that the page matches the ``.bib``.
"""
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent

HEADER = """# Bibliography

The papers and books the documentation and the code cite. A page cites an
entry by linking its heading here, and `bibliography.bib` beside this page
holds the same entries as BibTeX.
"""


def parse(bib):
    """Read the entries of a BibTeX file.

    :param bib: the file's text
    :type bib: str
    :return: one ``(key, fields)`` pair per entry, in file order; ``fields``
        maps each field name to its value with the outer braces removed
    :rtype: list[tuple[str, dict[str, str]]]
    """
    entries = []
    for match in re.finditer(r"^@(\w+)\{([^,]+),", bib, flags=re.MULTILINE):
        fields = {"type": match.group(1).lower()}
        i = match.end()
        while True:
            field = re.compile(r"\s*(\w+)\s*=\s*\{").match(bib, i)
            if not field:
                break
            depth, j = 1, field.end()
            while depth:
                depth += {"{": 1, "}": -1}.get(bib[j], 0)
                j += 1
            fields[field.group(1).lower()] = " ".join(bib[field.end():j - 1].split())
            i = bib.index(",", j) + 1 if bib[j:].lstrip().startswith(",") else j
        entries.append((match.group(2).strip(), fields))
    return entries


ACCENTS = {"'": "\N{COMBINING ACUTE ACCENT}", '"': "\N{COMBINING DIAERESIS}", "`": "\N{COMBINING GRAVE ACCENT}"}


def plain(value):
    """Turn a BibTeX value into text: drop protecting braces, convert accents and dashes.

    Math (``$...$``) keeps its braces and is written as ``$`...`$``, the inline
    form the documentation uses.
    """
    out = []
    for i, part in enumerate(re.split(r"\$([^$]*)\$", value)):
        if i % 2:
            out.append(f"$`{part}`$")
            continue
        part = part.replace(r"\c{c}", "ç")
        part = re.sub(r"""\\(['"`])\{?([A-Za-z])\}?""", lambda m: unicodedata.normalize("NFC", m.group(2) + ACCENTS[m.group(1)]), part)
        part = part.replace("---", "—").replace("--", "–")
        out.append(part.replace("{", "").replace("}", ""))
    return "".join(out)


def names(authors):
    """Write ``Last, First and Last, First`` as ``First Last, First Last and First Last``."""
    people = []
    for person in plain(authors).split(" and "):
        last, _, first = person.partition(",")
        people.append(f"{first.strip()} {last.strip()}".strip())
    return people[0] if len(people) == 1 else ", ".join(people[:-1]) + " and " + people[-1]


def render(bib):
    """The text of ``Bibliography.md`` for a BibTeX file.

    :param bib: the file's text
    :type bib: str
    :return: the page
    :rtype: str
    """
    lines = [HEADER]
    for key, f in sorted(parse(bib), key=lambda entry: entry[0].lower()):
        parts = [names(f["author"]) + "." if "author" in f else "", f"*{plain(f['title'])}*."]
        venue = plain(f.get("journal") or f.get("booktitle") or "")
        if "series" in f:
            venue += f", {plain(f['series'])}"
        if "volume" in f:
            venue += f" vol. {f['volume']}" if "series" in f else f", vol. {f['volume']}"
            venue += f", no. {plain(f['number'])}" if "number" in f else ""
        if "pages" in f:
            venue += f", pp. {plain(f['pages'])}"
        if not venue and "publisher" in f:
            venue = plain(f["publisher"])
        parts.append(f"{venue}, {f['year']}." if venue else f"{f['year']}.")
        if "doi" in f:
            parts.append(f"[doi:{f['doi']}](https://doi.org/{f['doi']})")
        elif "url" in f:
            parts.append(f"<{f['url']}>")
        lines.append(f"## {key}\n\n" + " ".join(p for p in parts if p) + "\n")
    return "\n".join(lines)


if __name__ == "__main__":
    (HERE / "Bibliography.md").write_text(render((HERE / "bibliography.bib").read_text(encoding="utf-8")), encoding="utf-8")
