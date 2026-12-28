"""MkDocs hook: build the package catalogue from the reference sources.

The catalogue is read from the group pages of the Python reference
(``doc/Python/index.rst`` and the pages its table of contents names), which
the maintainers keep up to date. For each package, a link is shown for every
reference that has a page for it: C, Python, Julia and the Fortran PDF.
Packages with a Fortran PDF but no Python group are listed separately, with
the one-line description from ``src/README.packages``.

Pages opt in with a marker comment:

* ``<!-- galahad:packages -->`` expands to the grouped catalogue;
* ``<!-- galahad:fortran-pdfs -->`` expands to a table of every Fortran PDF.
"""

from __future__ import annotations

import re
from pathlib import Path

PACKAGES_MARKER = "<!-- galahad:packages -->"
PDFS_MARKER = "<!-- galahad:fortran-pdfs -->"

# PDFs in doc/ that are not package documentation. ccqp.pdf has no package
# in src/ and holds a copy of the CRO guide.
NOT_PACKAGES = {"galahad", "paper_v1", "lanb2win", "symbols", "ccqp"}

# Descriptions for packages that src/README.packages lists without one.
DESCRIPTIONS = {
    "lancelot_simple": "easy-to-use interface to LANCELOT for small problems",
    "lsp": "reorder linearly-constrained linear least-squares to standard form",
}

TITLE_UNDERLINE = re.compile(r"^[-=^~]{4,}\s*$")
TOC_ENTRY = re.compile(r"^\s+(\S+)\s+-\s+(.+?)\s*<(\w+)>\s*$")
TOC_NAME = re.compile(r"^\s+([a-z0-9_]+)\s*$")
README_ROW = re.compile(r"^(\w+)\s*\|\s*\w+\s*\|\s*(.+?)\s*$")

_root: Path


def on_config(config):
    global _root
    _root = Path(config["config_file_path"]).resolve().parent
    return config


def _title(lines: list[str]) -> str:
    for previous, line in zip(lines, lines[1:]):
        if TITLE_UNDERLINE.match(line) and previous.strip():
            return previous.strip()
    return ""


def _toctree(lines: list[str]) -> list[str]:
    """Lines of the first toctree body, without its options."""
    body, inside = [], False
    for line in lines:
        if line.startswith(".. toctree::"):
            inside = True
            continue
        if inside:
            if line.strip().startswith(":"):
                continue
            if line.strip() and not line.startswith(" "):
                break
            body.append(line)
    return body


def _groups() -> list[tuple[str, list[tuple[str, str, str]]]]:
    python = _root / "doc" / "Python"
    index = (python / "index.rst").read_text().splitlines()
    groups = []
    for line in _toctree(index):
        name = TOC_NAME.match(line)
        if not name or not (python / f"{name[1]}.rst").exists():
            continue
        lines = (python / f"{name[1]}.rst").read_text().splitlines()
        entries = [m.groups() for m in map(TOC_ENTRY.match, _toctree(lines)) if m]
        if entries:
            groups.append((_title(lines), entries))
    return groups


def _descriptions() -> dict[str, str]:
    readme = _root / "src" / "README.packages"
    rows = (README_ROW.match(line) for line in readme.read_text().splitlines())
    found = {m[1]: m[2] for m in rows if m and m[2] != "..."}
    return DESCRIPTIONS | found


def _links(package: str, prefix: str) -> str:
    sources = {
        "Fortran": (_root / "doc" / f"{package}.pdf", f"reference/Fortran/{package}.pdf"),
        "C": (_root / "doc" / "C" / "rst-dir" / f"{package}.rst", f"reference/C/{package}.html"),
        "Python": (_root / "doc" / "Python" / f"{package}.rst", f"reference/Python/{package}.html"),
        "Julia": (_root / "doc" / "Julia" / "rst-dir" / f"{package}.rst", f"reference/Julia/{package}.html"),
    }
    # Raw anchors: the reference pages are built by Sphinx after MkDocs, so
    # MkDocs cannot validate them as documentation links.
    return " ".join(
        f'<a href="{prefix}{target}">{language}</a>'
        for language, (source, target) in sources.items()
        if source.exists()
    )


def _catalogue(prefix: str) -> str:
    out, listed = [], set()
    for title, entries in _groups():
        out += [f"## {title}", "", "| Package | Purpose | Documentation |", "|---|---|---|"]
        for name, purpose, package in entries:
            listed.add(package)
            out.append(f"| **{name}** | {purpose} | {_links(package, prefix)} |")
        out.append("")

    descriptions = _descriptions()
    extra = sorted(
        p.stem
        for p in (_root / "doc").glob("*.pdf")
        if not p.stem.endswith("_c") and p.stem not in listed | NOT_PACKAGES
    )
    if extra:
        out += [
            "## Further Fortran packages",
            "",
            "These packages are documented for Fortran only.",
            "",
            "| Package | Purpose | Documentation |",
            "|---|---|---|",
        ]
        for package in extra:
            purpose = descriptions.get(package, "")
            out.append(f"| **{package.upper()}** | {purpose} | {_links(package, prefix)} |")
        out.append("")
    return "\n".join(out)


def _pdfs() -> str:
    descriptions = _descriptions()
    out = ["| Package | Purpose | PDF |", "|---|---|---|"]
    for pdf in sorted((_root / "doc").glob("*.pdf")):
        stem = pdf.stem
        if stem.endswith("_c") or stem in NOT_PACKAGES:
            continue
        purpose = descriptions.get(stem, "")
        out.append(f'| **{stem.upper()}** | {purpose} | <a href="{stem}.pdf">{stem}.pdf</a> |')
    return "\n".join(out)


def on_page_markdown(markdown, page, config, files):
    if PACKAGES_MARKER in markdown:
        prefix = "../" * page.url.count("/")
        markdown = markdown.replace(PACKAGES_MARKER, _catalogue(prefix))
    if PDFS_MARKER in markdown:
        markdown = markdown.replace(PDFS_MARKER, _pdfs())
    return markdown
