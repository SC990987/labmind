"""Checks that paper cards describe real papers, and authoritative BibTeX.

Every citation in a report must come from a paper card, and every card from a
real record. ``verify_card`` compares a card's title, authors, year and DOI
with arXiv, and checks that its DOI resolves to the same paper (Semantic
Scholar or INSPIRE-HEP). ``fetch_bibtex`` takes the BibTeX entry from the
database that is authoritative for the field (INSPIRE-HEP for high-energy
physics, Semantic Scholar otherwise, or arXiv) instead of writing one by hand.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Any

from labmind.literature import arxiv, http
from labmind.literature.citations import INSPIRE_URL, S2_URL, _s2_headers, _s2_id
from labmind.memory.documents import Document

_BIBTEX_BLOCK = re.compile(r"```bibtex[ \t]*\n(.*?)```", re.S)


def _norm(text: Any) -> str:
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"\\[a-zA-Z]+|[{}$]", " ", text)  # LaTeX commands and braces in titles
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _surname(name: Any) -> str:
    parts = _norm(name).split()
    return parts[-1] if parts else ""


def _similar(a: Any, b: Any) -> float:
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def _check(checks: list[dict], level: str, what: str, message: str) -> None:
    checks.append({"level": level, "check": what, "message": message})


def bibtex_fields(entry: str) -> dict[str, str]:
    """Fields of one BibTeX entry (``title = {...}`` or ``"..."``, nested braces allowed), lower-case keys."""
    out: dict[str, str] = {}
    for m in re.finditer(r"(\w+)\s*=\s*", entry):
        key, i = m.group(1).lower(), m.end()
        if i >= len(entry):
            break
        if entry[i] == "{":
            depth, j = 0, i
            while j < len(entry):
                depth += {"{": 1, "}": -1}.get(entry[j], 0)
                if depth == 0:
                    break
                j += 1
            value = entry[i + 1:j]
        elif entry[i] == '"':
            j = entry.find('"', i + 1)
            value = entry[i + 1:j if j > 0 else len(entry)]
        else:
            value = re.match(r"[^,}\s]*", entry[i:]).group(0)
        out.setdefault(key, " ".join(value.replace("{", "").replace("}", "").split()))
    return out


def _bib_first_surname(authors: str) -> str:
    """Surname of the first author in a BibTeX author field ("Last, First and ..." or "First Last and ...")."""
    first = authors.split(" and ")[0]
    return _surname(first.split(",")[0]) if "," in first else _surname(first)


def _check_bibtex(checks: list[dict], card: Document, paper: Any) -> None:
    """The card's BibTeX entry (what a paper will print) against arXiv."""
    m = _BIBTEX_BLOCK.search(card.body)
    if not m:
        _check(checks, "warning", "bibtex", "the card has no BibTeX entry (labmind lit bibtex <id> --write)")
        return
    f = bibtex_fields(m.group(1))
    if f.get("title") and _similar(f["title"], paper.title) < 0.85:
        _check(checks, "error", "bibtex", f"the BibTeX title {f['title']!r} is not arXiv's {paper.title!r}")
    if f.get("year", "").isdigit() and paper.year and not 0 <= int(f["year"]) - paper.year <= 2:
        _check(checks, "error", "bibtex", f"the BibTeX year {f['year']} does not fit arXiv's {paper.year}")
    eprint = re.sub(r"v\d+$", "", f.get("eprint", ""))
    if eprint and eprint != paper.id:
        _check(checks, "error", "bibtex", f"the BibTeX eprint {f['eprint']} is not {paper.id}")
    if f.get("doi") and paper.doi and f["doi"].lower() != paper.doi.lower():
        _check(checks, "warning", "bibtex", f"the BibTeX DOI {f['doi']} differs from arXiv's {paper.doi}")
    authors = f.get("author", "")
    if not authors:
        _check(checks, "error", "bibtex", "the BibTeX entry has no authors")
    elif re.search(r"\band others\b", authors) and len(paper.authors) <= 10:
        _check(checks, "warning", "bibtex", f"the BibTeX author list is cut short ('and others') although arXiv lists "
                                            f"{len(paper.authors)} authors")
    elif _bib_first_surname(authors) != (_surname(paper.authors[0]) if paper.authors else ""):
        _check(checks, "error", "bibtex", "the BibTeX first author is not arXiv's first author")
    if not any(c["check"] == "bibtex" for c in checks):
        _check(checks, "ok", "bibtex", "title, year, identifiers and authors fit arXiv")


def verify_card(card: Document, doi_source: str | None = "s2") -> dict[str, Any]:
    """Compare a paper card with the records it claims to describe.

    Levels: ``ok``; ``warning`` (a difference worth a look, such as a journal year after the preprint year);
    ``error`` (the record does not exist or describes another paper: the citation must not be used);
    ``unchecked`` (the service could not be reached; check again later).
    """
    checks: list[dict] = []
    meta = card.meta
    authors = [str(a) for a in meta.get("authors") or []]
    if card.id.lower().startswith("arxiv:"):
        try:
            paper = arxiv.metadata(card.id.split(":", 1)[1])
        except arxiv.ArxivError as exc:
            _check(checks, "error", "arxiv", f"{exc}: the card describes a paper arXiv does not have")
            paper = None
        except http.HttpError as exc:
            _check(checks, "unchecked", "arxiv", f"arXiv could not be reached ({exc})")
            paper = None
        if paper is not None:
            sim = _similar(paper.title, card.title)
            if sim >= 0.97:
                _check(checks, "ok", "title", "matches arXiv")
            elif sim >= 0.85:
                _check(checks, "warning", "title", f"close to arXiv's but not equal: arXiv has {paper.title!r}")
            else:
                _check(checks, "error", "title", f"arXiv's title is {paper.title!r}, not {card.title!r}")
            ours = [_surname(a) for a in authors]
            theirs = [_surname(a) for a in paper.authors]
            if not ours:
                _check(checks, "error", "authors", "the card lists no authors")
            elif ours == theirs:
                _check(checks, "ok", "authors", f"all {len(theirs)} match arXiv")
            elif ours[0] == (theirs[0] if theirs else None) and set(ours) <= set(theirs):
                _check(checks, "warning", "authors", f"first author matches; the card lists {len(ours)} of arXiv's "
                                                     f"{len(theirs)} authors")
            else:
                _check(checks, "error", "authors", f"arXiv lists {', '.join(paper.authors[:4])}"
                                                   f"{' et al.' if len(paper.authors) > 4 else ''}")
            year = meta.get("year")
            try:
                year_n = int(str(year).strip()) if year is not None else None
            except ValueError:
                year_n = None
            if year is None:
                _check(checks, "error", "year", f"missing (arXiv: {paper.year})")
            elif year_n is None:
                _check(checks, "error", "year", f"{year!r} on the card is not a year (arXiv: {paper.year})")
            elif year_n == paper.year:
                _check(checks, "ok", "year", "matches arXiv")
            elif paper.year and 0 < year_n - paper.year <= 2:
                _check(checks, "warning", "year", f"{year} on the card, {paper.year} on arXiv (journal year?)")
            else:
                _check(checks, "error", "year", f"{year} on the card, {paper.year} on arXiv")
            if meta.get("doi") and paper.doi and str(meta["doi"]).lower() != paper.doi.lower():
                _check(checks, "warning", "doi", f"the card has {meta['doi']}, arXiv has {paper.doi}")
            _check_bibtex(checks, card, paper)
    elif not meta.get("doi"):
        _check(checks, "error", "identifier", "no arXiv id and no DOI: the paper cannot be checked; find it on arXiv "
                                              "or give its DOI")
    if meta.get("doi") and doi_source:
        _check_doi(checks, str(meta["doi"]), card.title, doi_source)
    if card.id.lower().startswith("arxiv:") and not (meta.get("source_sha256") or meta.get("version")):
        _check(checks, "warning", "source", "the card was not made by `labmind lit get`, so the paper's text was "
                                            "never fetched; fetch it before citing its content")
    levels = {c["level"] for c in checks}
    verdict = "fabricated or wrong" if "error" in levels else ("check" if levels & {"warning", "unchecked"} else "verified")
    return {"id": card.id, "title": card.title, "verdict": verdict, "checks": checks}


def _check_doi(checks: list[dict], doi: str, title: str, source: str) -> None:
    try:
        if source == "inspire":
            data = http.get_json(INSPIRE_URL, {"q": f"doi:{doi}", "size": 1, "fields": "titles"}, min_interval=0.4)
            hits = (data.get("hits") or {}).get("hits") or []
            found = ((hits[0].get("metadata") or {}).get("titles") or [{}])[0].get("title") if hits else None
        else:
            data = http.get_json(f"{S2_URL}/paper/DOI:{doi}", {"fields": "title"}, headers=_s2_headers(),
                                 min_interval=1.1, retry_delays=(2.0, 5.0))
            found = data.get("title")
    except http.HttpError as exc:
        if getattr(exc, "status", None) == 404 or "HTTP 404" in str(exc):
            _check(checks, "error", "doi", f"{doi} does not resolve ({source})")
        else:
            _check(checks, "unchecked", "doi", f"{source} could not be reached ({exc})")
        return
    if not found:
        _check(checks, "error", "doi", f"{doi} has no record in {source}")
    elif _similar(found, title) >= 0.85:
        _check(checks, "ok", "doi", f"resolves to the same paper ({source})")
    else:
        _check(checks, "error", "doi", f"{doi} resolves to {found!r} ({source})")


def fetch_bibtex(ref: str, source: str = "inspire") -> str:
    """The BibTeX entry of a paper (an arXiv id or ``doi:<doi>``) from INSPIRE-HEP, Semantic Scholar or arXiv."""
    is_doi = ref.lower().startswith("doi:")
    if source == "inspire":
        q = f"doi:{ref[4:]}" if is_doi else f"arxiv:{arxiv.parse_id(ref)[0]}"
        body, _ = http.get(INSPIRE_URL, {"q": q, "size": 1, "format": "bibtex"}, min_interval=0.4)
        text = body.decode("utf-8", errors="replace").strip()
    elif source == "s2":
        data = http.get_json(f"{S2_URL}/paper/{ref if is_doi else _s2_id(ref)}", {"fields": "citationStyles"},
                             headers=_s2_headers(), min_interval=1.1, retry_delays=(2.0, 5.0, 15.0))
        text = str((data.get("citationStyles") or {}).get("bibtex") or "").strip()
    elif source == "arxiv":
        if is_doi:
            raise LookupError("arXiv BibTeX needs an arXiv id")
        text = arxiv.bibtex(arxiv.metadata(ref))
    else:
        raise ValueError(f"unknown BibTeX source {source!r}: use inspire, s2 or arxiv")
    if not text.startswith("@"):
        raise LookupError(f"{source} has no BibTeX record for {ref}")
    return text


def set_card_bibtex(card: Document, bibtex: str, source: str) -> None:
    """Put ``bibtex`` in the card's Citation section (replacing the entry there) and record its source."""
    block = f"```bibtex\n{bibtex.strip()}\n```"
    if _BIBTEX_BLOCK.search(card.body):
        card.body = _BIBTEX_BLOCK.sub(lambda _: block, card.body, count=1)
    elif re.search(r"^## Citation[ \t]*$", card.body, re.M):
        card.body = re.sub(r"^## Citation[ \t]*$", lambda m: m.group(0) + "\n\n" + block, card.body, count=1, flags=re.M)
    else:
        card.body = card.body.rstrip() + f"\n\n## Citation\n\n{block}\n"
    card.meta["bibtex_source"] = source
    card.save()
