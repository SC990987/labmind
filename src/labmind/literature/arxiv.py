"""arXiv: search, metadata and e-print (LaTeX source) retrieval.

Uses the public Atom API (export.arxiv.org) at no more than one request per
three seconds, as arXiv asks. Sources are preferred over PDFs: equations,
tables and hyperparameters survive intact in LaTeX and are mangled by PDF
text extraction.
"""

from __future__ import annotations

import gzip
import io
import re
import tarfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from labmind.literature import http
from labmind.literature.tex import find_main, flatten
from labmind.util import read_json, sha256_bytes, utcnow_iso, write_json

API_URL = "https://export.arxiv.org/api/query"
EPRINT_URL = "https://arxiv.org/e-print/{id}"
ABS_URL = "https://arxiv.org/abs/{id}"
MIN_INTERVAL = 3.0
MAX_EPRINT_BYTES = 200 * 1024 * 1024
MAX_UNPACKED_BYTES = 600 * 1024 * 1024
NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom",
      "opensearch": "http://a9.com/-/spec/opensearch/1.1/"}

_NEW_ID = re.compile(r"^(\d{4}\.\d{4,5})(v\d+)?$")
_OLD_ID = re.compile(r"^([a-z][a-z\-]*(?:\.[A-Za-z]{2})?/\d{7})(v\d+)?$")
_FIELD_PREFIX = re.compile(r"\b(ti|au|abs|co|jr|cat|rn|id|all):", re.I)


class ArxivError(RuntimeError):
    pass


def parse_id(text: str) -> tuple[str, int | None]:
    """``'1402.4735v2'``, ``'arXiv:1402.4735'`` or an abs/pdf URL -> ``('1402.4735', 2 | None)``."""
    t = text.strip()
    t = re.sub(r"^(?:https?://)?(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|e-print)/", "", t, flags=re.I)
    t = re.sub(r"^arxiv:", "", t, flags=re.I)
    t = t.removesuffix(".pdf")
    for pat in (_NEW_ID, _OLD_ID):
        m = pat.match(t)
        if m:
            return m.group(1), int(m.group(2)[1:]) if m.group(2) else None
    raise ArxivError(f"not an arXiv identifier: {text!r}")


def dir_name(base_id: str, version: int) -> str:
    return f"{base_id.replace('/', '_')}v{version}"


@dataclass
class Paper:
    id: str
    version: int | None
    title: str
    authors: list[str]
    summary: str
    published: str
    updated: str
    categories: list[str] = field(default_factory=list)
    primary_category: str | None = None
    doi: str | None = None
    journal_ref: str | None = None
    comment: str | None = None

    @property
    def versioned_id(self) -> str:
        return f"{self.id}v{self.version}" if self.version else self.id

    @property
    def year(self) -> int | None:
        return int(self.published[:4]) if self.published[:4].isdigit() else None

    @property
    def abs_url(self) -> str:
        return ABS_URL.format(id=self.versioned_id)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(versioned_id=self.versioned_id, year=self.year, abs_url=self.abs_url)
        return d


def _text(el: ET.Element | None) -> str:
    return " ".join((el.text or "").split()) if el is not None else ""


def _parse_feed(xml_bytes: bytes) -> tuple[list[Paper], int | None]:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ArxivError(f"could not parse arXiv response: {exc}") from exc
    total_el = root.find("opensearch:totalResults", NS)
    total = int(total_el.text) if total_el is not None and (total_el.text or "").isdigit() else None
    papers = []
    for entry in root.findall("atom:entry", NS):
        raw_id = _text(entry.find("atom:id", NS))
        if "/api/errors" in raw_id:
            raise ArxivError(_text(entry.find("atom:summary", NS)) or "arXiv API error")
        tail = raw_id.rsplit("/abs/", 1)[-1]
        try:
            base, version = parse_id(tail)
        except ArxivError:
            continue
        doi_el = entry.find("arxiv:doi", NS)
        jr_el = entry.find("arxiv:journal_ref", NS)
        cm_el = entry.find("arxiv:comment", NS)
        prim = entry.find("arxiv:primary_category", NS)
        papers.append(Paper(
            id=base,
            version=version,
            title=_text(entry.find("atom:title", NS)),
            authors=[_text(a.find("atom:name", NS)) for a in entry.findall("atom:author", NS)],
            summary=_text(entry.find("atom:summary", NS)),
            published=_text(entry.find("atom:published", NS)),
            updated=_text(entry.find("atom:updated", NS)),
            categories=[c.get("term") for c in entry.findall("atom:category", NS) if c.get("term")],
            primary_category=prim.get("term") if prim is not None else None,
            doi=_text(doi_el) or None,
            journal_ref=_text(jr_el) or None,
            comment=_text(cm_el) or None,
        ))
    return papers, total


def build_query(query: str, categories: list[str] | None = None) -> str:
    """Plain keywords -> ``all:`` terms joined by AND; arXiv field syntax passes through."""
    q = query.strip()
    if not (_FIELD_PREFIX.search(q) or re.search(r"\b(AND|OR|ANDNOT)\b", q)):
        phrases = re.findall(r'"([^"]+)"', q)
        rest = re.sub(r'"[^"]+"', " ", q)
        terms = [f'all:"{p}"' for p in phrases] + [f"all:{w}" for w in re.findall(r"[\w\-.+]+", rest)]
        q = " AND ".join(terms)
    if categories:
        cats = " OR ".join(f"cat:{c}" for c in categories)
        q = f"({q}) AND ({cats})"
    return q


def search(query: str, max_results: int = 10, start: int = 0, sort_by: str = "relevance",
           categories: list[str] | None = None) -> dict[str, Any]:
    """Search arXiv. ``sort_by``: relevance | submittedDate | lastUpdatedDate."""
    sort_map = {"relevance": "relevance", "submitted": "submittedDate", "submittedDate": "submittedDate",
                "updated": "lastUpdatedDate", "lastUpdatedDate": "lastUpdatedDate"}
    q = build_query(query, categories)
    body, info = http.get(API_URL, {"search_query": q, "start": start, "max_results": max(1, min(max_results, 100)),
                                    "sortBy": sort_map.get(sort_by, "relevance"), "sortOrder": "descending"},
                          min_interval=MIN_INTERVAL, max_bytes=20 * 1024 * 1024)
    papers, total = _parse_feed(body)
    return {"query": query, "search_query": q, "total": total, "papers": papers, "request_url": info["url"]}


def metadata(arxiv_id: str) -> Paper:
    """Metadata of one paper; an unversioned id resolves to the current version."""
    base, version = parse_id(arxiv_id)
    wanted = f"{base}v{version}" if version else base
    body, _ = http.get(API_URL, {"id_list": wanted, "max_results": 1}, min_interval=MIN_INTERVAL)
    papers, _ = _parse_feed(body)
    if not papers:
        raise ArxivError(f"arXiv has no paper {wanted}")
    paper = papers[0]
    if version:
        paper.version = version
    return paper


def _safe_extract(tar: tarfile.TarFile, dest: Path) -> list[str]:
    dest = dest.resolve()
    names = []
    total = 0
    for member in tar.getmembers():
        target = (dest / member.name).resolve()
        if not str(target).startswith(str(dest) + "/") or member.issym() or member.islnk() or member.isdev():
            continue
        if member.isfile():
            total += member.size
            if total > MAX_UNPACKED_BYTES:
                raise ArxivError("e-print archive unpacks to more than the size cap")
            names.append(member.name)
    members = [m for m in tar.getmembers() if m.name in set(names) or m.isdir()]
    members = [m for m in members if str((dest / m.name).resolve()).startswith(str(dest))]
    if hasattr(tarfile, "data_filter"):
        tar.extractall(dest, members=members, filter="data")
    else:  # pragma: no cover - old Pythons without extraction filters
        tar.extractall(dest, members=members)
    return names


def fetch_source(arxiv_id: str, dest_root: str | Path, force: bool = False) -> dict[str, Any]:
    """Download and unpack a paper's e-print into ``dest_root/<id>v<N>/``.

    Writes ``source/`` (the files as served, extracted safely), ``source.tex``
    (main file with ``\\input`` inlined and comments stripped),
    ``metadata.json`` and ``retrieval.json`` (URL, time, sha256). When arXiv
    only has a PDF, saves ``<id>.pdf`` and, if ``pdftotext`` is installed,
    ``fulltext.txt``. Cached: a second call returns the stored result.
    """
    paper = metadata(arxiv_id)
    out = Path(dest_root) / dir_name(paper.id, paper.version or 1)
    retrieval_path = out / "retrieval.json"
    if retrieval_path.is_file() and not force:
        cached = read_json(retrieval_path, {})
        cached["from_cache"] = True
        cached["metadata"] = paper.to_dict()
        return cached
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metadata.json", paper.to_dict())
    url = EPRINT_URL.format(id=paper.versioned_id)
    raw, info = http.get(url, min_interval=MIN_INTERVAL, max_bytes=MAX_EPRINT_BYTES, timeout=120)
    result: dict[str, Any] = {"id": paper.id, "version": paper.version, "url": url, "retrieved_at": utcnow_iso(),
                              "sha256": sha256_bytes(raw), "bytes": len(raw), "dir": str(out)}
    data = raw
    if raw[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(raw)
        except OSError:
            data = raw
    kind = "unknown"
    if data[:5] == b"%PDF-":
        pdf = out / f"{dir_name(paper.id, paper.version or 1)}.pdf"
        pdf.write_bytes(data)
        result.update(kind="pdf", pdf=str(pdf))
        txt = _pdftotext(pdf, out / "fulltext.txt")
        if txt:
            result["fulltext"] = str(txt)
        kind = "pdf"
    else:
        src = out / "source"
        src.mkdir(exist_ok=True)
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
                result["files"] = _safe_extract(tar, src)
            kind = "tex"
        except tarfile.ReadError:
            (src / "main.tex").write_bytes(data)
            result["files"] = ["main.tex"]
            kind = "tex"
        main = find_main(src)
        if main is not None:
            text = flatten(main)
            (out / "source.tex").write_text(text, encoding="utf-8")
            result.update(main_tex=str(main.relative_to(src)), source_tex=str(out / "source.tex"))
        else:
            pdfs = sorted(src.glob("*.pdf"))
            result["note"] = "no main .tex file found in the e-print" + (f"; it contains {len(pdfs)} PDFs" if pdfs else "")
    result["kind"] = kind
    write_json(retrieval_path, result)
    result["from_cache"] = False
    result["metadata"] = paper.to_dict()
    return result


def _pdftotext(pdf: Path, out: Path) -> Path | None:
    import shutil
    import subprocess

    exe = shutil.which("pdftotext")
    if not exe:
        return None
    try:
        subprocess.run([exe, "-layout", str(pdf), str(out)], check=True, capture_output=True, timeout=120)
        return out
    except (subprocess.SubprocessError, OSError):
        return None


def bibtex(paper: Paper) -> str:
    first = paper.authors[0].split()[-1] if paper.authors else "anon"
    word = re.sub(r"[^A-Za-z]", "", (paper.title.split() or ["x"])[0])
    key = f"{re.sub(r'[^A-Za-z]', '', first)}{paper.year or ''}{word[:1].upper()}{word[1:].lower()}"
    lines = [f"@article{{{key},",
             f"  title = {{{paper.title}}},",
             f"  author = {{{' and '.join(paper.authors)}}},",
             f"  year = {{{paper.year}}},",
             f"  eprint = {{{paper.id}}},",
             "  archivePrefix = {arXiv},"]
    if paper.primary_category:
        lines.append(f"  primaryClass = {{{paper.primary_category}}},")
    if paper.journal_ref:
        lines.append(f"  journal = {{{paper.journal_ref}}},")
    if paper.doi:
        lines.append(f"  doi = {{{paper.doi}}},")
    lines[-1] = lines[-1].rstrip(",")
    lines.append("}")
    return "\n".join(lines)
