"""From an arXiv id to literature memory: fetch the source, index its sections
for search, and open a paper card pre-filled with metadata for the agent to
complete (claims, protocol, results, ambiguities, ideas)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from labmind.literature import arxiv
from labmind.literature.tex import extract_tables, split_sections
from labmind.memory.index import MemoryIndex
from labmind.memory.store import MemoryStore
from labmind.memory.templates import PAPER
from labmind.project import Project
from labmind.util import append_jsonl, iter_jsonl, read_json, today, utcnow_iso, write_json


def queries_path(project: Project) -> Path:
    return project.memory_dir / "literature" / "queries.jsonl"


def log_query(project: Project, kind: str, query: str, ids: list[str], **extra: Any) -> None:
    """Remember a search so later sessions do not repeat it."""
    append_jsonl(queries_path(project), {"at": utcnow_iso(), "kind": kind, "query": query, "results": ids, **extra})


def previous_queries(project: Project, n: int = 30) -> list[dict]:
    return list(iter_jsonl(queries_path(project)))[-n:]


def paper_dir(project: Project, arxiv_id: str) -> Path | None:
    base, version = arxiv.parse_id(arxiv_id)
    lit = project.literature_dir
    if not lit.is_dir():
        return None
    stem = base.replace("/", "_")
    if version:
        d = lit / f"{stem}v{version}"
        return d if d.is_dir() else None
    dirs = sorted(lit.glob(f"{stem}v*"), key=lambda p: int(p.name.rsplit("v", 1)[-1] or 0))
    return dirs[-1] if dirs else None


def _source_text(d: Path) -> tuple[str, str]:
    for name, kind in (("source.tex", "tex"), ("fulltext.txt", "text")):
        p = d / name
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace"), kind
    return "", "none"


def ingest(project: Project, arxiv_id: str, make_card: bool = True, force: bool = False) -> dict[str, Any]:
    res = arxiv.fetch_source(arxiv_id, project.literature_dir, force=force)
    meta = res["metadata"]
    d = Path(res["dir"])
    text, kind = _source_text(d)
    sections = split_sections(text) if kind == "tex" else []
    tables = extract_tables(text) if kind == "tex" else []
    write_json(d / "sections.json", [{k: s[k] for k in ("title", "level", "start_line", "end_line")} for s in sections])
    out: dict[str, Any] = {
        "id": f"arxiv:{meta['id']}", "versioned_id": meta["versioned_id"], "title": meta["title"],
        "authors": meta["authors"], "year": meta["year"], "journal_ref": meta.get("journal_ref"),
        "doi": meta.get("doi"), "dir": project.rel(d), "kind": res.get("kind"), "from_cache": res.get("from_cache"),
        "source_tex": project.rel(d / "source.tex") if (d / "source.tex").is_file() else None,
        "pdf": project.rel(res["pdf"]) if res.get("pdf") else None,
        "sections": [f"{i}. {'  ' * max(s['level'] - 1, 0)}{s['title']}" for i, s in enumerate(sections)],
        "tables": len(tables),
    }
    store = MemoryStore.for_project(project)
    card = store.get(out["id"])
    if card is None and make_card:
        paper = arxiv.Paper(**{k: meta[k] for k in ("id", "version", "title", "authors", "summary", "published",
                                                    "updated", "categories", "primary_category", "doi",
                                                    "journal_ref", "comment")})
        body = PAPER.replace(
            "## TL;DR\n",
            "## TL;DR\n\n> Abstract (verbatim): " + meta["summary"] + "\n\n",
        ).rstrip() + "\n\n```bibtex\n" + arxiv.bibtex(paper) + "\n```\n"
        card = store.new("paper", meta["title"], {
            "version": f"v{meta['version']}", "authors": meta["authors"], "year": meta["year"],
            "venue": meta.get("journal_ref"), "doi": meta.get("doi"), "url": meta["abs_url"],
            "categories": meta.get("categories"), "ingested": today(), "source_sha256": res.get("sha256"),
        }, doc_id=out["id"], body=body)
        out["card_created"] = True
    out["card"] = project.rel(card.path) if card is not None else None
    index = MemoryIndex.for_project(project)
    try:
        index.refresh(store, [project.literature_dir])
    finally:
        index.close()
    return out


def list_sections(project: Project, arxiv_id: str) -> list[dict]:
    d = _require(project, arxiv_id)
    data = read_json(d / "sections.json")
    if data is None:
        text, kind = _source_text(d)
        data = [{k: s[k] for k in ("title", "level", "start_line", "end_line")} for s in split_sections(text)] if kind == "tex" else []
    return data


def read_section(project: Project, arxiv_id: str, which: str) -> dict:
    """Section by number (from ``list_sections``) or by case-insensitive title prefix/substring."""
    d = _require(project, arxiv_id)
    text, kind = _source_text(d)
    if kind != "tex":
        return {"title": "full text", "text": text}
    sections = split_sections(text)
    if which.isdigit() and int(which) < len(sections):
        return sections[int(which)]
    low = which.lower()
    for test in (lambda t: t == low, lambda t: t.startswith(low), lambda t: low in t):
        for s in sections:
            if test(s["title"].lower()):
                return s
    raise LookupError(f"no section {which!r}; sections: {[s['title'] for s in sections]}")


def list_tables(project: Project, arxiv_id: str) -> list[dict]:
    d = _require(project, arxiv_id)
    text, kind = _source_text(d)
    return extract_tables(text) if kind == "tex" else []


def _require(project: Project, arxiv_id: str) -> Path:
    d = paper_dir(project, arxiv_id)
    if d is None:
        raise LookupError(f"{arxiv_id} has not been fetched; run `labmind lit get {arxiv_id}` first")
    return d


def paper_metadata(project: Project, arxiv_id: str) -> dict:
    d = _require(project, arxiv_id)
    return json.loads((d / "metadata.json").read_text(encoding="utf-8"))
