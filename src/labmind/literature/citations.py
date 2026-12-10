"""Citation graph: who cites a paper (follow-ups that may have improved on it)
and what it cites (its foundations).

Two sources with one output format:

* Semantic Scholar (default): all fields, including ML venues. An API key is
  optional (``S2_API_KEY`` raises the rate limit).
* INSPIRE-HEP: high-energy physics, with complete coverage of that field.

Forward citations are the fastest route to "has anyone beaten this result":
filter the citing papers by keywords (``query``) and sort by citations or year.
"""

from __future__ import annotations

import os
import re
from typing import Any

from labmind.literature import http
from labmind.literature.arxiv import parse_id

S2_URL = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "title,year,venue,citationCount,externalIds,abstract,url"
INSPIRE_URL = "https://inspirehep.net/api/literature"
INSPIRE_FIELDS = "titles,arxiv_eprints,abstracts,citation_count,earliest_date,dois,publication_info"


def _s2_id(ref: str) -> str:
    if ref.lower().startswith(("doi:", "corpusid:")):
        return ref
    try:
        base, _ = parse_id(ref)
        return f"arXiv:{base}"
    except Exception:  # noqa: BLE001 - fall back to the raw identifier
        return ref


def _s2_headers() -> dict[str, str]:
    key = os.environ.get("S2_API_KEY")
    return {"x-api-key": key} if key else {}


def _s2_norm(p: dict[str, Any]) -> dict[str, Any]:
    ext = p.get("externalIds") or {}
    return {"title": " ".join((p.get("title") or "").split()) or None, "year": p.get("year"),
            "venue": p.get("venue") or None,
            "citations": p.get("citationCount"), "arxiv": ext.get("ArXiv"), "doi": ext.get("DOI"),
            "abstract": p.get("abstract"), "url": p.get("url"), "source": "semantic_scholar"}


def _s2_list(ref: str, edge: str, limit: int) -> list[dict[str, Any]]:
    pid = _s2_id(ref)
    key = "citingPaper" if edge == "citations" else "citedPaper"
    out: list[dict[str, Any]] = []
    offset = 0
    while len(out) < limit:
        page = min(1000, limit - len(out))
        data = http.get_json(f"{S2_URL}/paper/{pid}/{edge}", {"fields": S2_FIELDS, "limit": page, "offset": offset},
                             headers=_s2_headers(), min_interval=1.1, retry_delays=(2.0, 5.0, 15.0, 30.0))
        items = data.get("data") or []
        out += [_s2_norm(item[key]) for item in items if item.get(key) and item[key].get("title")]
        if "next" not in data or not items:
            break
        offset = data["next"]
    return out


def _inspire_norm(md: dict[str, Any]) -> dict[str, Any]:
    titles = md.get("titles") or [{}]
    arx = (md.get("arxiv_eprints") or [{}])[0].get("value")
    abstract = (md.get("abstracts") or [{}])[0].get("value")
    pub = (md.get("publication_info") or [{}])[0]
    date = md.get("earliest_date") or ""
    return {"title": " ".join((titles[0].get("title") or "").split()) or None, "year": int(date[:4]) if date[:4].isdigit() else None,
            "venue": pub.get("journal_title"), "citations": md.get("citation_count"), "arxiv": arx,
            "doi": (md.get("dois") or [{}])[0].get("value"), "abstract": abstract,
            "url": f"https://arxiv.org/abs/{arx}" if arx else None, "source": "inspire"}


def _inspire_query(q: str, limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    page = 1
    while len(out) < limit:
        size = min(250, limit - len(out))
        data = http.get_json(INSPIRE_URL, {"q": q, "size": size, "page": page, "fields": INSPIRE_FIELDS,
                                           "sort": "mostcited"}, min_interval=0.4)
        hits = (data.get("hits") or {}).get("hits") or []
        out += [_inspire_norm(h.get("metadata") or {}) for h in hits]
        total = (data.get("hits") or {}).get("total", 0)
        if not hits or len(out) >= total:
            break
        page += 1
    return out


def _filter_sort(items: list[dict[str, Any]], query: str | None, sort: str, n: int) -> list[dict[str, Any]]:
    """Keep papers matching any query word (title/abstract); rank by matches, then ``sort``."""
    def key_sort(p: dict[str, Any]) -> float:
        return float((p.get("year") if sort == "year" else p.get("citations")) or 0)

    if query:
        words = [w.lower() for w in re.findall(r"[\w\-]+", query) if len(w) > 1]

        def hits(p: dict[str, Any]) -> int:
            text = f"{p.get('title') or ''} {p.get('abstract') or ''}".lower()
            return sum(1 for w in words if w in text)

        items = [p for p in items if hits(p) > 0]
        items.sort(key=lambda p: (hits(p), key_sort(p)), reverse=True)
    else:
        items = sorted(items, key=key_sort, reverse=True)
    return items[:n]


def citations(ref: str, source: str = "s2", query: str | None = None, n: int = 20, sort: str = "citations",
              fetch: int = 1000) -> dict[str, Any]:
    """Papers citing ``ref`` (arXiv id or DOI), optionally filtered by keywords."""
    if source == "inspire":
        base, _ = parse_id(ref)
        items = _inspire_query(f"refersto:arxiv:{base}", fetch)
    else:
        items = _s2_list(ref, "citations", fetch)
    total = len(items)
    return {"ref": ref, "source": source, "query": query, "fetched": total,
            "papers": _filter_sort(items, query, sort, n)}


def references(ref: str, source: str = "s2", query: str | None = None, n: int = 50,
               sort: str = "citations") -> dict[str, Any]:
    """Papers that ``ref`` cites."""
    if source == "inspire":
        base, _ = parse_id(ref)
        items = _inspire_query(f"citedby:arxiv:{base}", 1000)
    else:
        items = _s2_list(ref, "references", 1000)
    return {"ref": ref, "source": source, "query": query, "fetched": len(items),
            "papers": _filter_sort(items, query, sort, n)}
