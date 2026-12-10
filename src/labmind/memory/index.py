"""Full-text search over memory and fetched paper sources (SQLite FTS5, BM25).

Why lexical search and not an embedding store: a project reads tens to a few
hundred papers, and what the agent looks for is usually named (a technique,
a dataset, a hyperparameter, a failure symptom). BM25 over section-sized
chunks finds those exactly, needs no model download or API key, is
deterministic, and is rebuilt from the Markdown files at any time, so the
files stay the single source of truth. The interface (``search``) is the
place to add a hybrid embedding backend if a corpus ever outgrows this.

The index lives in ``<memory>/.index/memory.sqlite`` (git-ignored) and is
refreshed incrementally: only files whose size or mtime changed are re-read.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from labmind.memory.documents import load_document, split_sections, strip_comments
from labmind.memory.store import MemoryStore

STOPWORDS = set("""a an and are as at be by can do does for from has have how i if in into is it its of on or
that the their then there these this to was we what when where which while who why will with you your
should would could about over under than via using use used""".split())

MAX_CHUNK = 6000

SCHEMA = """
CREATE TABLE IF NOT EXISTS files(
    path TEXT PRIMARY KEY, scope TEXT, type TEXT, doc_id TEXT, title TEXT, status TEXT,
    mtime REAL, size INTEGER);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
    path UNINDEXED, scope UNINDEXED, type UNINDEXED, doc_id UNINDEXED, status UNINDEXED,
    title, section, body, tags, tokenize='porter unicode61');
"""
# bm25() weights follow the column order above (unindexed columns get 0).
BM25 = "bm25(chunks, 0, 0, 0, 0, 0, 4.0, 2.0, 1.0, 2.0)"


def to_match(query: str) -> str:
    """Natural-language query -> FTS5 expression (terms OR-ed, phrases kept)."""
    phrases = re.findall(r'"([^"]+)"', query)
    rest = re.sub(r'"[^"]+"', " ", query)
    words = [w for w in re.findall(r"[A-Za-z0-9_][A-Za-z0-9_\-.]*", rest)]
    terms = []
    for w in words:
        w = w.strip(".-")
        if len(w) < 2 or w.lower() in STOPWORDS:
            continue
        terms.append(w)
    parts = [f'"{p.replace(chr(34), "")}"' for p in phrases] + [f'"{t}"' for t in dict.fromkeys(terms)]
    return " OR ".join(parts)


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHUNK:
        return [text]
    paras = re.split(r"\n\s*\n", text)
    out, cur = [], ""
    for para in paras:
        if len(cur) + len(para) > MAX_CHUNK and cur:
            out.append(cur)
            cur = ""
        cur += para + "\n\n"
        while len(cur) > MAX_CHUNK:
            out.append(cur[:MAX_CHUNK])
            cur = cur[MAX_CHUNK:]
    if cur.strip():
        out.append(cur)
    return out


class MemoryIndex:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.executescript(SCHEMA)

    @classmethod
    def for_project(cls, project) -> "MemoryIndex":
        return cls(project.memory_dir / ".index" / "memory.sqlite")

    def close(self) -> None:
        self.conn.close()

    # ---------------------------------------------------------------- building
    def _current_files(self, store: MemoryStore, literature_dirs: Iterable[Path]) -> dict[str, tuple[str, str]]:
        files: dict[str, tuple[str, str]] = {}
        for scope, path in store.iter_paths():
            files[str(path)] = (scope, "doc")
        for lit in literature_dirs:
            if lit and Path(lit).is_dir():
                for paper_dir in sorted(Path(lit).iterdir()):
                    for name in ("source.tex", "fulltext.txt"):
                        p = paper_dir / name
                        if p.is_file():
                            files[str(p)] = ("project", "fulltext")
                            break
        return files

    def refresh(self, store: MemoryStore, literature_dirs: Iterable[Path] = ()) -> dict[str, int]:
        current = self._current_files(store, literature_dirs)
        known = {row[0]: (row[1], row[2]) for row in self.conn.execute("SELECT path, mtime, size FROM files")}
        added = updated = removed = 0
        for path in set(known) - set(current):
            self._delete(path)
            removed += 1
        for path, (scope, kind) in current.items():
            st = Path(path).stat()
            if path in known and known[path] == (st.st_mtime, st.st_size):
                continue
            self._delete(path)
            if kind == "doc":
                self._index_doc(Path(path), scope, st)
            else:
                self._index_fulltext(Path(path), st)
            if path in known:
                updated += 1
            else:
                added += 1
        self.conn.commit()
        n = self.conn.execute("SELECT count(*) FROM files").fetchone()[0]
        return {"added": added, "updated": updated, "removed": removed, "files": n}

    def rebuild(self, store: MemoryStore, literature_dirs: Iterable[Path] = ()) -> dict[str, int]:
        self.conn.execute("DELETE FROM files")
        self.conn.execute("DELETE FROM chunks")
        self.conn.commit()
        return self.refresh(store, literature_dirs)

    def _delete(self, path: str) -> None:
        self.conn.execute("DELETE FROM files WHERE path = ?", (path,))
        self.conn.execute("DELETE FROM chunks WHERE path = ?", (path,))

    def _index_doc(self, path: Path, scope: str, st) -> None:
        try:
            doc = load_document(path, scope)
        except Exception:  # noqa: BLE001 - unreadable docs are reported by lint, not indexed
            return
        if not doc.meta.get("type"):
            return
        meta = doc.meta
        tags = []
        for key in ("tags", "scope", "datasets", "kind"):
            val = meta.get(key)
            if isinstance(val, list):
                tags += [str(v) for v in val]
            elif val:
                tags.append(str(val))
        self.conn.execute(
            "INSERT INTO files VALUES (?,?,?,?,?,?,?,?)",
            (str(path), scope, doc.type, doc.id, doc.title, doc.status, st.st_mtime, st.st_size),
        )
        rows = []
        front = " ".join(
            f"{k}: {v}" for k, v in meta.items()
            if k in ("hypothesis", "authors", "venue", "sources", "evidence", "baseline", "result") and v
        )
        if front:
            rows.append(("(front matter)", front))
        for heading, text in doc.sections():
            text = strip_comments(text)
            if text:
                for piece in _split_long(text):
                    rows.append((heading, piece))
        for heading, text in rows:
            self.conn.execute(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?)",
                (str(path), scope, doc.type, doc.id, doc.status, doc.title, heading, text, " ".join(tags)),
            )

    def _index_fulltext(self, path: Path, st) -> None:
        from labmind.literature.tex import split_sections as tex_sections

        paper_dir = path.parent
        meta = {}
        meta_path = paper_dir / "metadata.json"
        if meta_path.is_file():
            import json

            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
        doc_id = f"arxiv:{meta['id']}" if meta.get("id") else paper_dir.name
        title = meta.get("title") or paper_dir.name
        text = path.read_text(encoding="utf-8", errors="replace")
        sections = tex_sections(text) if path.suffix == ".tex" else [{"title": "full text", "text": text}]
        self.conn.execute(
            "INSERT INTO files VALUES (?,?,?,?,?,?,?,?)",
            (str(path), "project", "fulltext", doc_id, title, None, st.st_mtime, st.st_size),
        )
        for sec in sections:
            for piece in _split_long(sec["text"]):
                self.conn.execute(
                    "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?)",
                    (str(path), "project", "fulltext", doc_id, None, title, sec["title"], piece,
                     " ".join(meta.get("categories") or [])),
                )

    # ---------------------------------------------------------------- searching
    def search(self, query: str, types: Iterable[str] | None = None, scope: str = "all",
               status: Iterable[str] | None = None, k: int = 10, per_doc: int = 1) -> list[dict[str, Any]]:
        match = to_match(query)
        if not match:
            return []
        where = ["chunks MATCH ?"]
        params: list[Any] = [match]
        types = list(types or [])
        if types:
            where.append(f"type IN ({','.join('?' * len(types))})")
            params += types
        if scope in ("project", "global"):
            where.append("scope = ?")
            params.append(scope)
        status = list(status or [])
        if status:
            where.append(f"status IN ({','.join('?' * len(status))})")
            params += status
        sql = (f"SELECT path, scope, type, doc_id, status, title, section, "
               f"snippet(chunks, 7, '[', ']', ' … ', 14), {BM25} AS score "
               f"FROM chunks WHERE {' AND '.join(where)} ORDER BY score LIMIT ?")
        params.append(max(k * 8, 50))
        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            raise ValueError(f"search failed for {query!r}: {exc}") from exc
        out: list[dict[str, Any]] = []
        seen: dict[str, int] = {}
        for path, sc, typ, doc_id, st, title, section, snip, score in rows:
            key = f"{sc}:{doc_id}"
            if seen.get(key, 0) >= per_doc:
                continue
            seen[key] = seen.get(key, 0) + 1
            out.append({"id": doc_id, "type": typ, "scope": sc, "status": st, "title": title,
                        "section": section, "snippet": " ".join(snip.split()), "path": path,
                        "score": round(-float(score), 3)})
            if len(out) >= k:
                break
        return out


def search_project(project, query: str, **kwargs) -> list[dict[str, Any]]:
    """Refresh the project's index, then search it (project + global memory + paper sources)."""
    store = MemoryStore.for_project(project)
    index = MemoryIndex.for_project(project)
    try:
        index.refresh(store, [project.literature_dir])
        return index.search(query, **kwargs)
    finally:
        index.close()


def format_results(results: list[dict[str, Any]], root: Path | None = None) -> str:
    if not results:
        return "no matches"
    lines = []
    for r in results:
        path = r["path"]
        if root is not None:
            try:
                path = str(Path(path).relative_to(root))
            except ValueError:
                pass
        status = f"|{r['status']}" if r.get("status") else ""
        lines.append(f"[{r['type']}{status}|{r['scope']}] {r['id']} — {r['title']}")
        sec = f" §{r['section']}" if r.get("section") else ""
        lines.append(f"    {r['snippet'][:240]}")
        lines.append(f"    {path}{sec}")
    return "\n".join(lines)


def split_doc_sections(text: str) -> list[tuple[str, str]]:  # re-export for callers
    return split_sections(text)
