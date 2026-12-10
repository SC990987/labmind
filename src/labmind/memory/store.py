"""The memory store: project memory plus global (cross-project) memory.

Layout of a memory root (project: ``<project>/memory``; global:
``$LABMIND_HOME/memory``)::

    agenda.md                       working plan between sessions (project only)
    literature/papers/*.md          paper cards                       type: paper
    literature/techniques/*.md      techniques across papers          type: technique
    literature/queries.jsonl        literature searches already made
    experiments/*.md                hypothesis-level experiment records type: experiment
    experiments/runs.jsonl          one compact record per run (automatic)
    experiments/test_ledger.jsonl   every test-set evaluation (automatic)
    issues/*.md                     problems seen in runs, their diagnosis and fixes type: issue
    procedural/lessons/*.md         validated strategies, fixes, pitfalls type: lesson
    procedural/playbooks/*.md       step-by-step procedures            type: playbook

Project memory is where knowledge is created; a lesson or technique that has
held up is promoted to global memory, where every later project finds it.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Iterator

from labmind.memory.documents import TYPES, Document, DocumentError, check_fields, load_document, render_document
from labmind.memory.templates import BODIES
from labmind.util import atomic_write_text, slugify, today

SCOPES = ("project", "global")
NUMBERED = {"experiment": "E", "issue": "I"}  # ids E001-<slug>, I001-<slug>


class MemoryError_(RuntimeError):
    pass


def file_stem(doc_id: str) -> str:
    return doc_id.replace(":", "-").replace("/", "_")


def _defaults(doc_type: str, doc_id: str, title: str) -> dict[str, Any]:
    d = today()
    base: dict[str, Any] = {"type": doc_type, "id": doc_id, "title": title}
    if doc_type == "paper":
        base.update(authors=[], year=None, venue=None, doi=None, url=None, code=None, datasets=[], tags=[],
                    relevance="medium", status="to-read", ingested=d)
    elif doc_type == "technique":
        base.update(tags=[], sources=[], status="untested", evidence=[], updated=d)
    elif doc_type == "experiment":
        base.update(status="planned", result="pending", hypothesis="", stage=None, baseline=None, runs=[],
                    queue=None, sources=[], tags=[], date=d)
    elif doc_type == "lesson":
        base.update(kind="strategy", status="hypothesis", scope=[], evidence=[], sources=[], created=d, updated=d)
    elif doc_type == "playbook":
        base.update(status="draft", scope=[], updated=d)
    elif doc_type == "issue":
        base.update(status="open", severity="medium", phase="evidence", metric=None, evidence=[], sources=[],
                    experiments=[], tags=[], created=d, updated=d)
    elif doc_type == "agenda":
        base.update(updated=d)
    return base


class MemoryStore:
    def __init__(self, project_dir: Path | None, global_dir: Path | None = None, project_name: str | None = None):
        self.project_dir = Path(project_dir) if project_dir else None
        self.global_dir = Path(global_dir) if global_dir else None
        self.project_name = project_name

    @classmethod
    def for_project(cls, project) -> "MemoryStore":
        return cls(project.memory_dir, project.global_memory_dir, project.name)

    # ---------------------------------------------------------------- reading
    def roots(self, scope: str = "all") -> list[tuple[str, Path]]:
        out = []
        if scope in ("all", "project") and self.project_dir is not None:
            out.append(("project", self.project_dir))
        if scope in ("all", "global") and self.global_dir is not None:
            out.append(("global", self.global_dir))
        return out

    def iter_paths(self, scope: str = "all") -> Iterator[tuple[str, Path]]:
        for sc, root in self.roots(scope):
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*.md")):
                rel = path.relative_to(root)
                if any(part.startswith(".") for part in rel.parts) or path.name.lower() == "readme.md":
                    continue
                yield sc, path

    def iter_documents(self, scope: str = "all", types: Iterable[str] | None = None) -> Iterator[Document]:
        wanted = set(types) if types else None
        for sc, path in self.iter_paths(scope):
            try:
                doc = load_document(path, sc)
            except (DocumentError, OSError, UnicodeDecodeError):
                continue
            if not doc.meta.get("type"):
                continue
            if wanted and doc.type not in wanted:
                continue
            yield doc

    def get(self, doc_id: str, scope: str = "all") -> Document | None:
        """Find a document by id (project memory wins over global)."""
        for doc in self.iter_documents(scope):
            if doc.id == doc_id:
                return doc
        stem = file_stem(doc_id)
        for doc in self.iter_documents(scope):
            if doc.path.stem == stem:
                return doc
        return None

    # ---------------------------------------------------------------- writing
    def _root(self, scope: str) -> Path:
        root = self.project_dir if scope == "project" else self.global_dir
        if root is None:
            raise MemoryError_(f"no {scope} memory directory configured")
        return root

    def path_for(self, doc_type: str, doc_id: str, scope: str = "project") -> Path:
        if doc_type not in TYPES:
            raise MemoryError_(f"unknown memory type {doc_type!r}; known: {', '.join(TYPES)}")
        if doc_type == "agenda":
            return self._root(scope) / "agenda.md"
        return self._root(scope) / TYPES[doc_type]["dir"] / f"{file_stem(doc_id)}.md"

    def next_number_id(self, doc_type: str, slug: str, scope: str = "project") -> str:
        """Next ``E004-<slug>`` (experiments) or ``I002-<slug>`` (issues)."""
        prefix = NUMBERED[doc_type]
        pattern = re.compile(rf"^{prefix}(\d{{3,}})")
        folder = self._root(scope) / TYPES[doc_type]["dir"]
        nums = [0]
        if folder.is_dir():
            for p in folder.glob(f"{prefix}*.md"):
                m = pattern.match(p.stem)
                if m:
                    nums.append(int(m.group(1)))
        return f"{prefix}{max(nums) + 1:03d}-{slug}"

    def next_experiment_id(self, slug: str, scope: str = "project") -> str:
        return self.next_number_id("experiment", slug, scope)

    def new(self, doc_type: str, title: str, fields: dict[str, Any] | None = None, scope: str = "project",
            doc_id: str | None = None, body: str | None = None) -> Document:
        """Create a document from its template; refuses to overwrite."""
        fields = dict(fields or {})
        doc_id = doc_id or fields.pop("id", None)
        if doc_type == "agenda":
            doc_id = "agenda"
        elif doc_type in NUMBERED and not doc_id:
            doc_id = self.next_number_id(doc_type, slugify(title, 40), scope)
        elif doc_type == "paper" and not doc_id:
            raise MemoryError_("a paper card needs an id such as arxiv:1402.4735 (use `labmind lit get`)")
        elif not doc_id:
            doc_id = slugify(title)
        path = self.path_for(doc_type, doc_id, scope)
        if path.exists():
            raise MemoryError_(f"{path} already exists")
        if self.get(doc_id, scope) is not None:
            raise MemoryError_(f"a document with id {doc_id!r} already exists in {scope} memory")
        check_fields(doc_type, fields)
        meta = _defaults(doc_type, doc_id, title)
        meta.update(fields)
        atomic_write_text(path, render_document(meta, body if body is not None else BODIES[doc_type]))
        return load_document(path, scope)

    def update(self, doc_id: str, fields: dict[str, Any], scope: str = "all") -> Document:
        doc = self.get(doc_id, scope)
        if doc is None:
            raise MemoryError_(f"no memory document {doc_id!r}")
        for key in ("id", "type"):
            if key in fields and fields[key] != doc.meta.get(key):
                raise MemoryError_(f"'{key}' cannot be changed (references depend on it); create a new document")
        check_fields(doc.type, fields)
        doc.meta.update(fields)
        if doc.type in ("lesson", "technique", "playbook", "issue", "agenda"):
            doc.meta["updated"] = today()
        doc.save()
        return doc

    def promote(self, doc_id: str, force: bool = False) -> Path:
        """Copy a project document into global memory, recording where it came from."""
        doc = self.get(doc_id, "project")
        if doc is None:
            raise MemoryError_(f"no project memory document {doc_id!r}")
        if doc.type not in ("lesson", "technique", "paper", "playbook"):
            raise MemoryError_(f"only lessons, techniques, papers and playbooks are promoted, not {doc.type}")
        target = self.path_for(doc.type, doc.id, "global")
        if target.exists() and not force:
            raise MemoryError_(f"{target} exists in global memory; merge by hand or use --force")
        meta = dict(doc.meta)
        meta.setdefault("origin_project", self.project_name)
        meta["promoted"] = today()
        # Run ids and experiment ids are project-local; qualify them so they stay meaningful.
        for key in ("evidence", "runs"):
            if isinstance(meta.get(key), list) and self.project_name:
                meta[key] = [e if ":" in str(e) and not str(e).startswith("run:") else f"{self.project_name}:{e}"
                             for e in meta[key]]
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(target, render_document(meta, doc.body))
        return target

    def copy_into_project(self, doc_id: str) -> Path:
        """Bring a global document into this project's memory (e.g. to extend it)."""
        doc = self.get(doc_id, "global")
        if doc is None:
            raise MemoryError_(f"no global memory document {doc_id!r}")
        target = self.path_for(doc.type, doc.id, "project")
        if target.exists():
            raise MemoryError_(f"{target} already exists")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(doc.path, target)
        return target
