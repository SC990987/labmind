"""Memory documents: Markdown with YAML front matter.

Every memory entry is a human-readable file that the agent edits with its
normal file tools and that git versions. The front matter carries the
structured fields (type, id, status, links); the body carries the prose,
organised under ``##`` headings that the search index treats as chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from labmind.config import dump_yaml, loads_yaml

_FRONT = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.S)
_HEADING = re.compile(r"^(#{1,4})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.M)

# The fix workflow for an issue (the fix-issue skill): one step per phase, each ending with an update
# to the user. ``labmind status`` and the issue's report show where each issue stands.
ISSUE_PHASES: dict[str, str] = {
    "evidence": "problem and evidence",
    "literature": "fixes from the literature",
    "testing": "fix experiments",
    "selection": "best fix and memory update",
    "final": "final model",
    "done": "final report",
}
EXPERIMENT_STAGES = ["screening", "confirmation", "final"]

# Directory (relative to a memory root), required fields and allowed values per type.
TYPES: dict[str, dict[str, Any]] = {
    "paper": {
        "dir": "literature/papers",
        "required": ["id", "title", "authors", "year", "status"],
        "enums": {"status": ["to-read", "skimmed", "read", "reproduced"],
                  "relevance": ["high", "medium", "low"]},
    },
    "technique": {
        "dir": "literature/techniques",
        "required": ["id", "title", "status"],
        "enums": {"status": ["untested", "testing", "helps", "no-effect", "hurts"]},
    },
    "experiment": {
        "dir": "experiments",
        "required": ["id", "title", "status", "result", "hypothesis"],
        "enums": {"status": ["planned", "queued", "running", "completed", "failed", "abandoned"],
                  "result": ["pending", "supported", "refuted", "inconclusive"],
                  "stage": EXPERIMENT_STAGES},
    },
    "lesson": {
        "dir": "procedural/lessons",
        "required": ["id", "title", "kind", "status", "scope", "evidence"],
        "enums": {"kind": ["strategy", "troubleshooting", "implementation", "pitfall"],
                  "status": ["hypothesis", "supported", "validated", "deprecated"]},
    },
    "playbook": {
        "dir": "procedural/playbooks",
        "required": ["id", "title", "status"],
        "enums": {"status": ["draft", "active", "deprecated"]},
    },
    "issue": {
        "dir": "issues",
        "required": ["id", "title", "status"],
        "enums": {"status": ["open", "investigating", "mitigated", "resolved", "wontfix"],
                  "severity": ["high", "medium", "low"],
                  "phase": list(ISSUE_PHASES),
                  "metric_mode": ["max", "min"]},
    },
    "agenda": {"dir": ".", "required": ["id"], "enums": {}},
}


def check_fields(doc_type: str, fields: dict[str, Any]) -> None:
    """Refuse values outside a field's allowed set (the same rules lint applies)."""
    spec = TYPES.get(doc_type)
    if spec is None:
        raise DocumentError(f"unknown memory type {doc_type!r}; types: {', '.join(TYPES)}")
    for key, allowed in spec["enums"].items():
        if key in fields and fields[key] is not None and fields[key] not in allowed:
            raise DocumentError(f"{doc_type} {key}={fields[key]!r} is not allowed; use one of: {', '.join(allowed)}")


class DocumentError(ValueError):
    pass


def parse_document(text: str) -> tuple[dict, str]:
    """Split text into (front matter dict, body). No front matter -> ({}, text)."""
    m = _FRONT.match(text)
    if not m:
        return {}, text
    try:
        meta = loads_yaml(m.group(1)) or {}
    except yaml.YAMLError as exc:
        raise DocumentError(f"invalid YAML front matter: {exc}") from exc
    if not isinstance(meta, dict):
        raise DocumentError("front matter must be a mapping")
    return meta, text[m.end():]


def render_document(meta: dict, body: str) -> str:
    return "---\n" + dump_yaml(meta).rstrip("\n") + "\n---\n\n" + body.lstrip("\n")


def split_sections(body: str) -> list[tuple[str, str]]:
    """``[(heading, text), ...]``; text before the first heading has heading ''."""
    out: list[tuple[str, str]] = []
    matches = list(_HEADING.finditer(body))
    if not matches:
        return [("", body.strip())] if body.strip() else []
    if body[: matches[0].start()].strip():
        out.append(("", body[: matches[0].start()].strip()))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        out.append((m.group(2).strip(), body[m.end():end].strip()))
    return out


_COMMENT = re.compile(r"<!--.*?-->", re.S)


def strip_comments(text: str) -> str:
    """Remove the ``<!-- guidance -->`` comments templates carry."""
    return _COMMENT.sub("", text).strip()


@dataclass
class Document:
    path: Path
    meta: dict
    body: str
    scope: str = "project"

    @property
    def id(self) -> str:
        return str(self.meta.get("id") or self.path.stem)

    @property
    def type(self) -> str:
        return str(self.meta.get("type") or "note")

    @property
    def title(self) -> str:
        return str(self.meta.get("title") or self.id)

    @property
    def status(self) -> str | None:
        val = self.meta.get("status")
        return str(val) if val is not None else None

    def sections(self) -> list[tuple[str, str]]:
        return split_sections(self.body)

    def section(self, name: str) -> str | None:
        low = name.lower()
        for heading, text in self.sections():
            if heading.lower() == low or heading.lower().startswith(low):
                return text
        return None

    def render(self) -> str:
        return render_document(self.meta, self.body)

    def save(self) -> None:
        from labmind.util import atomic_write_text

        atomic_write_text(self.path, self.render())


def load_document(path: str | Path, scope: str = "project") -> Document:
    path = Path(path)
    meta, body = parse_document(path.read_text(encoding="utf-8"))
    return Document(path=path, meta=meta, body=body, scope=scope)
