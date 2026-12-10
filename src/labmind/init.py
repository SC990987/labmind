"""``labmind init``: scaffold a project (manifest, task, memory, agent files).

Agent definitions and workflow skills are copied from the package templates
into ``.claude/`` and carry a generated marker; ``--upgrade-agents`` refreshes
those files (and only those) when labmind is updated. CLAUDE.md, TASK.md,
labmind.yaml and memory belong to the project and are never overwritten.
``AGENTS.md`` is linked to CLAUDE.md for harnesses that read that name.
"""

from __future__ import annotations

import os
from importlib import resources
from pathlib import Path
from typing import Any

from labmind import __version__
from labmind.util import atomic_write_text, slugify

GENERATED_MARK = "<!-- labmind:generated"
GITIGNORE_LINES = ["runs/", "data/", "literature_src/", "memory/.index/", "__pycache__/", ".venv*/"]
KEEP_DIRS = ["memory/literature/papers", "memory/literature/techniques", "memory/experiments", "memory/issues",
             "memory/procedural/lessons", "memory/procedural/playbooks", "configs", "benchmarks"]


def _template(rel: str) -> str:
    return resources.files("labmind").joinpath("templates", rel).read_text(encoding="utf-8")


def _agent_templates() -> list[tuple[str, str]]:
    """(target path, template path) for agent and skill files."""
    out = []
    base = resources.files("labmind").joinpath("templates", "claude")
    for sub in ("agents", "skills"):
        root = base.joinpath(sub)
        for item in sorted(root.iterdir(), key=lambda p: p.name):
            if sub == "agents" and item.name.endswith(".md"):
                out.append((f".claude/agents/{item.name}", f"claude/agents/{item.name}"))
            elif sub == "skills" and item.is_dir():
                out.append((f".claude/skills/{item.name}/SKILL.md", f"claude/skills/{item.name}/SKILL.md"))
    return out


def _render(text: str, values: dict[str, str]) -> str:
    for key, val in values.items():
        text = text.replace("{{" + key + "}}", val)
    return text


def init_project(root: str | Path = ".", name: str | None = None, upgrade_agents: bool = False,
                 claude: bool = True) -> dict[str, Any]:
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not name and (root / "labmind.yaml").is_file():  # an existing project keeps its name
        from labmind.config import load_yaml

        name = str((load_yaml(root / "labmind.yaml") or {}).get("name") or "") or None
    name = name or slugify(root.name)
    values = {"name": name, "version": __version__}
    created: list[str] = []
    skipped: list[str] = []
    updated: list[str] = []

    def write(rel: str, text: str, upgradable: bool = False) -> None:
        path = root / rel
        if path.exists():
            if upgradable and upgrade_agents:
                old = path.read_text(encoding="utf-8")
                if GENERATED_MARK in old:
                    if old != text:
                        atomic_write_text(path, text)
                        updated.append(rel)
                    return
            skipped.append(rel)
            return
        atomic_write_text(path, text)
        created.append(rel)

    write("labmind.yaml", _render(_template("labmind.yaml"), values))
    write("TASK.md", _render(_template("TASK.md"), values))
    write("memory/README.md", _template("memory_README.md"))
    write("queue/README.md", _template("queue_README.md"))
    for d in KEEP_DIRS:
        p = root / d
        p.mkdir(parents=True, exist_ok=True)
        if not any(p.iterdir()):
            (p / ".gitkeep").touch()
    agenda = root / "memory" / "agenda.md"
    if not agenda.exists():
        from labmind.memory.store import MemoryStore

        MemoryStore(root / "memory").new("agenda", f"{name} agenda")
        created.append("memory/agenda.md")
    if claude:
        write("CLAUDE.md", _render(_template("CLAUDE.md"), values))
        agents_md = root / "AGENTS.md"
        if not agents_md.exists() and not agents_md.is_symlink():
            try:
                os.symlink("CLAUDE.md", agents_md)
                created.append("AGENTS.md -> CLAUDE.md")
            except OSError:
                write("AGENTS.md", "See CLAUDE.md for this project's agent instructions.\n")
        for target, tpl in _agent_templates():
            write(target, _render(_template(tpl), values), upgradable=True)
    gi = root / ".gitignore"
    existing = gi.read_text(encoding="utf-8").splitlines() if gi.exists() else []
    missing = [ln for ln in GITIGNORE_LINES if ln not in existing]
    if missing:
        text = "\n".join(existing + (["", "# labmind"] if existing else ["# labmind"]) + missing) + "\n"
        atomic_write_text(gi, text)
        (updated if existing else created).append(".gitignore")
    return {"root": str(root), "name": name, "created": created, "updated": updated, "skipped": skipped}
