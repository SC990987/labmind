"""Memory lint: keeps the three memories consistent and honest.

The rules encode the evidence discipline the agent works under: a lesson
cannot be ``validated`` on one run, a completed experiment needs a verdict
and runs, references must resolve, and a paper marked ``read`` must record
its protocol, results and ambiguities.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from labmind.memory.documents import TYPES, DocumentError, load_document, strip_comments
from labmind.memory.runlog import read_runlog
from labmind.memory.store import MemoryStore

_EXP_REF = re.compile(r"^(?:[\w.-]+:)?E\d{3,}")
_ISSUE_REF = re.compile(r"^I\d{3,}-")
PAPER_SECTIONS_WHEN_READ = ("Claims", "Training protocol", "Published results", "Ambiguities")


@dataclass
class Issue:
    level: str  # error | warning
    path: str
    message: str

    def to_dict(self) -> dict:
        return {"level": self.level, "path": self.path, "message": self.message}


def lint(store: MemoryStore, project=None) -> list[Issue]:
    issues: list[Issue] = []
    docs = []
    for scope, path in store.iter_paths():
        try:
            doc = load_document(path, scope)
        except (DocumentError, UnicodeDecodeError) as exc:
            issues.append(Issue("error", str(path), str(exc)))
            continue
        if not doc.meta.get("type"):
            rel = path.parent.name
            if rel in ("papers", "techniques", "lessons", "playbooks", "experiments", "issues"):
                issues.append(Issue("warning", str(path), "no front matter 'type' (file is invisible to search)"))
            continue
        docs.append(doc)

    ids: dict[tuple[str, str], Path] = {}
    for doc in docs:
        key = (doc.scope, doc.id)
        if key in ids:
            issues.append(Issue("error", str(doc.path), f"duplicate id {doc.id!r} (also {ids[key]})"))
        ids[key] = doc.path
    all_ids = {doc.id for doc in docs}
    run_ids = {r.get("run_id") for r in read_runlog(project)} if project is not None else set()
    if project is not None and project.runs_dir.is_dir():
        for exp_dir in project.runs_dir.iterdir():
            if exp_dir.is_dir() and not exp_dir.name.startswith(("_", ".")):
                run_ids.update(f"{exp_dir.name}/{d.name}" for d in exp_dir.iterdir() if d.is_dir())

    for doc in docs:
        p = str(doc.path)
        spec = TYPES.get(doc.type)
        if spec is None:
            issues.append(Issue("warning", p, f"unknown type {doc.type!r}"))
            continue
        for field in spec["required"]:
            if field not in doc.meta:
                issues.append(Issue("error", p, f"missing required field '{field}'"))
        for field, allowed in spec["enums"].items():
            val = doc.meta.get(field)
            if val is not None and val not in allowed:
                issues.append(Issue("error", p, f"{field}={val!r} not in {allowed}"))

        def check_refs(field: str) -> None:
            for ref in doc.meta.get(field) or []:
                ref = str(ref)
                if ref.startswith("run:"):
                    rid = ref[4:]
                    if project is not None and doc.scope == "project" and rid not in run_ids:
                        issues.append(Issue("error", p, f"{field}: unknown run {rid!r}"))
                elif _EXP_REF.match(ref) and ":" not in ref and doc.scope == "project" and ref not in all_ids:
                    issues.append(Issue("error", p, f"{field}: unknown experiment {ref!r}"))
                elif _ISSUE_REF.match(ref) and doc.scope == "project" and ref not in all_ids:
                    issues.append(Issue("error", p, f"{field}: unknown issue {ref!r}"))
                elif ref.startswith("arxiv:") and ref not in all_ids and field == "evidence":
                    issues.append(Issue("warning", p, f"{field}: {ref} has no paper card"))

        if doc.type == "lesson":
            check_refs("evidence")
            n_ev = len(doc.meta.get("evidence") or [])
            status = doc.meta.get("status")
            if status == "supported" and n_ev < 1:
                issues.append(Issue("error", p, "status 'supported' needs at least one evidence item"))
            if status == "validated" and n_ev < 2:
                issues.append(Issue("error", p, "status 'validated' needs at least two independent evidence items"))
            if status == "deprecated" and not doc.meta.get("deprecated_reason"):
                issues.append(Issue("warning", p, "deprecated lesson without 'deprecated_reason'"))
        elif doc.type == "experiment":
            for rid in doc.meta.get("runs") or []:
                if project is not None and doc.scope == "project" and str(rid) not in run_ids:
                    issues.append(Issue("error", p, f"runs: unknown run {rid!r}"))
            base = doc.meta.get("baseline")
            if base and doc.scope == "project" and str(base) not in all_ids and str(base) not in run_ids:
                issues.append(Issue("warning", p, f"baseline {base!r} is neither an experiment nor a run"))
            if doc.meta.get("status") == "completed":
                if doc.meta.get("result") in (None, "pending"):
                    issues.append(Issue("error", p, "completed experiment needs a result"))
                if not doc.meta.get("runs"):
                    issues.append(Issue("error", p, "completed experiment lists no runs"))
            if doc.meta.get("status") == "queued" and not doc.meta.get("queue"):
                issues.append(Issue("warning", p, "queued experiment without 'queue' file"))
            if not str(doc.meta.get("hypothesis") or "").strip():
                issues.append(Issue("warning", p, "empty hypothesis"))
            check_refs("sources")
        elif doc.type == "issue":
            check_refs("evidence")
            for ref in doc.meta.get("experiments") or []:
                if doc.scope == "project" and str(ref) not in all_ids:
                    issues.append(Issue("error", p, f"experiments: unknown experiment {ref!r}"))
            status = doc.meta.get("status")
            if status in ("mitigated", "resolved") and not doc.meta.get("experiments"):
                issues.append(Issue("error", p, f"status '{status}' needs the experiment(s) that showed it "
                                                "in 'experiments'"))
            if status == "wontfix" and not doc.meta.get("reason"):
                issues.append(Issue("warning", p, "wontfix issue without 'reason'"))
            if status in ("open", "investigating") and not doc.meta.get("evidence"):
                issues.append(Issue("warning", p, "issue without evidence (runs or experiments where it shows)"))
            phase = doc.meta.get("phase")
            if phase in ("testing", "selection", "final", "done") and not doc.meta.get("experiments"):
                issues.append(Issue("error", p, f"phase '{phase}' needs the fix experiments in 'experiments'"))
            if phase in ("final", "done") and doc.scope == "project":
                stages = [(store.get(str(e), "project") or None) for e in doc.meta.get("experiments") or []]
                if not any(e is not None and e.meta.get("stage") == "final" for e in stages):
                    issues.append(Issue("warning", p, f"phase '{phase}' but none of its experiments has stage: final"))
            if phase == "done" and status in ("open", "investigating"):
                issues.append(Issue("warning", p, "phase 'done' but status is still "
                                                  f"'{status}': set resolved, mitigated or wontfix"))
            if phase and project is not None and doc.scope == "project":
                from labmind.memory.store import file_stem

                if not (project.reports_dir / file_stem(doc.id) / "README.md").is_file():
                    issues.append(Issue("warning", p, f"no report yet: labmind writeup {doc.id}"))
        elif doc.type == "technique":
            check_refs("evidence")
        elif doc.type == "paper":
            if doc.meta.get("status") in ("read", "reproduced"):
                for name in PAPER_SECTIONS_WHEN_READ:
                    text = doc.section(name)
                    if text is None or not strip_comments(text):
                        issues.append(Issue("warning", p, f"paper marked {doc.meta['status']} but section '{name}' is empty"))
    return issues


def format_issues(issues: list[Issue], root: Path | None = None) -> str:
    if not issues:
        return "memory lint: no issues"
    lines = []
    for it in sorted(issues, key=lambda i: (i.level != "error", i.path)):
        path = it.path
        if root is not None:
            try:
                path = str(Path(path).relative_to(root))
            except ValueError:
                pass
        lines.append(f"{it.level:7s} {path}: {it.message}")
    n_err = sum(1 for i in issues if i.level == "error")
    lines.append(f"{n_err} errors, {len(issues) - n_err} warnings")
    return "\n".join(lines)
