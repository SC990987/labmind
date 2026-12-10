"""The test-set access ledger.

An agent that iterates many experiments against a test set overfits it just
as surely as a gradient step would (the "garden of forking paths"). Model
selection therefore happens on validation data only, and every look at test
data is appended here, with the run and the reason, in a git-tracked file:
``memory/experiments/test_ledger.jsonl``. Reports print the count, so a
claim built on the 40th test evaluation is visibly different from one built
on a single pre-registered evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from labmind.project import Project
from labmind.util import append_jsonl, iter_jsonl, utcnow_iso

LEDGER_NAME = "test_ledger.jsonl"


def ledger_path(project: Project) -> Path:
    return project.memory_dir / "experiments" / LEDGER_NAME


def record_access(project: Project, run_id: str, split: str = "test", reason: str = "",
                  metrics: dict[str, Any] | None = None, checkpoint: str | None = None) -> int:
    """Append one access; returns the number of accesses for this split so far."""
    entry = {
        "at": utcnow_iso(),
        "run_id": run_id,
        "split": split,
        "checkpoint": checkpoint,
        "reason": reason,
        "metrics": metrics or {},
    }
    append_jsonl(ledger_path(project), entry)
    return sum(1 for e in iter_jsonl(ledger_path(project)) if e.get("split") == split)


def read_ledger(project: Project) -> list[dict]:
    return list(iter_jsonl(ledger_path(project)))


def count_accesses(project: Project, run_id: str | None = None, split: str = "test") -> int:
    return sum(
        1 for e in read_ledger(project)
        if e.get("split") == split and (run_id is None or e.get("run_id") == run_id)
    )
