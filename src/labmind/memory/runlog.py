"""Experimental memory, automatic part: one compact record per run in
``memory/experiments/runs.jsonl`` (git-tracked).

Run directories hold checkpoints and are too large for git; this file keeps
the facts (config, metrics, cost, failures, code version) after ``runs/`` is
cleaned, and costs no tokens: :meth:`labmind.tracking.Run.finish` writes it.
"""

from __future__ import annotations

from pathlib import Path

from labmind.project import Project
from labmind.tracking.runs import load_run, select_runs
from labmind.util import append_jsonl, atomic_write_text, canonical_json, iter_jsonl

RUNLOG_NAME = "runs.jsonl"


def runlog_path(project: Project) -> Path:
    return project.memory_dir / "experiments" / RUNLOG_NAME


def read_runlog(project: Project) -> list[dict]:
    return list(iter_jsonl(runlog_path(project)))


def _write(project: Project, records: list[dict]) -> None:
    records.sort(key=lambda r: (r.get("created_at") or "", r.get("run_id") or ""))
    text = "".join(canonical_json(r) + "\n" for r in records)
    atomic_write_text(runlog_path(project), text)


def sync_run(project: Project, run_dir: str | Path) -> dict:
    rec = load_run(run_dir).to_record(project.primary_metric, project.primary_split, project.metric_mode,
                                      project.key_params)
    records = [r for r in read_runlog(project) if r.get("run_id") != rec["run_id"]]
    records.append(rec)
    _write(project, records)
    return rec


def sync_all(project: Project) -> int:
    """Rebuild records for every run directory present (records of deleted runs are kept)."""
    present = {}
    for run_dir in select_runs(project.runs_dir):
        rec = load_run(run_dir).to_record(project.primary_metric, project.primary_split, project.metric_mode,
                                          project.key_params)
        present[rec["run_id"]] = rec
    kept = [r for r in read_runlog(project) if r.get("run_id") not in present]
    _write(project, kept + list(present.values()))
    return len(present)


def remove_records(project: Project, run_ids, keep_in: str | Path | None = None) -> list[dict]:
    """Drop the records of ``run_ids`` (used when their run directories are archived);
    ``keep_in`` receives a copy of what was dropped."""
    ids = set(run_ids)
    records = read_runlog(project)
    removed = [r for r in records if r.get("run_id") in ids]
    if removed:
        if keep_in is not None:
            for rec in removed:
                append_jsonl(keep_in, rec)
        _write(project, [r for r in records if r.get("run_id") not in ids])
    return removed
