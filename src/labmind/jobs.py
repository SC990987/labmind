"""Slurm jobs other than queued training runs: data preparation, evaluation,
sweeps, analysis, ... (``labmind job submit``).

A job is rendered from a Slurm executor (:mod:`labmind.executors`), so it gets
the same environment setup and allocation as training. Submissions are
recorded in ``runs/_jobs/jobs.jsonl``, with scripts and Slurm logs next to it;
``labmind job list`` shows them with queued training runs and their states.
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any

from labmind import slurm
from labmind.executors import slurm_executor
from labmind.project import Project
from labmind.util import append_jsonl, atomic_write_text, iter_jsonl, slugify, utcnow_iso


class JobError(ValueError):
    pass


def jobs_dir(project: Project) -> Path:
    return project.runs_dir / "_jobs"


def _default_name(command: list[str]) -> str:
    words = shlex.split(command[0]) if len(command) == 1 else command
    for i, word in enumerate(words):
        if word == "-m" and i + 1 < len(words):
            return words[i + 1].rsplit(".", 1)[-1]
        if word in ("{python}", "python", "python3") or word.startswith("-") or "=" in word:
            continue
        return Path(word).stem
    return "job"


def command_text(command: list[str], python: str) -> str:
    """Shell text of a command. One argument is taken as shell text as written (pipes,
    ``&&``); several are quoted word by word. ``{python}`` is the executor's interpreter."""
    words = slurm.python_words(python)
    if len(command) == 1:
        return command[0].replace("{python}", words)
    return " ".join(words if arg == "{python}" else shlex.quote(arg) for arg in command)


def submit_job(project: Project, command: list[str], *, executor: str | None = None, name: str | None = None,
               options: dict[str, Any] | None = None, time: str | None = None, write: str | Path | None = None,
               dry_run: bool = False) -> dict[str, Any]:
    """Render a job's batch script and submit it (see the module docstring)."""
    command = [c for c in command if c != ""]
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise JobError("no command given (put it after --, e.g. labmind job submit -- {python} prepare.py)")
    ex = slurm_executor(project, executor)
    name = slugify(name or _default_name(command), 40)
    text_cmd = command_text(command, ex.interpreter)
    out_dir = jobs_dir(project)
    try:
        opts = slurm.merge_options({"job-name": name, "output": str(out_dir / f"{name}-%j.out"),
                                    "open-mode": "append"}, ex.sbatch,
                                   slurm.normalize_options(options, "--sbatch options"),
                                   {"time": time} if time else None)
        slurm.parse_time(opts.get("time"))  # a typo in the limit fails here, not in sbatch
    except slurm.SlurmError as exc:
        raise JobError(str(exc)) from exc
    script_text = slurm.render_task_script(command=text_cmd, root=project.root, name=name, options=opts,
                                           setup=ex.setup, executor=ex.name)
    if write:
        script = Path(write)
        script = script if script.is_absolute() else project.root / script
    else:
        script = out_dir / f"{utcnow_iso().replace('-', '').replace(':', '')}-{name}.sbatch"
    res: dict[str, Any] = {"name": name, "executor": ex.name, "command": text_cmd, "script": project.rel(script),
                           "options": opts, "submitted": False, "job_id": None}
    if dry_run and not write:
        res["script"] = None
        res["text"] = script_text
        return res
    atomic_write_text(script, script_text)
    os.chmod(script, 0o755)
    if dry_run:
        return res
    jid = slurm.submit(script, project.root)
    log = str(opts.get("output", "")).replace("%j", jid).replace("%x", name)
    append_jsonl(out_dir / "jobs.jsonl", {"at": utcnow_iso(), "event": "submitted", "job_id": jid, "name": name,
                                          "command": text_cmd, "script": project.rel(script),
                                          "log": project.rel(log) if log else None, "executor": ex.name})
    res.update(submitted=True, job_id=jid, log=project.rel(log) if log else None)
    return res


def list_jobs(project: Project, n: int = 20) -> dict[str, Any]:
    """Recent Slurm submissions of this project, other jobs and queued runs (with
    their automatic resubmissions), newest last, with their current states."""
    rows: list[dict[str, Any]] = []
    for rec in iter_jsonl(jobs_dir(project) / "jobs.jsonl"):
        if rec.get("event") == "submitted":
            rows.append({"at": rec.get("at"), "job_id": str(rec.get("job_id")), "kind": "job",
                         "name": rec.get("name"), "log": rec.get("log")})
    queue_dir = project.runs_dir / "_queue"
    run_ids: dict[str, str] = {}
    if queue_dir.is_dir():
        for qlog in sorted(queue_dir.glob("*.jsonl")):
            for rec in iter_jsonl(qlog):
                if rec.get("event") == "submitted" and rec.get("run_id"):
                    run_ids[rec["run_id"]] = rec.get("queue") or qlog.stem
    for run_id, queue in run_ids.items():
        run_dir = project.runs_dir / run_id
        log = project.rel(run_dir / "stdout.log")
        for rec in iter_jsonl(run_dir / "slurm" / "jobs.jsonl"):
            ev = rec.get("event")
            if ev == "submitted":
                rows.append({"at": rec.get("at"), "job_id": str(rec.get("job_id")), "kind": "run",
                             "name": f"{queue}#{rec.get('index')} {run_id}", "log": log})
            elif ev == "resubmitted" and rec.get("next_job_id"):
                rows.append({"at": rec.get("at"), "job_id": str(rec["next_job_id"]), "kind": "run",
                             "name": f"{queue} {run_id} (resubmitted)", "log": log})
    rows.sort(key=lambda r: (r.get("at") or "", r["job_id"]))
    rows = rows[-n:] if n else rows
    states = slurm.job_states([r["job_id"] for r in rows]) or {}
    for r in rows:
        r["state"] = states.get(r["job_id"])
    return {"jobs": rows, "slurm_available": slurm.available()}
