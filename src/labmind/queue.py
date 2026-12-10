"""Experiment queues: the hand-off from agent to human.

The agent writes ``queue/<name>.yaml``; the human runs ``labmind queue run
queue/<name>.yaml`` whenever the machine is free (overnight, no agent, no
tokens). Run ids are functions of config and seed, so the queue is
idempotent: completed runs are skipped, an interrupted run resumes from its
checkpoint, and Ctrl-C followed by the same command picks up where it
stopped::

    name: q002-reproduce-dn
    description: Reproduce Baldi et al. 2014 DN on all features
    created_by: agent
    estimated_hours: 5
    runs:
      - config: configs/baldi2014/dn_all.yaml
        seeds: [1, 2, 3]
        overrides: []          # dotted overrides, as on the command line
        note: faithful paper protocol
        record: E001-reproduce-dn  # the experiment record this entry tests (optional)

Each job is launched with the project's ``train_command`` (labmind.yaml).

Where jobs run is the queue's executor (:mod:`labmind.executors`): locally,
one after another, or on a Slurm cluster, one batch job per run, submitted
at once. A queue may name its executor and add sbatch options::

    executor: cluster
    resources: {time: "12:00:00", gres: "gpu:1"}   # merged over the executor's sbatch
    runs:
      - config: configs/big.yaml
        seeds: [1, 2, 3]
        resources: {mem: 64G}                     # per entry

``labmind queue reset`` archives a queue's run directories so it can start
from scratch.
"""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from labmind import slurm
from labmind.config import load_config, load_yaml
from labmind.executors import Executor, resolve_executor
from labmind.project import Project
from labmind.tracking.run import run_location
from labmind.tracking.runs import load_run
from labmind.util import append_jsonl, atomic_write_text, fmt_duration, iter_jsonl, read_json, table, utcnow_iso


class QueueError(ValueError):
    pass


@dataclass
class Job:
    index: int
    config: str
    seed: int
    overrides: list[str] = field(default_factory=list)
    note: str = ""
    record: str = ""  # memory experiment id the entry tests (reports group runs by it)
    run_id: str = ""
    run_dir: Path | None = None
    resources: dict[str, Any] = field(default_factory=dict)  # sbatch options for this job

    def state(self) -> str:
        if self.run_dir is None or not (self.run_dir / "status.json").is_file():
            return "pending"
        return load_run(self.run_dir, with_metrics=False).state


def load_queue(project: Project, path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = project.root / path
    data = load_yaml(path) or {}
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list) or not data["runs"]:
        raise QueueError(f"{path}: a queue needs a non-empty 'runs' list")
    data.setdefault("name", path.stem)
    data["_path"] = str(path)
    return data


def _resources(value: Any, where: str) -> dict[str, Any]:
    try:
        return slurm.normalize_options(value, where)
    except slurm.SlurmError as exc:
        raise QueueError(str(exc)) from exc


def expand_jobs(project: Project, queue: dict) -> list[Job]:
    jobs: list[Job] = []
    shared = _resources(queue.get("resources"), "queue resources")
    for i, entry in enumerate(queue["runs"]):
        if not isinstance(entry, dict) or "config" not in entry:
            raise QueueError(f"queue entry {i}: needs 'config'")
        seeds = entry.get("seeds", entry.get("seed", [None]))
        if not isinstance(seeds, list):
            seeds = [seeds]
        overrides = [str(o) for o in entry.get("overrides") or []]
        resources = slurm.merge_options(shared, _resources(entry.get("resources"), f"queue entry {i} resources"))
        cfg_path = project.root / entry["config"]
        for seed in seeds:
            cfg = load_config(cfg_path, overrides)
            if seed is not None:
                cfg["seed"] = int(seed)
            exp, name, run_dir = run_location(cfg, project.runs_dir)
            jobs.append(Job(index=len(jobs), config=str(entry["config"]), seed=int(cfg.get("seed", 0)),
                            overrides=overrides, note=str(entry.get("note", "")),
                            record=str(entry.get("record") or ""),
                            run_id=f"{exp}/{name}", run_dir=run_dir, resources=resources))
    return jobs


# ---------------------------------------------------------------- Slurm view of a queue
def latest_slurm_job(run_dir: Path | None) -> str | None:
    """The most recent Slurm job of a run, from ``<run>/slurm/jobs.jsonl``."""
    latest = None
    if run_dir is not None:
        for rec in iter_jsonl(run_dir / "slurm" / "jobs.jsonl"):
            if rec.get("event") == "resubmitted" and rec.get("next_job_id"):
                latest = str(rec["next_job_id"])
            elif rec.get("event") in ("submitted", "started") and rec.get("job_id"):
                latest = str(rec["job_id"])
    return latest


def slurm_info(jobs: list[Job]) -> dict[int, dict[str, Any]]:
    """Per job index: the latest Slurm job (``job_id``, ``state``) and the job that owns
    a running run (``owner_job``, ``owner_state``). Empty when no job went through
    Slurm; states are None when Slurm cannot be asked from this machine."""
    latest: dict[int, str] = {}
    owners: dict[int, str] = {}
    for job in jobs:
        jid = latest_slurm_job(job.run_dir)
        if jid:
            latest[job.index] = jid
        status = (read_json(job.run_dir / "status.json", {}) or {}) if job.run_dir else {}
        if status.get("state") == "running" and status.get("slurm_job_id"):
            owners[job.index] = str(status["slurm_job_id"])
    if not latest and not owners:
        return {}
    states = slurm.job_states(set(latest.values()) | set(owners.values()))
    out: dict[int, dict[str, Any]] = {}
    for idx in sorted(set(latest) | set(owners)):
        jid, own = latest.get(idx), owners.get(idx)
        out[idx] = {"job_id": jid, "state": states.get(jid) if states is not None and jid else None,
                    "owner_job": own, "owner_state": states.get(own) if states is not None and own else None}
    return out


def effective_state(run_state: str, info: dict[str, Any] | None) -> str:
    """A run's state corrected by what Slurm knows: ``queued`` while its job waits,
    ``running``/``stale`` by its job's state rather than by the heartbeat alone."""
    if not info:
        return run_state
    active = info.get("state") in slurm.ACTIVE_STATES
    own = info.get("owner_state")
    if run_state in ("running", "stale") and own is not None:
        if own in slurm.ACTIVE_STATES:
            return "running"
        return "queued" if active and info.get("job_id") != info.get("owner_job") else "stale"
    if active and run_state not in ("completed", "running"):
        return "queued"
    return run_state


def _estimate(jobs: list[Job], queue: dict) -> float | None:
    """Rough remaining seconds: same-config runs that finished, else the queue's estimate."""
    done: dict[str, list[float]] = {}
    for job in jobs:
        if job.state() == "completed":
            secs = (read_json(job.run_dir / "status.json", {}) or {}).get("active_seconds")
            if secs:
                done.setdefault(job.run_id.rsplit("-s", 1)[0], []).append(float(secs))
    pending = [j for j in jobs if j.state() not in ("completed", "failed", "diverged")]
    if not pending:
        return 0.0
    total, unknown = 0.0, 0
    for job in pending:
        same = done.get(job.run_id.rsplit("-s", 1)[0])
        if same:
            total += sum(same) / len(same)
        else:
            unknown += 1
    if unknown:
        est_h = queue.get("estimated_hours")
        if est_h:
            total += float(est_h) * 3600.0 * unknown / max(len(jobs), 1)
        else:
            return None
    return total


def queue_status(project: Project, path: str | Path) -> dict:
    queue = load_queue(project, path)
    jobs = expand_jobs(project, queue)
    info = slurm_info(jobs)
    rows = []
    counts: dict[str, int] = {}
    for job in jobs:
        state = effective_state(job.state(), info.get(job.index))
        counts[state] = counts.get(state, 0) + 1
        status = read_json(job.run_dir / "status.json", {}) if job.run_dir else {}
        row = {"index": job.index, "run_id": job.run_id, "config": job.config, "seed": job.seed,
               "overrides": job.overrides, "state": state, "epoch": (status or {}).get("epoch"),
               "active_seconds": (status or {}).get("active_seconds")}
        if job.index in info:
            sj = info[job.index]
            row["slurm"] = {"job_id": sj["owner_job"] or sj["job_id"],
                            "state": sj["owner_state"] if sj["owner_job"] else sj["state"]}
        rows.append(row)
    return {"name": queue["name"], "path": project.rel(queue["_path"]), "description": queue.get("description"),
            "executor": queue.get("executor"), "jobs": rows, "counts": counts,
            "remaining_seconds": _estimate(jobs, queue)}


def format_queue_status(st: dict) -> str:
    with_slurm = any("slurm" in r for r in st["jobs"])
    rows = []
    for r in st["jobs"]:
        row = [r["index"], r["state"], r["run_id"], r["seed"], r["epoch"] if r["epoch"] is not None else "-",
               fmt_duration(r["active_seconds"]) if r["active_seconds"] else "-"]
        if with_slurm:
            sj = r.get("slurm") or {}
            row.append(f"{sj.get('job_id')} {sj.get('state') or '?'}" if sj.get("job_id") else "-")
        rows.append(row + [" ".join(r["overrides"])[:40]])
    counts = ", ".join(f"{k}: {v}" for k, v in sorted(st["counts"].items()))
    rem = st["remaining_seconds"]
    lines = [f"queue {st['name']} ({st['path']}): {counts}; remaining ~{fmt_duration(rem) if rem is not None else 'unknown'}"]
    header = ["#", "state", "run", "seed", "epoch", "active"] + (["slurm job"] if with_slurm else []) + ["overrides"]
    lines.append(table(rows, header))
    return "\n".join(lines)


def _command(project: Project, job: Job, python: str | None = None) -> list[str]:
    template = project.train_command
    if not template:
        raise QueueError("labmind.yaml has no train_command")
    text = template.format(
        python=slurm.python_words(python) if python else shlex.quote(sys.executable),
        config=shlex.quote(job.config),
        seed=job.seed,
        overrides=" ".join(shlex.quote(o) for o in job.overrides),
        run_dir=shlex.quote(str(job.run_dir)),
    )
    return shlex.split(text)


def _notify(message: str) -> None:
    try:
        if sys.platform == "darwin":
            subprocess.run(["osascript", "-e", f'display notification "{message}" with title "labmind"'],
                           timeout=10, check=False, capture_output=True)
        else:
            subprocess.run(["notify-send", "labmind", message], timeout=10, check=False, capture_output=True)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _queue_log(project: Project, queue: dict) -> Path:
    return project.runs_dir / "_queue" / f"{queue['name']}.jsonl"


def _skip_reason(job: Job, state: str, info: dict | None, retry_failed: bool) -> str | None:
    if state == "completed":
        return "completed, skipping"
    if state in ("failed", "diverged") and not retry_failed:
        return f"{state} earlier, skipping (use --retry-failed)"
    if state in ("running", "queued"):
        jid = (info or {}).get("owner_job") or (info or {}).get("job_id")
        where = f"Slurm job {jid}" if jid else "another process"
        return f"{state} ({where}), skipping"
    return None


def run_queue(project: Project, path: str | Path, *, dry_run: bool = False, retry_failed: bool = False,
              keep_going: bool = False, notify: bool = False, only: list[int] | None = None,
              executor: str | None = None) -> int:
    """Run (local executor) or submit (Slurm executor) a queue's pending jobs.
    Returns a process exit code."""
    queue = load_queue(project, path)
    ex = resolve_executor(project, executor, queue)
    if ex.kind == "slurm":
        if notify:
            print("[labmind] --notify has no effect on Slurm; use sbatch mail options (mail-type, mail-user)",
                  flush=True)
        return _submit_queue(project, queue, ex, dry_run=dry_run, retry_failed=retry_failed, only=only)
    jobs = expand_jobs(project, queue)
    info = slurm_info(jobs)
    log_path = _queue_log(project, queue)
    print(f"[labmind] queue {queue['name']}: {len(jobs)} jobs", flush=True)
    ran = failed = 0
    interrupted = False
    for job in jobs:
        if only is not None and job.index not in only:
            continue
        state = effective_state(job.state(), info.get(job.index))
        skip = _skip_reason(job, state, info.get(job.index), retry_failed)
        if skip:
            print(f"[labmind] #{job.index} {job.run_id}: {skip}", flush=True)
            continue
        cmd = _command(project, job)
        if retry_failed and state in ("failed", "diverged"):
            cmd.append("--retry-failed")
        verb = "resuming" if state in ("interrupted", "stale") else "starting"
        print(f"\n[labmind] #{job.index} {verb} {job.run_id}\n[labmind] $ {shlex.join(cmd)}", flush=True)
        if dry_run:
            continue
        job.run_dir.mkdir(parents=True, exist_ok=True)
        append_jsonl(log_path, {"at": utcnow_iso(), "event": "start", "index": job.index, "run_id": job.run_id})
        t0 = time.time()
        code, interrupted = _run_logged(cmd, project.root, job.run_dir / "stdout.log")
        final = job.state()
        append_jsonl(log_path, {"at": utcnow_iso(), "event": "end", "index": job.index, "run_id": job.run_id,
                                "exit_code": code, "state": final, "seconds": round(time.time() - t0, 1)})
        ran += 1
        print(f"[labmind] #{job.index} {job.run_id}: {final} (exit {code}, {fmt_duration(time.time() - t0)})", flush=True)
        if interrupted or final == "interrupted":
            print("[labmind] queue interrupted; rerun the same command to resume.", flush=True)
            interrupted = True
            break
        if final not in ("completed", "diverged"):
            failed += 1
            if not keep_going:
                print("[labmind] stopping the queue after a failure (use --keep-going to continue).", flush=True)
                break
    st = queue_status(project, path)
    print("\n" + format_queue_status(st), flush=True)
    if notify and not dry_run:
        _notify(f"queue {queue['name']}: " + ", ".join(f"{k} {v}" for k, v in st["counts"].items()))
    if interrupted:
        return 130
    return 1 if failed else 0


def _submit_queue(project: Project, queue: dict, ex: Executor, *, dry_run: bool, retry_failed: bool,
                  only: list[int] | None) -> int:
    """Submit one Slurm job per pending run and return; Slurm runs them."""
    jobs = expand_jobs(project, queue)
    info = slurm_info(jobs)
    log_path = _queue_log(project, queue)
    print(f"[labmind] queue {queue['name']}: {len(jobs)} jobs, executor {ex.name} (slurm)", flush=True)
    submitted: list[str] = []
    errors = 0
    shown = False
    for job in jobs:
        if only is not None and job.index not in only:
            continue
        state = effective_state(job.state(), info.get(job.index))
        skip = _skip_reason(job, state, info.get(job.index), retry_failed)
        if skip:
            print(f"[labmind] #{job.index} {job.run_id}: {skip}", flush=True)
            continue
        cmd = _command(project, job, python=ex.interpreter)
        if retry_failed and state in ("failed", "diverged"):
            cmd.append("--retry-failed")
        script = job.run_dir / "slurm" / "submit.sbatch"
        try:
            text = slurm.render_run_script(
                command=cmd, root=project.root, run_dir=job.run_dir, script=script, run_id=job.run_id,
                queue=queue["name"], index=job.index, options=slurm.merge_options(ex.sbatch, job.resources),
                setup=ex.setup, executor=ex.name, grace_seconds=ex.grace_seconds, max_resubmits=ex.max_resubmits)
        except slurm.SlurmError as exc:
            raise QueueError(str(exc)) from exc
        verb = "resubmitting" if state in ("interrupted", "stale") else "submitting"
        print(f"\n[labmind] #{job.index} {verb} {job.run_id}\n[labmind] $ {shlex.join(cmd)}", flush=True)
        if dry_run:
            if not shown:
                print(f"[labmind] script ({project.rel(script)}):\n{text}", flush=True)
                shown = True
            continue
        atomic_write_text(script, text)
        os.chmod(script, 0o755)
        try:
            jid = slurm.submit(script, project.root)
        except slurm.SlurmError as exc:
            print(f"[labmind] #{job.index} not submitted: {exc}", flush=True)
            errors += 1
            if not slurm.available():
                break
            continue
        rec = {"at": utcnow_iso(), "event": "submitted", "job_id": jid, "queue": queue["name"],
               "index": job.index, "executor": ex.name}
        append_jsonl(job.run_dir / "slurm" / "jobs.jsonl", rec)
        append_jsonl(log_path, {**rec, "run_id": job.run_id})
        submitted.append(jid)
        print(f"[labmind] #{job.index} submitted as Slurm job {jid}", flush=True)
    rel = project.rel(queue["_path"])
    if dry_run:
        print("\n[labmind] dry run: nothing submitted", flush=True)
    else:
        print(f"\n[labmind] submitted {len(submitted)} job(s). Progress: labmind queue status {rel}; "
              "training output: runs/<run>/stdout.log; Slurm logs: runs/<run>/slurm/<job id>.out", flush=True)
    return 1 if errors else 0


def _memory_references(project: Project, run_ids: set[str]) -> list[dict[str, str]]:
    """Memory documents whose runs, evidence or baseline name one of ``run_ids``."""
    from labmind.memory.store import MemoryStore

    refs = []
    for doc in MemoryStore.for_project(project).iter_documents("project"):
        for key in ("runs", "evidence", "baseline"):
            vals = doc.meta.get(key)
            vals = vals if isinstance(vals, list) else [vals]
            hits = sorted({str(v).removeprefix("run:") for v in vals if v} & run_ids)
            if hits:
                refs.append({"id": doc.id, "field": key, "runs": hits, "path": project.rel(doc.path)})
    return refs


def reset_queue(project: Project, path: str | Path, *, only: list[int] | None = None,
                yes: bool = False) -> dict[str, Any]:
    """Move a queue's run directories to ``runs/_archive/<time>-<queue>/`` so the queue
    starts from scratch; their records leave ``memory/experiments/runs.jsonl`` with them
    (a copy goes into the archive). Without ``yes`` only the plan is returned. Refuses
    while one of the runs is running or queued."""
    queue = load_queue(project, path)
    jobs = expand_jobs(project, queue)
    info = slurm_info(jobs)
    targets = []
    for job in jobs:
        if (only is not None and job.index not in only) or job.run_dir is None or not job.run_dir.exists():
            continue
        status = read_json(job.run_dir / "status.json", {}) or {}
        targets.append((job, effective_state(job.state(), info.get(job.index)), status.get("epoch")))
    busy = [(j, st) for j, st, _ in targets if st in ("running", "queued")]
    if busy:
        detail = "; ".join(f"#{j.index} {j.run_id} is {st}" + (
            f" (Slurm job {info[j.index]['owner_job'] or info[j.index]['job_id']})" if j.index in info else "")
            for j, st in busy)
        raise QueueError(f"cannot reset while runs are active: {detail}. Stop them first (Ctrl-C where the "
                         "queue runs, or scancel <job id>), then reset.")
    stamp = utcnow_iso().replace("-", "").replace(":", "")
    archive = project.runs_dir / "_archive" / f"{stamp}-{queue['name']}"
    result: dict[str, Any] = {
        "queue": queue["name"], "path": project.rel(queue["_path"]), "archive": project.rel(archive),
        "runs": [{"index": j.index, "run_id": j.run_id, "state": st, "epoch": ep, "from": project.rel(j.run_dir),
                  "to": project.rel(archive / j.run_id)} for j, st, ep in targets],
        "references": _memory_references(project, {j.run_id for j, _, _ in targets}),
        "done": False, "records_removed": 0,
    }
    if not yes or not targets:
        return result
    for job, _, _ in targets:
        dest = archive / job.run_id
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(job.run_dir), str(dest))
    from labmind.memory.runlog import remove_records

    removed = remove_records(project, [j.run_id for j, _, _ in targets], keep_in=archive / "runs.jsonl")
    append_jsonl(_queue_log(project, queue), {"at": utcnow_iso(), "event": "reset", "archive": project.rel(archive),
                                              "run_ids": [j.run_id for j, _, _ in targets]})
    result.update(done=True, records_removed=len(removed))
    return result


def format_reset(res: dict[str, Any]) -> str:
    if not res["runs"]:
        return f"queue {res['queue']}: no run directories to archive; it already starts from scratch"
    n = len(res["runs"])
    head = (f"archived {n} run director{'ies' if n > 1 else 'y'} of queue {res['queue']} to {res['archive']}"
            if res["done"] else f"queue {res['queue']}: {n} run director{'ies' if n > 1 else 'y'} to archive "
                                f"to {res['archive']}")
    lines = [head]
    for r in res["runs"]:
        ep = f", epoch {r['epoch']}" if r.get("epoch") is not None else ""
        lines.append(f"  #{r['index']} {r['run_id']} ({r['state']}{ep})")
    for ref in res["references"]:
        lines.append(f"  note: {ref['id']} lists these runs in '{ref['field']}' ({ref['path']}); update it")
    if res["done"]:
        if res["records_removed"]:
            lines.append(f"removed {res['records_removed']} record(s) from memory/experiments/runs.jsonl "
                         "(copy in the archive)")
        lines.append(f"next: labmind queue run {res['path']} starts these runs from scratch")
    else:
        lines.append("nothing moved yet; add --yes to archive them")
    return "\n".join(lines)


def _run_logged(cmd: list[str], cwd: Path, log_file: Path) -> tuple[int, bool]:
    """Run ``cmd``, teeing output to the console and ``log_file``.

    The child shares the terminal's process group, so a Ctrl-C reaches it
    directly and it checkpoints itself; we keep draining its output until it
    exits. A second Ctrl-C kills it. SIGTERM sent to the queue is forwarded.
    """
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    interrupted = False
    with open(log_file, "a", encoding="utf-8") as log:
        log.write(f"\n===== {utcnow_iso()} $ {shlex.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)

        def forward_term(signum, frame):  # noqa: ARG001
            nonlocal interrupted
            interrupted = True
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)

        old_term = signal.signal(signal.SIGTERM, forward_term)
        try:
            while True:
                try:
                    line = proc.stdout.readline()
                    if not line:
                        if proc.poll() is not None:
                            break
                        continue
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log.write(line)
                except KeyboardInterrupt:
                    if interrupted:
                        proc.kill()
                    interrupted = True
                    print("\n[labmind] waiting for the run to checkpoint (Ctrl-C again to kill it)...", flush=True)
            code = proc.wait()
        finally:
            signal.signal(signal.SIGTERM, old_term)
    return code, interrupted


def new_queue_text(name: str, runs: list[dict[str, Any]], description: str = "", estimated_hours: float | None = None,
                   created_by: str = "agent") -> str:
    from labmind.config import dump_yaml

    data: dict[str, Any] = {"name": name, "description": description, "created": utcnow_iso()[:10],
                            "created_by": created_by}
    if estimated_hours is not None:
        data["estimated_hours"] = estimated_hours
    data["runs"] = runs
    return dump_yaml(data)
