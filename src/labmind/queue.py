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

Each job is launched with the project's ``train_command`` (labmind.yaml).
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from labmind.config import load_config, load_yaml
from labmind.project import Project
from labmind.tracking.run import run_location
from labmind.tracking.runs import load_run
from labmind.util import append_jsonl, fmt_duration, read_json, table, utcnow_iso


class QueueError(ValueError):
    pass


@dataclass
class Job:
    index: int
    config: str
    seed: int
    overrides: list[str] = field(default_factory=list)
    note: str = ""
    run_id: str = ""
    run_dir: Path | None = None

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


def expand_jobs(project: Project, queue: dict) -> list[Job]:
    jobs: list[Job] = []
    for i, entry in enumerate(queue["runs"]):
        if not isinstance(entry, dict) or "config" not in entry:
            raise QueueError(f"queue entry {i}: needs 'config'")
        seeds = entry.get("seeds", entry.get("seed", [None]))
        if not isinstance(seeds, list):
            seeds = [seeds]
        overrides = [str(o) for o in entry.get("overrides") or []]
        cfg_path = project.root / entry["config"]
        for seed in seeds:
            cfg = load_config(cfg_path, overrides)
            if seed is not None:
                cfg["seed"] = int(seed)
            exp, name, run_dir = run_location(cfg, project.runs_dir)
            jobs.append(Job(index=len(jobs), config=str(entry["config"]), seed=int(cfg.get("seed", 0)),
                            overrides=overrides, note=str(entry.get("note", "")),
                            run_id=f"{exp}/{name}", run_dir=run_dir))
    return jobs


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
    rows = []
    counts: dict[str, int] = {}
    for job in jobs:
        state = job.state()
        counts[state] = counts.get(state, 0) + 1
        status = read_json(job.run_dir / "status.json", {}) if job.run_dir else {}
        rows.append({"index": job.index, "run_id": job.run_id, "config": job.config, "seed": job.seed,
                     "overrides": job.overrides, "state": state, "epoch": (status or {}).get("epoch"),
                     "active_seconds": (status or {}).get("active_seconds")})
    return {"name": queue["name"], "path": project.rel(queue["_path"]), "description": queue.get("description"),
            "jobs": rows, "counts": counts, "remaining_seconds": _estimate(jobs, queue)}


def format_queue_status(st: dict) -> str:
    rows = [[r["index"], r["state"], r["run_id"], r["seed"], r["epoch"] if r["epoch"] is not None else "-",
             fmt_duration(r["active_seconds"]) if r["active_seconds"] else "-",
             " ".join(r["overrides"])[:40]] for r in st["jobs"]]
    counts = ", ".join(f"{k}: {v}" for k, v in sorted(st["counts"].items()))
    rem = st["remaining_seconds"]
    lines = [f"queue {st['name']} ({st['path']}): {counts}; remaining ~{fmt_duration(rem) if rem is not None else 'unknown'}"]
    lines.append(table(rows, ["#", "state", "run", "seed", "epoch", "active", "overrides"]))
    return "\n".join(lines)


def _command(project: Project, job: Job) -> list[str]:
    template = project.train_command
    if not template:
        raise QueueError("labmind.yaml has no train_command")
    text = template.format(
        python=shlex.quote(sys.executable),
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


def run_queue(project: Project, path: str | Path, *, dry_run: bool = False, retry_failed: bool = False,
              keep_going: bool = False, notify: bool = False, only: list[int] | None = None) -> int:
    """Run pending jobs one after another. Returns a process exit code."""
    queue = load_queue(project, path)
    jobs = expand_jobs(project, queue)
    log_path = project.runs_dir / "_queue" / f"{queue['name']}.jsonl"
    print(f"[labmind] queue {queue['name']}: {len(jobs)} jobs", flush=True)
    ran = failed = 0
    interrupted = False
    for job in jobs:
        if only is not None and job.index not in only:
            continue
        state = job.state()
        if state == "completed":
            print(f"[labmind] #{job.index} {job.run_id}: completed, skipping", flush=True)
            continue
        if state in ("failed", "diverged") and not retry_failed:
            print(f"[labmind] #{job.index} {job.run_id}: {state} earlier, skipping (use --retry-failed)", flush=True)
            continue
        if state == "running":
            print(f"[labmind] #{job.index} {job.run_id}: running in another process, skipping", flush=True)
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
