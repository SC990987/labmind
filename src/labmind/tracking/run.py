"""The run-directory contract. Training code (any framework) records a run by
writing this layout; every labmind analysis tool reads only this layout::

    <runs>/<experiment>/<confighash>-s<seed>/
        config.yaml      resolved config (after extends and overrides)
        meta.json        run id, config source, overrides, code version, environment
        status.json      state, progress, heartbeat, owner (pid, host id, Slurm job), active time
        metrics.jsonl    one JSON object per line: kind = train | eval | event
        summary.json     final summary written by the training code
        code.diff        uncommitted changes when the run started (if any)
        checkpoints/     last.pt, best.pt (see labmind.checkpoint)
        eval/            <split>.json metrics and <split>_scores.npz per evaluation
        stdout.log       console output when launched by the queue

The run id is ``<experiment>/<confighash>-s<seed>``: a pure function of the
config, so launching the same config and seed again resumes (or skips) the
same run instead of starting a duplicate. That is what makes queues
idempotent and safe to restart after an interruption.

``status.json`` names the process training the run: its pid, a hash of its
hostname (``host_id``) and, under Slurm, the job id and node. Liveness is
checked by pid on the same host and by heartbeat (or the Slurm job state)
from anywhere else, so a run on a cluster node is safe to inspect, queue and
resume from the login node. These fields stay in the run directory; they
never reach the git-tracked run records.

``metrics.jsonl`` lines carry ``kind``, ``t`` (unix time), ``epoch`` and
``step`` plus metric fields; eval lines also carry ``split``. When a run
resumes from a checkpoint at step S, it logs an event ``resume`` with
``from_step=S``; readers drop earlier lines with ``step > S``.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from labmind.config import config_hash, dump_yaml, load_yaml, semantic_part
from labmind.project import Project, find_project
from labmind.tracking import env as envmod
from labmind.tracking.runs import STALE_AFTER_SECONDS, heartbeat_age, owner_alive
from labmind.util import (
    append_jsonl,
    canonical_json,
    host_id,
    read_json,
    slugify,
    utcnow_iso,
    write_json,
)

RUN_SCHEMA = "labmind-run/1"
STATES = ("running", "completed", "interrupted", "failed", "diverged")


class RunError(RuntimeError):
    pass


class RunLocked(RunError):
    """Another live process is training this run."""


class RunFinished(RunError):
    """The run already ended in a state that ``resume`` does not reopen."""


def owner_fields() -> dict[str, Any]:
    """Who is training: pid, host id and, under Slurm, job id and node."""
    out: dict[str, Any] = {"pid": os.getpid(), "host_id": host_id()}
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        out["slurm_job_id"] = job
        out["slurm_node"] = os.environ.get("SLURMD_NODENAME")
    return out


def _owned_elsewhere(status: dict) -> str | None:
    """Why a run marked running belongs to another live process, or None if it does not.

    Same host: the recorded pid is alive. Another host: the recorded Slurm job
    is still active, or (no scheduler to ask) the heartbeat is fresh. A Slurm
    job restarted under its own id (requeue) takes its run over: Slurm never
    runs two instances of one job.
    """
    if status.get("pid") == os.getpid() and status.get("host_id", host_id()) == host_id():
        return None
    job = status.get("slurm_job_id")
    if job and str(job) == os.environ.get("SLURM_JOB_ID"):
        return None
    alive = owner_alive(status, check_scheduler=True)
    where = f"process {status.get('pid')}"
    if status.get("host_id") and status.get("host_id") != host_id():
        where += f" on another host ({status.get('slurm_node') or status.get('host_id')})"
    if job:
        where += f", Slurm job {job}"
    if alive is None:
        age = heartbeat_age(status)
        if age < STALE_AFTER_SECONDS:
            return f"{where}; heartbeat {int(age)} s ago"
        return None
    return where if alive else None


def run_location(cfg: dict, runs_dir: str | Path) -> tuple[str, str, Path]:
    """``(experiment, run_name, path)`` for a config."""
    exp = (cfg.get("experiment") or {}).get("name")
    if not exp:
        raise RunError("config needs experiment.name (it names the run directory)")
    exp_slug = slugify(str(exp), max_len=80)
    if exp_slug != str(exp):
        raise RunError(
            f"experiment.name {exp!r} must be a slug (lowercase letters, digits, dashes); try {exp_slug!r}"
        )
    seed = cfg.get("seed", 0)
    name = f"{config_hash(cfg)}-s{seed}"
    return exp_slug, name, Path(runs_dir) / exp_slug / name


class Run:
    """A run directory opened for writing. Create with :meth:`Run.start`."""

    heartbeat_every = 15.0

    def __init__(self, path: Path, cfg: dict, meta: dict, status: dict, resumed: bool,
                 project: Project | None):
        self.path = path
        self.cfg = cfg
        self.meta = meta
        self.status = status
        self.resumed = resumed
        self.project = project
        self._last_heartbeat = 0.0
        self._segment_start = time.time()
        # Active (compute) time of earlier segments; downtime between an
        # interruption and the resume is not counted.
        self._active_base = float(status.get("active_seconds") or 0.0)
        self._finished = False

    # ------------------------------------------------------------------ #
    @property
    def run_id(self) -> str:
        return self.meta["run_id"]

    @property
    def completed(self) -> bool:
        return self.status.get("state") == "completed"

    @property
    def checkpoint_dir(self) -> Path:
        return self.path / "checkpoints"

    @property
    def eval_dir(self) -> Path:
        return self.path / "eval"

    # ------------------------------------------------------------------ #
    @classmethod
    def start(
        cls,
        cfg: dict,
        *,
        runs_dir: str | Path | None = None,
        project: Project | None = None,
        config_source: str | Path | None = None,
        overrides: Iterable[str] = (),
        resume: str = "auto",
        retry_failed: bool = False,
        code_root: str | Path | None = None,
    ) -> "Run":
        """Open (create or resume) the run for ``cfg``.

        resume: ``auto`` creates a new run, resumes an interrupted or stale one,
        and returns a completed run unchanged (check :attr:`completed` and exit);
        ``never`` refuses an existing run; ``must`` refuses to start a new one.
        A failed or diverged run is reopened only with ``retry_failed=True``.
        """
        if resume not in ("auto", "never", "must"):
            raise ValueError("resume must be auto, never or must")
        if project is None:
            project = find_project(required=False)
        if runs_dir is None:
            runs_dir = project.runs_dir if project else Path("runs")
        exp, name, path = run_location(cfg, runs_dir)
        run_id = f"{exp}/{name}"

        status = read_json(path / "status.json")
        meta = read_json(path / "meta.json")
        exists = bool(status and meta)

        if not exists:
            if resume == "must":
                raise RunError(f"no existing run {run_id} to resume")
            return cls._create(path, run_id, exp, cfg, project, config_source, overrides, code_root)

        if resume == "never":
            raise RunError(f"run {run_id} already exists ({status.get('state')}); use another seed or config")

        state = status.get("state")
        if state == "completed":
            run = cls(path, cfg, meta, status, resumed=False, project=project)
            run._finished = True
            return run
        if state in ("failed", "diverged") and not retry_failed:
            raise RunFinished(
                f"run {run_id} ended as '{state}' ({status.get('reason')}); "
                "fix the cause and retry explicitly (retry_failed / --retry-failed)"
            )
        owner = _owned_elsewhere(status) if state == "running" else None
        if owner:
            raise RunLocked(
                f"run {run_id} is being trained by {owner}; "
                f"if that is wrong, set state to 'interrupted' in {path / 'status.json'}"
            )

        stored = load_yaml(path / "config.yaml") or {}
        if canonical_json(semantic_part(stored)) != canonical_json(semantic_part(cfg)):
            raise RunError(f"config of {run_id} differs from the stored config (hash collision?)")

        owner = owner_fields()
        resume_info = {
            "at": utcnow_iso(),
            **owner,
            "previous_state": state,
            "argv": sys.argv[:],
            "runtime": cfg.get("runtime"),
        }
        meta.setdefault("resumes", []).append(resume_info)
        write_json(path / "meta.json", meta)
        summary = read_json(path / "summary.json")
        if summary:  # the previous segment's end state no longer applies
            for key in ("state", "stop_reason"):
                summary.pop(key, None)
            write_json(path / "summary.json", summary)
        for key in ("slurm_job_id", "slurm_node"):  # the previous segment's job, if any
            status.pop(key, None)
        status.update(
            state="running",
            **owner,
            updated_at=utcnow_iso(),
            resumes=int(status.get("resumes", 0)) + 1,
            reason=None,
        )
        write_json(path / "status.json", status)
        return cls(path, cfg, meta, status, resumed=True, project=project)

    @classmethod
    def _create(cls, path: Path, run_id: str, exp: str, cfg: dict, project: Project | None,
                config_source, overrides, code_root) -> "Run":
        path.mkdir(parents=True, exist_ok=True)
        (path / "checkpoints").mkdir(exist_ok=True)
        dump_yaml(cfg, path / "config.yaml")
        root = Path(code_root) if code_root else (project.root if project else Path.cwd())
        environment = envmod.capture(root)
        diff = environment.get("git", {}).pop("diff", None)
        if diff:
            (path / "code.diff").write_bytes(diff)
        source = None
        if config_source is not None:
            source = project.rel(config_source) if project else str(config_source)
        now = utcnow_iso()
        meta = {
            "schema": RUN_SCHEMA,
            "run_id": run_id,
            "experiment": exp,
            "seed": cfg.get("seed", 0),
            "config_hash": config_hash(cfg),
            "config_source": source,
            "overrides": list(overrides),
            "benchmark": cfg.get("benchmark"),
            "project": project.name if project else None,
            "created_at": now,
            "env": environment,
        }
        status = {
            "state": "running",
            "started_at": now,
            "updated_at": now,
            **owner_fields(),
            "epoch": 0,
            "step": 0,
            "resumes": 0,
            "active_seconds": 0.0,
        }
        write_json(path / "meta.json", meta)
        write_json(path / "status.json", status)
        return cls(path, cfg, meta, status, resumed=False, project=project)

    # ------------------------------------------------------------------ #
    def log(self, kind: str = "train", **fields: Any) -> None:
        """Append one metrics line. ``kind`` is train, eval or event."""
        record = {"kind": kind, "t": round(time.time(), 3)}
        record.update(fields)
        append_jsonl(self.path / "metrics.jsonl", record)

    def log_eval(self, split: str, *, epoch: int, step: int, **metrics: Any) -> None:
        self.log("eval", split=split, epoch=epoch, step=step, **metrics)

    def event(self, name: str, **data: Any) -> None:
        self.log("event", event=name, **data)

    def heartbeat(self, force: bool = False, **progress: Any) -> None:
        """Update progress in ``status.json`` (throttled unless ``force``)."""
        now = time.time()
        self.status.update(progress)
        if force or now - self._last_heartbeat >= self.heartbeat_every:
            self.status["updated_at"] = utcnow_iso()
            self.status["active_seconds"] = round(self._active_seconds(now), 1)
            write_json(self.path / "status.json", self.status)
            self._last_heartbeat = now

    def _active_seconds(self, now: float | None = None) -> float:
        return self._active_base + ((now or time.time()) - self._segment_start)

    def write_summary(self, summary: dict) -> None:
        current = read_json(self.path / "summary.json", {}) or {}
        current.update(summary)
        write_json(self.path / "summary.json", current)

    def finish(self, state: str = "completed", summary: dict | None = None, reason: str | None = None) -> None:
        """Mark the run ended; write the summary; record it in experimental memory."""
        if state not in STATES or state == "running":
            raise ValueError(f"finish state must be one of {STATES[1:]}")
        now = time.time()
        active = round(self._active_seconds(now), 1)
        self.status.update(
            state=state, reason=reason, updated_at=utcnow_iso(), finished_at=utcnow_iso(),
            active_seconds=active,
        )
        for src, dst in (("epochs_completed", "epoch"), ("steps", "step")):
            if summary and summary.get(src) is not None:
                self.status[dst] = summary[src]
        self._active_base, self._segment_start = active, now
        write_json(self.path / "status.json", self.status)
        summary = dict(summary or {})
        summary.update(state=state, stop_reason=reason, active_seconds=active)
        self.write_summary(summary)
        self._finished = True
        if self.project is not None:
            try:
                from labmind.memory.runlog import sync_run

                sync_run(self.project, self.path)
            except Exception as exc:  # noqa: BLE001 - never fail a finished run on bookkeeping
                print(f"[labmind] warning: could not record run in memory: {exc}", file=sys.stderr)

    # ------------------------------------------------------------------ #
    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._finished:
            return False
        if exc_type is None:
            self.finish("completed")
        elif issubclass(exc_type, KeyboardInterrupt):
            self.finish("interrupted", reason="KeyboardInterrupt")
        else:
            self.finish("failed", reason=f"{exc_type.__name__}: {exc}")
        return False
