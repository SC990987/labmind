"""Read run directories (see labmind.tracking.run for the contract).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from labmind.config import flatten, load_yaml
from labmind.util import host_id, iter_jsonl, parse_iso, pid_alive, read_json

# A run marked running whose heartbeat is older than this is stale. On the
# training host a dead process makes it stale at once; from another machine
# (a cluster login node looking at a compute node's run) the heartbeat is the
# only signal, so training code must heartbeat at least every few minutes.
STALE_AFTER_SECONDS = 30 * 60


def heartbeat_age(status: dict) -> float:
    """Seconds since ``status.json`` was last updated (inf if unknown)."""
    updated = parse_iso(status.get("updated_at"))
    return (time.time() - updated.timestamp()) if updated else math.inf


def owner_alive(status: dict, check_scheduler: bool = False) -> bool | None:
    """Is the process recorded in a run's ``status.json`` still alive?

    True or False when that can be told from here: on the same host by its
    pid; with ``check_scheduler``, by the state of the recorded Slurm job
    (when ``squeue`` is available). None when the process lives on another
    host and cannot be checked: callers then go by the heartbeat age.
    Status files written before hosts were recorded count as local.
    """
    host = status.get("host_id")
    if not host or host == host_id():
        return pid_alive(status.get("pid"))
    job = status.get("slurm_job_id")
    if check_scheduler and job:
        from labmind.slurm import job_active

        return job_active(str(job))
    return None


def parse_metrics(path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Split ``metrics.jsonl`` into (train, eval, events), applying resume rewinds."""
    train: list[dict] = []
    evals: list[dict] = []
    events: list[dict] = []
    for rec in iter_jsonl(path):
        kind = rec.get("kind")
        if kind == "event" and rec.get("event") == "resume":
            cut = rec.get("from_step")
            if cut is not None:
                train = [r for r in train if (r.get("step") or 0) <= cut]
                evals = [r for r in evals if (r.get("step") or 0) <= cut]
                events = [r for r in events if r.get("step") is None or r.get("step") <= cut]
            events.append(rec)
        elif kind == "train":
            train.append(rec)
        elif kind == "eval":
            evals.append(rec)
        elif kind == "event":
            events.append(rec)
    return train, evals, events


@dataclass
class RunRecord:
    path: Path
    config: dict
    meta: dict
    status: dict
    summary: dict
    train: list[dict] = field(default_factory=list)
    evals: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)

    # --------------------------------------------------------------- #
    @property
    def run_id(self) -> str:
        return self.meta.get("run_id") or f"{self.path.parent.name}/{self.path.name}"

    @property
    def experiment(self) -> str:
        return self.meta.get("experiment") or self.path.parent.name

    @property
    def seed(self) -> Any:
        return self.meta.get("seed", self.config.get("seed"))

    @property
    def config_hash(self) -> str:
        return self.meta.get("config_hash") or self.path.name.rsplit("-s", 1)[0]

    @property
    def state(self) -> str:
        """Run state; ``stale`` for a run marked running whose process is gone
        (or, on another host, whose heartbeat stopped)."""
        state = self.status.get("state", "unknown")
        if state == "running":
            if owner_alive(self.status) is False or heartbeat_age(self.status) > STALE_AFTER_SECONDS:
                return "stale"
        return state

    @property
    def epoch(self) -> int | None:
        return self.status.get("epoch")

    @property
    def step(self) -> int | None:
        return self.status.get("step")

    @property
    def active_seconds(self) -> float | None:
        val = self.summary.get("active_seconds", self.status.get("active_seconds"))
        return float(val) if val is not None else None

    def eval_series(self, metric: str, split: str = "val") -> list[tuple[Any, Any, float]]:
        """``[(epoch, step, value), ...]`` for one eval metric."""
        out = []
        for rec in self.evals:
            if rec.get("split", "val") != split or metric not in rec:
                continue
            try:
                value = float(rec[metric])
            except (TypeError, ValueError):
                continue
            out.append((rec.get("epoch"), rec.get("step"), value))
        return out

    def train_series(self, metric: str) -> list[tuple[Any, Any, float]]:
        out = []
        for rec in self.train:
            if metric in rec:
                try:
                    out.append((rec.get("epoch"), rec.get("step"), float(rec[metric])))
                except (TypeError, ValueError):
                    continue
        return out

    def best(self, metric: str, split: str = "val", mode: str = "max") -> tuple[float, Any, Any] | None:
        series = [s for s in self.eval_series(metric, split) if math.isfinite(s[2])]
        if not series:
            return None
        pick = max if mode == "max" else min
        epoch, step, value = pick(series, key=lambda s: s[2])
        return value, epoch, step

    def last(self, metric: str, split: str = "val") -> tuple[float, Any, Any] | None:
        series = self.eval_series(metric, split)
        if not series:
            return None
        epoch, step, value = series[-1]
        return value, epoch, step

    def samples_per_second(self) -> float | None:
        vals = [float(r["samples_per_s"]) for r in self.train if r.get("samples_per_s")]
        if not vals:
            return self.summary.get("samples_per_second")
        tail = vals[-50:]
        return sum(tail) / len(tail)

    def eval_files(self) -> dict[str, dict]:
        """Metrics written by evaluations: ``eval/<split>.json`` keyed by split."""
        out = {}
        eval_dir = self.path / "eval"
        if eval_dir.is_dir():
            for p in sorted(eval_dir.glob("*.json")):
                data = read_json(p)
                if isinstance(data, dict):
                    out[p.stem] = data
        return out

    def events_named(self, name: str) -> list[dict]:
        return [e for e in self.events if e.get("event") == name]

    def to_record(self, metric: str = "auc", split: str = "val", mode: str = "max",
                  key_params: Iterable[str] = ()) -> dict:
        """Compact, git-friendly record for ``memory/experiments/runs.jsonl``."""
        best = self.best(metric, split, mode)
        last = self.last(metric, split)
        flat = flatten({k: v for k, v in self.config.items() if k not in ("experiment", "runtime")})
        keys = list(key_params) or [k for k in flat if not isinstance(flat[k], (dict,))][:40]
        git = (self.meta.get("env") or {}).get("git") or {}
        hw = (self.meta.get("env") or {}).get("hardware") or {}
        rec = {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "config_hash": self.config_hash,
            "seed": self.seed,
            "state": self.state,
            "stop_reason": self.summary.get("stop_reason") or self.status.get("reason"),
            "created_at": self.meta.get("created_at"),
            "finished_at": self.status.get("finished_at"),
            "active_seconds": self.active_seconds,
            "epochs": self.status.get("epoch"),
            "steps": self.status.get("step"),
            "samples_per_second": _round(self.samples_per_second(), 1),
            "params": self.summary.get("params"),
            "metric": f"{split}_{metric}",
            "best": {"value": _round(best[0]), "epoch": best[1]} if best else None,
            "last": _round(last[0]) if last else None,
            "evals": {k: _compact_eval(v) for k, v in self.eval_files().items()},
            "config_source": self.meta.get("config_source"),
            "overrides": self.meta.get("overrides"),
            "benchmark": self.meta.get("benchmark"),
            "params_key": {k: flat.get(k) for k in keys if k in flat},
            "git_commit": git.get("commit"),
            "git_dirty": git.get("dirty"),
            "device": self.summary.get("device") or ("mps" if hw.get("mps") else None),
            "hardware": hw.get("cpu"),
            "resumes": self.status.get("resumes", 0),
        }
        return rec


def _round(x: Any, nd: int = 6) -> Any:
    if x is None:
        return None
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return x


def _compact_eval(data: dict) -> dict:
    out = {}
    for k, v in data.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = _round(v)
        elif k in ("checkpoint", "split", "evaluated_at"):
            out[k] = v
    return out


def load_run(path: str | Path, with_metrics: bool = True) -> RunRecord:
    path = Path(path)
    config = load_yaml(path / "config.yaml") if (path / "config.yaml").is_file() else {}
    rec = RunRecord(
        path=path,
        config=config or {},
        meta=read_json(path / "meta.json", {}) or {},
        status=read_json(path / "status.json", {}) or {},
        summary=read_json(path / "summary.json", {}) or {},
    )
    if with_metrics:
        rec.train, rec.evals, rec.events = parse_metrics(path / "metrics.jsonl")
    return rec


def iter_run_dirs(runs_dir: str | Path) -> list[Path]:
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    out = []
    for exp_dir in sorted(runs_dir.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name.startswith((".", "_")):
            continue
        for run_dir in sorted(exp_dir.iterdir()):
            if run_dir.is_dir() and (run_dir / "meta.json").is_file():
                out.append(run_dir)
    return out


def _created_key(path: Path) -> str:
    return (read_json(path / "meta.json", {}) or {}).get("created_at") or ""


def select_runs(runs_dir: str | Path, selectors: Iterable[str] = ()) -> list[Path]:
    """Resolve run selectors to run directories (oldest first).

    A selector is a run id (``exp/hash-s1``), an experiment name (all its
    runs), a path to a run directory, a config hash prefix, ``latest`` /
    ``latest:N`` (most recently created), or ``all``. No selectors = all runs.
    """
    all_dirs = sorted(iter_run_dirs(runs_dir), key=_created_key)
    selectors = [s for s in selectors if s]
    if not selectors or "all" in selectors:
        return all_dirs
    chosen: list[Path] = []

    def add(paths: Iterable[Path]) -> None:
        for p in paths:
            if p not in chosen:
                chosen.append(p)

    runs_dir = Path(runs_dir)
    for sel in selectors:
        if sel.startswith("latest"):
            n = int(sel.split(":", 1)[1]) if ":" in sel else 1
            add(all_dirs[-n:])
            continue
        p = Path(sel)
        if (p / "meta.json").is_file():
            add([p.resolve()])
            continue
        if (runs_dir / sel / "meta.json").is_file():
            add([runs_dir / sel])
            continue
        if (runs_dir / sel).is_dir():
            add([d for d in all_dirs if d.parent.name == sel])
            continue
        matches = [d for d in all_dirs if d.name.startswith(sel) or f"{d.parent.name}/{d.name}".startswith(sel)]
        if not matches:
            raise LookupError(f"no run matches selector {sel!r}")
        add(matches)
    return chosen
