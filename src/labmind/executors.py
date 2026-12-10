"""Executors: where queued runs and other jobs execute.

``local`` (always available) runs a queue's jobs one after another on this
machine. A ``slurm`` executor submits each job to a Slurm cluster, with the
environment setup and ``sbatch`` options given here. Executors are named in
``labmind.yaml``::

    executor: local                  # default for queues (local unless set)
    executors:
      cluster:                       # any name
        kind: slurm
        setup: |                     # shell lines run on the node before the command
          module load python/3.11
          source /path/to/project/.venv/bin/activate
        python: python               # interpreter for {python} on the nodes
                                     # (default: the one running labmind)
        grace_seconds: 600           # checkpoint this long before the time limit, then resubmit
        max_resubmits: 20
        sbatch:                      # any sbatch long option; true = bare flag
          account: my-allocation
          partition: gpu
          time: "24:00:00"
          gres: gpu:1
          cpus-per-task: 8
          mem: 32G

A queue file may choose its executor (``executor: cluster``) and add sbatch
options (``resources:``, also per entry); ``labmind queue run --executor``
overrides both.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from typing import Any

from labmind.project import Project
from labmind.slurm import SlurmError, check_grace, normalize_options

KINDS = ("local", "slurm")
KEYS = ("kind", "description", "setup", "python", "sbatch", "grace_seconds", "max_resubmits")


class ExecutorError(ValueError):
    pass


@dataclass
class Executor:
    name: str
    kind: str = "local"
    description: str = ""
    setup: str = ""
    python: str | None = None
    sbatch: dict[str, Any] = field(default_factory=dict)
    grace_seconds: int = 300
    max_resubmits: int = 10

    @property
    def interpreter(self) -> str:
        """What ``{python}`` becomes in commands this executor runs."""
        return self.python or sys.executable

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LOCAL = Executor("local", "local", "this machine, one job after another")


def _parse(name: str, spec: Any) -> Executor:
    if not isinstance(spec, dict):
        raise ExecutorError(f"labmind.yaml: executor {name!r} must be a mapping of settings")
    unknown = sorted(set(spec) - set(KEYS))
    if unknown:
        raise ExecutorError(f"labmind.yaml: executor {name!r} has unknown key(s) {', '.join(unknown)}; "
                            f"allowed: {', '.join(KEYS)}")
    kind = spec.get("kind")
    if kind not in KINDS:
        raise ExecutorError(f"labmind.yaml: executor {name!r} needs kind: {' or '.join(KINDS)}")
    if name == "local":
        raise ExecutorError("labmind.yaml: 'local' is built in; give your executor another name")
    setup = spec.get("setup") or ""
    if isinstance(setup, list):
        setup = "\n".join(str(x) for x in setup)
    try:
        sbatch = normalize_options(spec.get("sbatch"), f"labmind.yaml: executor {name!r} sbatch")
        grace = int(spec.get("grace_seconds", 300))
        max_resubmits = int(spec.get("max_resubmits", 10))
        if kind == "slurm":
            check_grace(sbatch, grace, f"labmind.yaml: executor {name!r}")
    except (SlurmError, TypeError, ValueError) as exc:
        raise ExecutorError(str(exc)) from exc
    if kind == "local" and (sbatch or setup):
        raise ExecutorError(f"labmind.yaml: executor {name!r} is local; 'sbatch' and 'setup' apply to slurm")
    return Executor(name=name, kind=kind, description=str(spec.get("description") or ""), setup=str(setup),
                    python=str(spec["python"]) if spec.get("python") else None, sbatch=sbatch,
                    grace_seconds=grace, max_resubmits=max_resubmits)


def configured(project: Project) -> dict[str, Executor]:
    """All executors: ``local`` plus those under ``executors`` in labmind.yaml."""
    raw = project.manifest.get("executors") or {}
    if not isinstance(raw, dict):
        raise ExecutorError("labmind.yaml: 'executors' must map names to settings (labmind guide hpc)")
    out = {"local": LOCAL}
    for name, spec in raw.items():
        out[str(name)] = _parse(str(name), spec)
    return out


def default_name(project: Project) -> str:
    return str(project.manifest.get("executor") or "local")


def resolve_executor(project: Project, name: str | None = None, queue: dict | None = None) -> Executor:
    """The executor to use: ``name`` (command line), else the queue's ``executor``,
    else labmind.yaml's ``executor``, else local."""
    choice = name or (queue or {}).get("executor") or default_name(project)
    execs = configured(project)
    if choice not in execs:
        raise ExecutorError(f"no executor {choice!r}; configured: {', '.join(execs)} "
                            "(executors in labmind.yaml, see labmind guide hpc)")
    return execs[choice]


def slurm_executor(project: Project, name: str | None = None) -> Executor:
    """A Slurm executor for jobs that are not queued runs: ``name``, else the default
    executor if it is a Slurm one, else the only Slurm executor configured."""
    execs = configured(project)
    if name:
        ex = resolve_executor(project, name)
    else:
        default = execs.get(default_name(project))
        slurms = [e for e in execs.values() if e.kind == "slurm"]
        if default is not None and default.kind == "slurm":
            ex = default
        elif len(slurms) == 1:
            ex = slurms[0]
        elif not slurms:
            raise ExecutorError("no Slurm executor in labmind.yaml (see labmind guide hpc); "
                                "on this machine, run the command directly")
        else:
            raise ExecutorError(f"several Slurm executors ({', '.join(e.name for e in slurms)}): choose one "
                                "with --executor")
    if ex.kind != "slurm":
        raise ExecutorError(f"executor {ex.name!r} is {ex.kind}; jobs need a Slurm executor")
    return ex
