"""Project discovery. A project is a directory holding ``labmind.yaml``; labmind
finds it by walking up from the working directory, as git does.

Manifest keys (all optional except ``name``)::

    name: higgs
    description: Higgs-vs-ttbar classification (Baldi et al. 2014)
    train_command: "{python} -m higgs.train --config {config} --seed {seed} {overrides}"
    eval_command:  "{python} -m higgs.evaluate {run_dir} --split {split}"
    primary_metric: auc          # eval metric used for "best" and leaderboards
    primary_split: val
    metric_mode: max             # max | min
    key_params: [model.widths, optim.lr, train.batch_size]   # shown in reports
    paths: {runs: runs, memory: memory, configs: configs, queue: queue,
            benchmarks: benchmarks, literature: literature_src, reports: reports, task: TASK.md}
    global_memory: true          # also search $LABMIND_HOME/memory

``{python}`` in commands is replaced by the interpreter running labmind, so a
queue launched from a virtualenv trains in the same virtualenv.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from labmind.config import load_yaml

MANIFEST_NAME = "labmind.yaml"

DEFAULT_PATHS = {
    "runs": "runs",
    "memory": "memory",
    "configs": "configs",
    "queue": "queue",
    "benchmarks": "benchmarks",
    "literature": "literature_src",
    "reports": "reports",
    "task": "TASK.md",
}


class ProjectError(RuntimeError):
    pass


def labmind_home() -> Path:
    """Global labmind directory (cross-project memory): ``$LABMIND_HOME`` or ``~/.labmind``."""
    return Path(os.environ.get("LABMIND_HOME", "~/.labmind")).expanduser()


@dataclass
class Project:
    root: Path
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return str(self.manifest.get("name") or self.root.name)

    def path(self, key: str) -> Path:
        rel = (self.manifest.get("paths") or {}).get(key, DEFAULT_PATHS[key])
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    @property
    def runs_dir(self) -> Path:
        return self.path("runs")

    @property
    def memory_dir(self) -> Path:
        return self.path("memory")

    @property
    def configs_dir(self) -> Path:
        return self.path("configs")

    @property
    def queue_dir(self) -> Path:
        return self.path("queue")

    @property
    def benchmarks_dir(self) -> Path:
        return self.path("benchmarks")

    @property
    def literature_dir(self) -> Path:
        return self.path("literature")

    @property
    def reports_dir(self) -> Path:
        return self.path("reports")

    @property
    def task_file(self) -> Path:
        return self.path("task")

    @property
    def train_command(self) -> str | None:
        return self.manifest.get("train_command")

    @property
    def eval_command(self) -> str | None:
        return self.manifest.get("eval_command")

    @property
    def primary_metric(self) -> str:
        return str(self.manifest.get("primary_metric", "auc"))

    @property
    def primary_split(self) -> str:
        return str(self.manifest.get("primary_split", "val"))

    @property
    def metric_mode(self) -> str:
        mode = str(self.manifest.get("metric_mode", "max")).lower()
        return mode if mode in ("max", "min") else "max"

    @property
    def key_params(self) -> list[str]:
        return list(self.manifest.get("key_params") or [])

    @property
    def global_memory_dir(self) -> Path | None:
        if self.manifest.get("global_memory", True) is False:
            return None
        return labmind_home() / "memory"

    def rel(self, path: str | Path) -> str:
        try:
            return str(Path(path).resolve().relative_to(self.root.resolve()))
        except ValueError:
            return str(path)


def load_project(root: str | Path) -> Project:
    root = Path(root).resolve()
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise ProjectError(f"no {MANIFEST_NAME} in {root}")
    manifest = load_yaml(manifest_path) or {}
    if not isinstance(manifest, dict):
        raise ProjectError(f"{manifest_path}: top level must be a mapping")
    return Project(root=root, manifest=manifest)


def find_project(start: str | Path | None = None, required: bool = True) -> Project | None:
    """Find the enclosing project by walking up from ``start`` (default: cwd)."""
    here = Path(start or os.getcwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / MANIFEST_NAME).is_file():
            return load_project(candidate)
    if required:
        raise ProjectError(
            f"no {MANIFEST_NAME} found in {here} or any parent directory. "
            "Run `labmind init` in the project root first."
        )
    return None
