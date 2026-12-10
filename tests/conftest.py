from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch):
    """Keep global memory out of the user's ~/.labmind during tests."""
    home = tmp_path_factory.mktemp("labmind_home")
    monkeypatch.setenv("LABMIND_HOME", str(home))
    monkeypatch.setenv("PYTHONPATH", str(SRC))
    return home


@pytest.fixture(autouse=True)
def outside_slurm(monkeypatch):
    """Tests behave the same inside a Slurm job (on a cluster) as on a laptop."""
    import os

    for var in [v for v in os.environ if v.startswith(("SLURM_", "SLURMD_"))]:
        monkeypatch.delenv(var)


@pytest.fixture
def project_dir(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "labmind.yaml").write_text(textwrap.dedent("""\
        name: testproj
        train_command: "{python} train.py --config {config} --seed {seed} {overrides}"
        primary_metric: auc
        primary_split: val
        metric_mode: max
        key_params: [model.width]
        global_memory: true
        """))
    (root / "configs").mkdir()
    (root / "configs" / "base.yaml").write_text(textwrap.dedent("""\
        experiment:
          name: base
        seed: 0
        model:
          width: 4
        train:
          epochs: 3
          fail: false
        runtime:
          note: ignored-by-hash
        """))
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def project(project_dir):
    from labmind.project import load_project

    return load_project(project_dir)


# A torch-free training script that follows the run contract (used by queue and CLI tests).
TRAIN_SCRIPT = '''
import argparse, sys
import numpy as np
from labmind.config import load_config
from labmind.tracking import Run
from labmind.util import write_json

ap = argparse.ArgumentParser()
ap.add_argument("--config"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--retry-failed", action="store_true"); ap.add_argument("overrides", nargs="*")
a = ap.parse_args()
cfg = load_config(a.config, a.overrides); cfg["seed"] = a.seed
run = Run.start(cfg, config_source=a.config, overrides=a.overrides, retry_failed=a.retry_failed)
if run.completed:
    print("already completed"); sys.exit(0)
if cfg["train"]["fail"]:
    run.finish("failed", reason="asked to fail"); sys.exit(1)
rng = np.random.default_rng(0)
y = rng.integers(0, 2, 400)
for epoch in range(1, cfg["train"]["epochs"] + 1):
    score = y * (0.2 * epoch + 0.01 * cfg["model"]["width"] + 0.1 * a.seed) + rng.normal(size=y.size)
    from labmind.metrics import roc_auc
    auc = roc_auc(y, score)
    run.log("train", epoch=epoch, step=epoch * 10, loss=1.0 / epoch)
    run.log_eval("val", epoch=epoch, step=epoch * 10, loss=1.0 / epoch, auc=auc)
    run.heartbeat(epoch=epoch, step=epoch * 10)
run.eval_dir.mkdir(exist_ok=True)
np.savez(run.eval_dir / "val_scores.npz", y=y, score=score)
write_json(run.eval_dir / "val.json", {"auc": auc, "checkpoint": "last"})
run.finish("completed", summary={"epochs_completed": cfg["train"]["epochs"], "steps": cfg["train"]["epochs"] * 10})
print("done", auc)
'''


@pytest.fixture
def train_script(project_dir) -> Path:
    path = project_dir / "train.py"
    path.write_text(TRAIN_SCRIPT)
    return path


def run_python(args, cwd):
    import subprocess

    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, timeout=120)


# ---------------------------------------------------------------- fake Slurm tools
FAKE_SBATCH = """#!/bin/bash
dir="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${FAKE_SBATCH_FAIL:-}" ]; then echo "sbatch: error: invalid account" >&2; exit 1; fi
n=$(cat "$dir/next_id" 2>/dev/null || echo 1000)
echo "$((n + 1))" > "$dir/next_id"
printf '%s\t%s\t%s\n' "$n" "$*" "${SLURM_JOB_ID:-none}" >> "$dir/sbatch_calls.log"
echo "$n"
"""
FAKE_LISTER = """#!/bin/bash
cat "$(cd "$(dirname "$0")" && pwd)/{name}.txt" 2>/dev/null
exit 0
"""


class FakeSlurm:
    """sbatch, squeue and sacct stand-ins on PATH: sbatch numbers jobs from 1000 and logs
    its calls; squeue and sacct print whatever states a test sets."""

    def __init__(self, bin_dir: Path):
        self.bin = bin_dir

    def queue(self, states: dict) -> None:
        (self.bin / "squeue.txt").write_text("".join(f"{k}|{v}\n" for k, v in states.items()))

    def acct(self, states: dict) -> None:
        (self.bin / "sacct.txt").write_text("".join(f"{k}|{v}\n" for k, v in states.items()))

    def calls(self) -> list[tuple[str, str, str]]:
        log = self.bin / "sbatch_calls.log"
        if not log.exists():
            return []
        return [tuple(line.split("\t")) for line in log.read_text().splitlines()]


@pytest.fixture
def fake_slurm(tmp_path, monkeypatch) -> FakeSlurm:
    import os

    bin_dir = tmp_path / "fake_slurm_bin"
    bin_dir.mkdir()
    for name, text in (("sbatch", FAKE_SBATCH), ("squeue", FAKE_LISTER.replace("{name}", "squeue")),
                       ("sacct", FAKE_LISTER.replace("{name}", "sacct"))):
        path = bin_dir / name
        path.write_text(text)
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return FakeSlurm(bin_dir)


CLUSTER_EXECUTOR = """
executors:
  cluster:
    kind: slurm
    setup: |
      echo setting up
    python: python3
    grace_seconds: 120
    max_resubmits: 3
    sbatch:
      account: acct
      partition: gpu
      time: "4:00:00"
      cpus_per_task: 4
"""


@pytest.fixture
def slurm_project(project_dir):
    from labmind.project import load_project

    with open(project_dir / "labmind.yaml", "a", encoding="utf-8") as fh:
        fh.write(CLUSTER_EXECUTOR)
    return load_project(project_dir)
