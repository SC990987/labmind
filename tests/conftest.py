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
