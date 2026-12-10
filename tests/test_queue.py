import json
import os
import textwrap

import pytest

from labmind.memory.runlog import read_runlog
from labmind.memory.store import MemoryStore
from labmind.queue import QueueError, expand_jobs, format_reset, load_queue, queue_status, reset_queue, run_queue
from labmind.tracking.runs import select_runs
from labmind.util import utcnow_iso


def write_queue(project_dir, name="q1", body=None):
    path = project_dir / "queue" / f"{name}.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(body or textwrap.dedent("""\
        name: q1
        description: two widths, two seeds
        runs:
          - config: configs/base.yaml
            seeds: [1, 2]
          - config: configs/base.yaml
            seeds: [1]
            overrides: [model.width=8]
        """))
    return path


def test_expand_is_deterministic(project, project_dir):
    q = write_queue(project_dir)
    a = [j.run_id for j in expand_jobs(project, load_queue(project, q))]
    b = [j.run_id for j in expand_jobs(project, load_queue(project, q))]
    assert a == b and len(set(a)) == 3
    assert queue_status(project, q)["counts"] == {"pending": 3}


def test_run_queue_is_idempotent(project, project_dir, train_script, capsys):
    q = write_queue(project_dir)
    assert run_queue(project, q) == 0
    st = queue_status(project, q)
    assert st["counts"] == {"completed": 3}
    assert all((project_dir / "runs" / j["run_id"] / "stdout.log").is_file() for j in st["jobs"])
    capsys.readouterr()
    assert run_queue(project, q) == 0
    assert capsys.readouterr().out.count("completed, skipping") == 3
    assert (project_dir / "runs" / "_queue" / "q1.jsonl").is_file()


def test_failures_stop_or_continue(project, project_dir, train_script):
    q = write_queue(project_dir, "q2", textwrap.dedent("""\
        name: q2
        runs:
          - config: configs/base.yaml
            seeds: [5]
            overrides: [train.fail=true]
          - config: configs/base.yaml
            seeds: [6]
        """))
    assert run_queue(project, q) == 1
    assert queue_status(project, q)["counts"] == {"failed": 1, "pending": 1}
    # failed jobs are skipped unless retried; --keep-going runs the rest
    assert run_queue(project, q, keep_going=True) == 0
    assert queue_status(project, q)["counts"] == {"failed": 1, "completed": 1}


def test_dry_run_runs_nothing(project, project_dir, train_script, capsys):
    q = write_queue(project_dir)
    assert run_queue(project, q, dry_run=True) == 0
    assert "train.py --config configs/base.yaml --seed 1" in capsys.readouterr().out
    assert queue_status(project, q)["counts"] == {"pending": 3}


def test_reset_archives_runs_and_their_records(project, project_dir, train_script):
    q = write_queue(project_dir)
    assert run_queue(project, q) == 0
    jobs = queue_status(project, q)["jobs"]
    MemoryStore.for_project(project).new("experiment", "Widths", {"hypothesis": "h", "runs": [jobs[0]["run_id"]]})
    plan = reset_queue(project, q)
    assert not plan["done"] and len(plan["runs"]) == 3 and plan["references"][0]["id"] == "E001-widths"
    assert "add --yes" in format_reset(plan) and queue_status(project, q)["counts"] == {"completed": 3}
    res = reset_queue(project, q, yes=True)
    assert res["done"] and res["records_removed"] == 3 and "starts these runs from scratch" in format_reset(res)
    assert queue_status(project, q)["counts"] == {"pending": 3}
    archive = project_dir / res["archive"]
    assert (archive / jobs[0]["run_id"] / "meta.json").is_file()
    assert len((archive / "runs.jsonl").read_text().splitlines()) == 3
    assert read_runlog(project) == [] and select_runs(project.runs_dir) == []
    assert run_queue(project, q, only=[0]) == 0  # the queue starts over
    assert queue_status(project, q)["counts"] == {"completed": 1, "pending": 2}


def test_reset_refuses_a_live_run(project, project_dir, train_script):
    q = write_queue(project_dir)
    run_queue(project, q, only=[0])
    run_dir = project_dir / "runs" / queue_status(project, q)["jobs"][0]["run_id"]
    status = json.loads((run_dir / "status.json").read_text())
    status.update(state="running", pid=os.getppid(), updated_at=utcnow_iso())
    (run_dir / "status.json").write_text(json.dumps(status))
    with pytest.raises(QueueError, match="active"):
        reset_queue(project, q, yes=True)
    assert run_dir.is_dir()
    assert reset_queue(project, q, only=[1, 2], yes=True)["runs"] == []  # nothing else to move
