import json
import time
from datetime import datetime, timezone

import pytest

from labmind.config import load_config
from labmind.tracking.run import Run, RunLocked
from labmind.tracking.runs import load_run
from labmind.util import host_id

OTHER_HOST = "0000aaaa1111"


@pytest.fixture
def cfg(project_dir):
    return load_config(project_dir / "configs" / "base.yaml")


def set_status(run, **fields):
    path = run.path / "status.json"
    status = json.loads(path.read_text())
    status.update(fields)
    path.write_text(json.dumps(status))


def ago(seconds):
    return datetime.fromtimestamp(time.time() - seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_owner_is_recorded(cfg, project):
    run = Run.start(cfg, project=project)
    status = json.loads((run.path / "status.json").read_text())
    assert status["host_id"] == host_id() and "slurm_job_id" not in status
    assert len(status["host_id"]) == 12  # a hash, not the machine's name


def test_runs_on_another_host_go_by_their_heartbeat(cfg, project):
    run = Run.start(cfg, project=project)
    set_status(run, host_id=OTHER_HOST, pid=999_999_999)  # that pid means nothing on this machine
    assert load_run(run.path).state == "running"
    with pytest.raises(RunLocked, match="another host"):
        Run.start(cfg, project=project)
    set_status(run, updated_at=ago(31 * 60))
    assert load_run(run.path).state == "stale"
    assert Run.start(cfg, project=project).resumed


def test_a_requeued_slurm_job_takes_its_run_over(cfg, project, monkeypatch):
    run = Run.start(cfg, project=project)
    set_status(run, host_id=OTHER_HOST, slurm_job_id="777")
    monkeypatch.setenv("SLURM_JOB_ID", "777")
    monkeypatch.setenv("SLURMD_NODENAME", "node3")
    assert Run.start(cfg, project=project).resumed
    status = json.loads((run.path / "status.json").read_text())
    assert (status["slurm_job_id"], status["slurm_node"], status["host_id"]) == ("777", "node3", host_id())


def test_an_ended_slurm_job_releases_its_run(cfg, project, fake_slurm):
    run = Run.start(cfg, project=project)
    set_status(run, host_id=OTHER_HOST, slurm_job_id="888")  # fresh heartbeat
    fake_slurm.queue({"888": "RUNNING"})
    with pytest.raises(RunLocked, match="Slurm job 888"):
        Run.start(cfg, project=project)
    fake_slurm.queue({})
    fake_slurm.acct({"888": "NODE_FAIL"})
    again = Run.start(cfg, project=project)
    assert again.resumed
    assert "slurm_job_id" not in json.loads((run.path / "status.json").read_text())  # resumed outside Slurm


def test_slurm_allocation_is_recorded(cfg, project, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "gpu")
    monkeypatch.setenv("SLURMD_NODENAME", "n1")
    run = Run.start(cfg, project=project)
    meta = json.loads((run.path / "meta.json").read_text())
    assert meta["env"]["slurm"] == {"job_id": "42", "partition": "gpu"}
    assert json.loads((run.path / "status.json").read_text())["slurm_job_id"] == "42"


def test_status_asks_slurm_about_runs_on_other_hosts(cfg, project, fake_slurm):
    from labmind.status import project_status

    run = Run.start(cfg, project=project)
    set_status(run, host_id=OTHER_HOST, slurm_job_id="901")  # fresh heartbeat from a compute node
    fake_slurm.queue({"901": "RUNNING"})
    assert project_status(project)["runs"] == {"running": 1}
    fake_slurm.queue({})
    fake_slurm.acct({"901": "TIMEOUT"})
    st = project_status(project)
    assert st["runs"] == {"stale": 1} and st["active"][0]["state"] == "stale"
