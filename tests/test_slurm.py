import json
import os
import shlex
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from labmind import cli, slurm
from labmind.config import loads_yaml
from labmind.executors import ExecutorError, configured, resolve_executor, slurm_executor
from labmind.jobs import JobError, list_jobs, submit_job
from labmind.project import Project
from labmind.queue import expand_jobs, load_queue, queue_status, run_queue


def run_cli(capsys, *args):
    code = cli.main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


# ---------------------------------------------------------------- options and configuration
def test_parse_time():
    assert slurm.parse_time("30") == slurm.parse_time(30) == 1800
    assert slurm.parse_time("10:30") == 630
    assert slurm.parse_time("4:00:00") == 14400
    assert slurm.parse_time("2-00") == 172800
    assert slurm.parse_time("1-12:30") == 131400
    assert slurm.parse_time("1-00:00:30") == 86430
    assert slurm.parse_time(None) is None and slurm.parse_time("UNLIMITED") is None
    with pytest.raises(slurm.SlurmError):
        slurm.parse_time("4h")


def test_options_and_yaml_times():
    # YAML 1.1 would read 24:00:00 as 86400, which Slurm takes as 86400 minutes
    assert loads_yaml("time: 24:00:00\nn: 10\nlr: 1e-3") == {"time": "24:00:00", "n": 10, "lr": 1e-3}
    assert slurm.normalize_options({"cpus_per_task": 8, "--mem": "32G", "exclusive": True}) == \
        {"cpus-per-task": 8, "mem": "32G", "exclusive": True}
    assert slurm.merge_options({"a": 1, "b": 2}, {"b": None, "c": False, "d": "x"}) == {"a": 1, "d": "x"}
    assert slurm.sbatch_lines({"exclusive": True, "mem": "8G"}) == ["#SBATCH --exclusive", "#SBATCH --mem=8G"]
    for bad in ({"bad name": 1}, {"mem": [1, 2]}, "time=1"):
        with pytest.raises(slurm.SlurmError):
            slurm.normalize_options(bad)


def test_executor_configuration(slurm_project, project_dir):
    execs = configured(slurm_project)
    assert set(execs) == {"local", "cluster"} and execs["cluster"].sbatch["cpus-per-task"] == 4
    assert execs["cluster"].interpreter == "python3" and execs["local"].interpreter == sys.executable
    assert resolve_executor(slurm_project).name == "local"
    assert resolve_executor(slurm_project, queue={"executor": "cluster"}).name == "cluster"
    assert resolve_executor(slurm_project, "local", {"executor": "cluster"}).name == "local"
    assert slurm_executor(slurm_project).name == "cluster"  # the only Slurm executor
    with pytest.raises(ExecutorError, match="no executor 'gpu'"):
        resolve_executor(slurm_project, "gpu")

    def bad(spec, match):
        with pytest.raises(ExecutorError, match=match):
            configured(Project(project_dir, {"executors": {"x": spec}}))

    bad({"kind": "slurm", "sbach": {}}, "unknown key")
    bad({"sbatch": {}}, "needs kind")
    bad({"kind": "slurm", "grace_seconds": 600, "sbatch": {"time": "10"}}, "shorter than the time limit")
    bad({"kind": "local", "setup": "module load x"}, "apply to slurm")
    with pytest.raises(ExecutorError, match="no Slurm executor"):
        slurm_executor(Project(project_dir, {"name": "plain"}))


# ---------------------------------------------------------------- queues on Slurm
def write_cluster_queue(project_dir, name="qc"):
    path = project_dir / "queue" / f"{name}.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(textwrap.dedent(f"""\
        name: {name}
        executor: cluster
        resources: {{time: "8:00:00"}}
        runs:
          - config: configs/base.yaml
            seeds: [1, 2]
          - config: configs/base.yaml
            seeds: [1]
            overrides: [model.width=8]
            resources: {{mem: 64G, gres: "gpu:a100:1"}}
        """))
    return path


def test_queue_submits_each_run_once(slurm_project, project_dir, fake_slurm, capsys):
    q = write_cluster_queue(project_dir)
    assert run_queue(slurm_project, q) == 0
    calls = fake_slurm.calls()
    assert len(calls) == 3
    jobs = expand_jobs(slurm_project, load_queue(slurm_project, q))
    script = (jobs[2].run_dir / "slurm" / "submit.sbatch").read_text()
    for line in ("#SBATCH --account=acct", "#SBATCH --time=8:00:00", "#SBATCH --mem=64G",
                 "#SBATCH --gres=gpu:a100:1", "#SBATCH --cpus-per-task=4", "#SBATCH --signal=B:USR1@120",
                 f"#SBATCH --output={jobs[2].run_dir}/slurm/%j.out", "echo setting up",
                 f"cd {shlex.quote(str(project_dir))}",
                 "python3 train.py --config configs/base.yaml --seed 1 model.width=8"):
        assert line in script, line
    assert "--mem" not in (jobs[0].run_dir / "slurm" / "submit.sbatch").read_text()  # entry resources stay put
    rec = json.loads((jobs[0].run_dir / "slurm" / "jobs.jsonl").read_text().splitlines()[0])
    assert rec["event"] == "submitted" and rec["job_id"] == calls[0][0] and rec["executor"] == "cluster"
    assert "submitted 3 job(s)" in capsys.readouterr().out

    # Slurm holds them: they show as queued, and running the queue again submits nothing
    fake_slurm.queue({c[0]: "PENDING" for c in calls})
    st = queue_status(slurm_project, q)
    assert st["counts"] == {"queued": 3} and st["jobs"][0]["slurm"] == {"job_id": calls[0][0], "state": "PENDING"}
    assert run_queue(slurm_project, q) == 0 and len(fake_slurm.calls()) == 3

    # one job was cancelled before it started: only that one goes in again
    fake_slurm.queue({calls[0][0]: "PENDING", calls[1][0]: "RUNNING"})
    fake_slurm.acct({calls[2][0]: "CANCELLED by 42"})
    st = queue_status(slurm_project, q)
    assert [j["state"] for j in st["jobs"]] == ["queued", "queued", "pending"]
    assert st["jobs"][2]["slurm"]["state"] == "CANCELLED"
    assert run_queue(slurm_project, q) == 0 and len(fake_slurm.calls()) == 4


def test_dry_run_and_executor_override(slurm_project, project_dir, fake_slurm, capsys):
    q = project_dir / "queue" / "plain.yaml"
    q.parent.mkdir(exist_ok=True)
    q.write_text("runs:\n  - config: configs/base.yaml\n    seeds: [1, 2]\n")
    assert run_queue(slurm_project, q, executor="cluster", dry_run=True) == 0
    out = capsys.readouterr().out
    assert "#SBATCH --partition=gpu" in out and out.count("#!/bin/bash") == 1 and "dry run" in out
    assert fake_slurm.calls() == [] and not (project_dir / "runs").exists()


def test_sbatch_errors_are_reported(slurm_project, project_dir, fake_slurm, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_SBATCH_FAIL", "1")
    q = write_cluster_queue(project_dir)
    assert run_queue(slurm_project, q) == 1
    assert "invalid account" in capsys.readouterr().out
    assert queue_status(slurm_project, q)["counts"] == {"pending": 3}


def test_a_running_slurm_run_counts_as_running_until_its_job_ends(slurm_project, project_dir, fake_slurm):
    q = write_cluster_queue(project_dir)
    run_queue(slurm_project, q, only=[0])
    job = expand_jobs(slurm_project, load_queue(slurm_project, q))[0]
    jid = fake_slurm.calls()[0][0]
    status = {"state": "running", "pid": 1, "host_id": "0000aaaa1111", "slurm_job_id": jid,
              "updated_at": "2000-01-01T00:00:00Z", "epoch": 3}  # an old heartbeat
    (job.run_dir / "status.json").write_text(json.dumps(status))
    fake_slurm.queue({jid: "RUNNING"})
    assert queue_status(slurm_project, q)["jobs"][0]["state"] == "running"  # Slurm knows better than the heartbeat
    fake_slurm.queue({})
    fake_slurm.acct({jid: "NODE_FAIL"})
    assert queue_status(slurm_project, q)["jobs"][0]["state"] == "stale"
    assert run_queue(slurm_project, q, only=[0]) == 0 and len(fake_slurm.calls()) == 2  # resubmitted to resume


# ---------------------------------------------------------------- the run script itself (real bash)
TRAINER = '''
import pathlib, signal, sys, time
marker, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
def stop(signum, frame):
    print("checkpoint saved", flush=True)
    sys.exit(3)
signal.signal(signal.SIGTERM, stop)
print("training", flush=True)
marker.write_text("started")
if mode == "finish":
    sys.exit(0)
for _ in range(600):
    time.sleep(0.05)
'''


def make_script(project_dir, mode, max_resubmits=3):
    run_dir = project_dir / "runs" / "exp" / "abc-s1"
    trainer = project_dir / "trainer.py"
    trainer.write_text(TRAINER)
    script = run_dir / "slurm" / "submit.sbatch"
    text = slurm.render_run_script(
        command=[sys.executable, str(trainer), str(run_dir / "marker"), mode], root=project_dir, run_dir=run_dir,
        script=script, run_id="exp/abc-s1", queue="q", index=0, options={"time": "1:00:00"}, setup="",
        executor="cluster", grace_seconds=60, max_resubmits=max_resubmits)
    script.parent.mkdir(parents=True)
    script.write_text(text)
    return run_dir, script


def start(script, run_dir, wait_for_training=True):
    env = dict(os.environ, SLURM_JOB_ID="500", SLURMD_NODENAME="node7")
    proc = subprocess.Popen(["bash", str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if wait_for_training:
        deadline = time.time() + 30
        while not (run_dir / "marker").exists() and time.time() < deadline:
            time.sleep(0.02)
        assert (run_dir / "marker").exists(), proc.communicate(timeout=5)
    return proc


def events(run_dir):
    return [json.loads(line) for line in (run_dir / "slurm" / "jobs.jsonl").read_text().splitlines()]


def test_run_script_checkpoints_and_resubmits_at_the_time_limit(project_dir, fake_slurm):
    run_dir, script = make_script(project_dir, "train")
    proc = start(script, run_dir)
    proc.send_signal(signal.SIGUSR1)  # what Slurm sends grace_seconds before the limit
    out, err = proc.communicate(timeout=30)
    assert proc.returncode == 3, err
    ev = events(run_dir)
    assert [e["event"] for e in ev] == ["started", "ended", "resubmitted"]
    assert ev[0]["job_id"] == "500" and ev[0]["node"] == "node7" and ev[0]["resubmits"] == 0
    assert ev[1]["exit_code"] == 3 and ev[1]["stop"] == "time_limit"
    (jid, args, inherited_job), = fake_slurm.calls()
    assert ev[2]["next_job_id"] == jid and str(script) in args
    assert inherited_job == "none"  # this job's SLURM_* variables do not leak into the next submission
    log = (run_dir / "stdout.log").read_text()
    assert "Slurm job 500 on node7" in log and "training" in log and "checkpoint saved" in log
    assert f"resubmitted as Slurm job {jid}" in out


def test_run_script_finishes_without_resubmitting(project_dir, fake_slurm):
    run_dir, script = make_script(project_dir, "finish")
    proc = start(script, run_dir, wait_for_training=False)
    proc.communicate(timeout=30)
    assert proc.returncode == 0
    assert [e["event"] for e in events(run_dir)] == ["started", "ended"] and fake_slurm.calls() == []


def test_cancelled_run_script_stops_cleanly_without_resubmitting(project_dir, fake_slurm):
    run_dir, script = make_script(project_dir, "train")
    proc = start(script, run_dir)
    proc.send_signal(signal.SIGTERM)  # scancel
    proc.communicate(timeout=30)
    assert proc.returncode == 3
    assert events(run_dir)[-1]["stop"] == "terminated" and fake_slurm.calls() == []


def test_run_script_respects_the_resubmission_limit(project_dir, fake_slurm):
    from labmind.util import append_jsonl

    run_dir, script = make_script(project_dir, "train", max_resubmits=2)
    append_jsonl(run_dir / "slurm" / "jobs.jsonl", {"event": "submitted", "job_id": "1"})
    for jid in ("2", "3"):
        append_jsonl(run_dir / "slurm" / "jobs.jsonl", {"event": "resubmitted", "next_job_id": jid})
    proc = start(script, run_dir)
    proc.send_signal(signal.SIGUSR1)
    _, err = proc.communicate(timeout=30)
    assert proc.returncode == 3 and "resubmission limit (2) reached" in err and fake_slurm.calls() == []


# ---------------------------------------------------------------- other jobs
def test_job_submit_and_list(slurm_project, project_dir, fake_slurm):
    res = submit_job(slurm_project, ["{python}", "scripts/prep.py", "--out", "data dir"], time="1:00:00",
                     options={"mem": "8G"})
    assert res["submitted"] and res["name"] == "prep" and res["job_id"] == "1000"
    script = (project_dir / res["script"]).read_text()
    for line in ("#SBATCH --time=1:00:00", "#SBATCH --mem=8G", "#SBATCH --account=acct", "#SBATCH --job-name=prep",
                 f"#SBATCH --output={project_dir}/runs/_jobs/prep-%j.out", "echo setting up",
                 "python3 scripts/prep.py --out 'data dir'"):
        assert line in script, line
    assert res["log"] == "runs/_jobs/prep-1000.out"
    fake_slurm.queue({"1000": "RUNNING"})
    listed = list_jobs(slurm_project)
    assert listed["jobs"] == [{"at": listed["jobs"][0]["at"], "job_id": "1000", "kind": "job", "name": "prep",
                               "log": "runs/_jobs/prep-1000.out", "state": "RUNNING"}]
    # queued runs appear too
    run_queue(slurm_project, write_cluster_queue(project_dir), only=[0])
    assert [j["kind"] for j in list_jobs(slurm_project)["jobs"]] == ["job", "run"]


def test_job_dry_run_write_and_errors(slurm_project, project_dir, fake_slurm):
    res = submit_job(slurm_project, ["--", "{python} -m pkg.evaluate && echo done"], dry_run=True)
    assert res["name"] == "evaluate" and "python3 -m pkg.evaluate && echo done" in res["text"]
    res = submit_job(slurm_project, ["echo", "hi"], write="slurm/hi.sbatch", dry_run=True)
    assert (project_dir / "slurm" / "hi.sbatch").is_file() and not res["submitted"]
    assert fake_slurm.calls() == []
    with pytest.raises(ExecutorError, match="no Slurm executor"):
        submit_job(Project(project_dir, {"name": "plain"}), ["echo", "hi"])
    with pytest.raises(JobError, match="no command"):
        submit_job(slurm_project, ["--"])
    with pytest.raises(JobError, match="time limit"):
        submit_job(slurm_project, ["echo"], time="4h")


def test_cli_executors_and_jobs(slurm_project, project_dir, fake_slurm, capsys):
    code, out, _ = run_cli(capsys, "executors")
    assert code == 0 and "cluster" in out and "account=acct" in out and "available on this machine" in out
    code, out, _ = run_cli(capsys, "job", "submit", "--dry-run", "--time", "10", "--sbatch", "exclusive",
                           "--", "echo", "hi")
    assert code == 0 and "#SBATCH --exclusive" in out and "#SBATCH --time=10" in out and "echo hi" in out
    code, out, _ = run_cli(capsys, "job", "list")
    assert code == 0 and "no Slurm jobs" in out
    code, out, _ = run_cli(capsys, "queue", "run", str(write_cluster_queue(project_dir)), "--dry-run")
    assert code == 0 and "#SBATCH --gres" not in out.split("[labmind] #1")[0]
