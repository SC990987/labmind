import json
import os

import pytest

from labmind.config import load_config
from labmind.report import compare_runs, leaderboard, run_report, summarize_curve
from labmind.tracking import ledger
from labmind.tracking.run import Run, RunError, RunFinished, RunLocked, run_location
from labmind.tracking.runs import load_run, parse_metrics, select_runs


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def cfg(project_dir):
    return load_config(project_dir / "configs" / "base.yaml")


def test_run_id_is_deterministic_and_needs_slug(cfg, project):
    exp, name, path = run_location(cfg, project.runs_dir)
    assert exp == "base" and name.endswith("-s0")
    assert run_location({**cfg, "runtime": {"device": "cpu"}}, project.runs_dir) == (exp, name, path)
    with pytest.raises(RunError, match="slug"):
        run_location({**cfg, "experiment": {"name": "Bad Name"}}, project.runs_dir)


def test_lifecycle_resume_and_active_time(cfg, project, monkeypatch):
    clock = Clock()
    monkeypatch.setattr("labmind.tracking.run.time.time", clock)
    run = Run.start(cfg, project=project, config_source="configs/base.yaml")
    assert not run.resumed and (run.path / "config.yaml").is_file()
    run.log("train", epoch=0, step=10, loss=1.0)
    clock.t += 10
    run.heartbeat(force=True, epoch=0, step=10)
    run.finish("interrupted", reason="SIGINT")
    clock.t += 500  # downtime is not compute
    again = Run.start(cfg, project=project)
    assert again.resumed and again.run_id == run.run_id
    assert "stop_reason" not in json.loads((run.path / "summary.json").read_text())
    clock.t += 5
    again.finish("completed", summary={"epochs_completed": 3, "steps": 30})
    rec = load_run(run.path)
    assert rec.state == "completed" and rec.active_seconds == pytest.approx(15.0)
    assert rec.epoch == 3 and rec.step == 30 and rec.status["resumes"] == 1
    done = Run.start(cfg, project=project)
    assert done.completed
    # the run was recorded in experimental memory
    lines = (project.memory_dir / "experiments" / "runs.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["run_id"] == run.run_id


def test_failed_runs_need_explicit_retry(cfg, project):
    run = Run.start(cfg, project=project)
    run.finish("failed", reason="boom")
    with pytest.raises(RunFinished):
        Run.start(cfg, project=project)
    assert Run.start(cfg, project=project, retry_failed=True).resumed


def test_live_lock_and_stale_run(cfg, project):
    run = Run.start(cfg, project=project)
    status = json.loads((run.path / "status.json").read_text())
    status["pid"] = os.getppid()  # a live process that is not us
    (run.path / "status.json").write_text(json.dumps(status))
    with pytest.raises(RunLocked):
        Run.start(cfg, project=project)
    status["pid"] = 999_999_999  # dead process: the run is stale and resumable
    (run.path / "status.json").write_text(json.dumps(status))
    assert load_run(run.path).state == "stale"
    assert Run.start(cfg, project=project).resumed


def test_changed_config_with_same_id_is_refused(cfg, project):
    run = Run.start(cfg, project=project)
    run.finish("interrupted")
    stored = run.path / "config.yaml"
    stored.write_text(stored.read_text().replace("width: 4", "width: 5"))
    with pytest.raises(RunError, match="differs"):
        Run.start(cfg, project=project)


def test_resume_rewinds_metrics(tmp_path):
    lines = [
        {"kind": "train", "step": 10}, {"kind": "eval", "split": "val", "step": 20, "epoch": 1, "auc": 0.7},
        {"kind": "train", "step": 30}, {"kind": "event", "event": "nan", "step": 35},
        {"kind": "event", "event": "resume", "from_step": 20},
        {"kind": "train", "step": 30}, {"kind": "eval", "split": "val", "step": 40, "epoch": 2, "auc": 0.8},
    ]
    p = tmp_path / "metrics.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n{\"kind\": \"tra")  # torn last line
    train, evals, events = parse_metrics(p)
    assert [r["step"] for r in train] == [10, 30]
    assert [r["step"] for r in evals] == [20, 40]
    assert [e["event"] for e in events] == ["resume"]


def test_selectors_reports_and_compare(project, cfg):
    def make(seed, width, aucs):
        c = {**cfg, "seed": seed, "model": {"width": width}}
        r = Run.start(c, project=project, config_source="configs/base.yaml")
        for i, a in enumerate(aucs, 1):
            r.log_eval("val", epoch=i, step=i * 10, auc=a, loss=1 - a)
            r.log("train", epoch=i, step=i * 10, loss=1 - a + 0.01)
        r.finish("completed", summary={"epochs_completed": len(aucs)})
        return r

    a1 = make(1, 4, [0.70, 0.75, 0.76])
    make(2, 4, [0.71, 0.74, 0.77])
    make(1, 8, [0.72, 0.78, 0.80])
    make(2, 8, [0.73, 0.79, 0.81])
    assert len(select_runs(project.runs_dir)) == 4
    assert select_runs(project.runs_dir, [a1.run_id]) == [a1.path]
    assert len(select_runs(project.runs_dir, ["base"])) == 4
    assert len(select_runs(project.runs_dir, ["latest:2"])) == 2
    assert len(select_runs(project.runs_dir, [a1.path.name[:6]])) == 2  # hash prefix = both seeds
    with pytest.raises(LookupError):
        select_runs(project.runs_dir, ["nope"])

    rep = run_report(load_run(a1.path), project)
    assert rep["primary"]["best"] == 0.76 and rep["primary"]["best_epoch"] == 3
    assert rep["key_params"] == {"model.width": 4}

    res = compare_runs([load_run(p) for p in select_runs(project.runs_dir)], project)
    assert [g["differs"] for g in res["groups"]] == [{"model.width": 4}, {"model.width": 8}]
    assert res["tests"][0]["diff"] == pytest.approx(0.805 - 0.765)

    lb = leaderboard(project)
    assert lb["rows"][0]["best"]["mean"] == pytest.approx(0.805)
    ledger.record_access(project, a1.run_id, "test", "final", {"auc": 0.75})
    assert leaderboard(project)["test_accesses_total"] == 1


def test_summarize_curve_trends():
    up = [(i, i * 10, 0.5 + 0.01 * i) for i in range(1, 21)]
    flat = [(i, i * 10, 0.8 + (0.001 if i % 2 else -0.001)) for i in range(1, 21)]
    assert summarize_curve(up)["trend"] == "improving"
    assert summarize_curve(flat)["trend"] == "plateau"
    assert summarize_curve([(i, i, 1.0 - 0.02 * i) for i in range(1, 21)], mode="max")["trend"] == "degrading"
    assert summarize_curve([(1, 1, 0.5)])["trend"] == "too short"
