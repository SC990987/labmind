import textwrap

from labmind.queue import expand_jobs, load_queue, queue_status, run_queue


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
