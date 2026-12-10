import json
import os

import pytest

from labmind import cli
from labmind.init import GENERATED_MARK, init_project


def run_cli(capsys, *args):
    code = cli.main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_field_value_parsing():
    assert cli.field_value("supported") == "supported"
    assert cli.field_value("AUC: 0.89 on val") == "AUC: 0.89 on val"  # prose stays prose
    assert cli.field_value("[E003-depth, run:exp/abc-s1]") == ["E003-depth", "run:exp/abc-s1"]
    assert cli.field_value("3") == 3 and cli.field_value("1e-3") == pytest.approx(1e-3)
    assert cli.field_value("true") is True and cli.field_value("null") is None
    assert cli.field_value("[unclosed") == "[unclosed"


def test_parse_assignments():
    sets, appends = cli.parse_assignments(["status=supported", "evidence+=E001-a", "evidence+=[E002-b, E003-c]"])
    assert sets == {"status": "supported"} and appends == {"evidence": ["E001-a", "E002-b", "E003-c"]}
    with pytest.raises(cli.UsageError):
        cli.parse_assignments(["novalue"])


def test_init_scaffold_and_upgrade(tmp_path):
    res = init_project(tmp_path / "p", name="demo")
    root = tmp_path / "p"
    for rel in ("labmind.yaml", "TASK.md", "CLAUDE.md", "memory/agenda.md", "queue/README.md",
                ".claude/agents/ml-engineer.md", ".claude/skills/next/SKILL.md"):
        assert (root / rel).exists(), rel
    assert os.readlink(root / "AGENTS.md") == "CLAUDE.md"
    assert "name: demo" in (root / "labmind.yaml").read_text()
    assert "runs/" in (root / ".gitignore").read_text()
    assert "{{" not in (root / ".claude/agents/ml-engineer.md").read_text()
    assert res["created"]

    agent = root / ".claude/agents/ml-engineer.md"
    custom = root / ".claude/agents/my-own.md"
    agent.write_text(agent.read_text() + "\nMY LOCAL CHANGE\n")
    custom.write_text("hand-written agent without the marker\n")
    (root / "CLAUDE.md").write_text("project-specific instructions\n")
    again = init_project(root, upgrade_agents=True)
    assert ".claude/agents/ml-engineer.md" in again["updated"]
    assert "MY LOCAL CHANGE" not in agent.read_text() and GENERATED_MARK in agent.read_text()
    assert custom.read_text() == "hand-written agent without the marker\n"
    assert (root / "CLAUDE.md").read_text() == "project-specific instructions\n"  # never overwritten
    gi = (root / ".gitignore").read_text()
    assert gi.count("runs/") == 1


def test_cli_end_to_end(project_dir, train_script, capsys, tmp_path):
    (project_dir / "queue").mkdir()
    (project_dir / "queue" / "q.yaml").write_text(
        "name: q\nruns:\n  - config: configs/base.yaml\n    seeds: [1, 2]\n"
        "  - config: configs/base.yaml\n    seeds: [1, 2]\n    overrides: [model.width=16]\n")
    code, out, _ = run_cli(capsys, "queue", "run", "queue/q.yaml")
    assert code == 0 and "completed: 4" in out

    code, out, _ = run_cli(capsys, "status", "--json")
    st = json.loads(out)
    assert code == 0 and st["runs"] == {"completed": 4} and len(st["leaderboard"]) == 2

    code, out, _ = run_cli(capsys, "compare", "base")
    assert code == 0 and "model.width" in out and "Welch" in out

    code, out, _ = run_cli(capsys, "--json", "runs")
    runs = json.loads(out)["runs"]
    assert len(runs) == 4 and all(r["state"] == "completed" and r["epoch"] == 3 for r in runs)

    a, b = runs[0]["run_id"], runs[2]["run_id"]
    code, out, _ = run_cli(capsys, "delong", a, b)
    assert code == 0 and "DeLong" in out
    code, out, _ = run_cli(capsys, "ensemble", "base", "--json")
    assert json.loads(out)["n_members"] == 4

    code, out, _ = run_cli(capsys, "memory", "new", "experiment", "--title", "Width 16",
                           "--set", "hypothesis=width 16 beats 4: p<0.05", "--set", f"runs=[{b}]")
    assert code == 0 and "E001-width-16" in out
    code, out, err = run_cli(capsys, "memory", "set", "E001-width-16", "status=finished")
    assert code == 1 and "use one of" in err
    code, out, _ = run_cli(capsys, "memory", "set", "E001-width-16", "status=completed", "result=supported",
                           f"runs+={runs[3]['run_id']}")
    assert code == 0
    code, out, _ = run_cli(capsys, "memory", "lint")
    assert code == 0 and "no issues" in out
    code, out, _ = run_cli(capsys, "memory", "search", "width")
    assert "E001-width-16" in out

    code, out, err = run_cli(capsys, "report", "no-such-run")
    assert code == 1 and "no run matches" in err
    code, out, _ = run_cli(capsys, "report", "no-such-run", "--json")
    assert json.loads(out)["type"] == "LookupError"
    code, out, _ = run_cli(capsys, "test-ledger")
    assert "no test-set accesses" in out


def test_cli_outside_a_project(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code, _, err = run_cli(capsys, "status")
    assert code == 1 and "labmind.yaml" in err
    code, out, _ = run_cli(capsys, "guide", "rigor")
    assert code == 0 and "test" in out.lower()
