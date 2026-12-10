import pytest

from labmind.memory.documents import DocumentError, parse_document, render_document
from labmind.memory.index import MemoryIndex, search_project, to_match
from labmind.memory.lint import lint
from labmind.memory.store import MemoryError_, MemoryStore


@pytest.fixture
def store(project):
    return MemoryStore.for_project(project)


def test_document_roundtrip():
    meta = {"type": "lesson", "id": "x", "title": "X", "evidence": ["E001-a", "run:exp/abc-s1"]}
    text = render_document(meta, "## Statement\nDo the thing.\n")
    m, body = parse_document(text)
    assert m == meta and body.strip() == "## Statement\nDo the thing."


def test_new_update_validation(store):
    exp = store.new("experiment", "Deeper network", {"hypothesis": "5 layers beat 4"})
    assert exp.id == "E001-deeper-network"
    assert store.new("experiment", "Wider").id == "E002-wider"
    with pytest.raises(DocumentError, match="use one of"):
        store.update(exp.id, {"status": "done"})
    with pytest.raises(MemoryError_, match="cannot be changed"):
        store.update(exp.id, {"id": "E009"})
    with pytest.raises(DocumentError):
        store.new("lesson", "Bad kind", {"kind": "vibes"})
    with pytest.raises(MemoryError_, match="already exists"):
        store.new("experiment", "Deeper network", doc_id="E001-deeper-network")
    lesson = store.new("lesson", "Use momentum", {"kind": "strategy"})
    updated = store.update(lesson.id, {"status": "supported", "evidence": ["E001-deeper-network"]})
    assert updated.meta["updated"]


def test_lint_evidence_rules(store, project):
    store.new("lesson", "Validated with one", {"kind": "strategy", "status": "hypothesis", "evidence": []})
    doc = store.get("validated-with-one")
    doc.meta["status"] = "validated"
    doc.meta["evidence"] = ["E777-missing"]
    doc.save()
    msgs = [i.message for i in lint(store, project) if i.level == "error"]
    assert any("at least two" in m for m in msgs)
    assert any("unknown experiment 'E777-missing'" in m for m in msgs)
    exp = store.new("experiment", "Thing", {"hypothesis": "h"})
    doc = store.get(exp.id)
    doc.meta.update(status="completed")
    doc.save()
    msgs = [i.message for i in lint(store, project) if i.level == "error"]
    assert "completed experiment needs a result" in msgs and "completed experiment lists no runs" in msgs


def test_search_finds_body_text_and_filters(store, project):
    store.new("lesson", "Learning rate warmup", {"kind": "strategy"},
              body="## Statement\nLinear warmup over 5 epochs stabilises large-batch training.\n")
    store.new("technique", "Batch normalization", body="## Idea\nNormalize activations per mini-batch.\n")
    res = search_project(project, "warmup large batch")
    assert res and res[0]["id"] == "learning-rate-warmup"
    assert all(r["type"] == "technique" for r in search_project(project, "normalize", types=["technique"]))
    assert search_project(project, "nonexistentword") == []
    assert to_match("the and of") == ""
    assert search_project(project, "the and of") == []
    assert to_match('dropout "batch norm" the') == '"batch norm" OR "dropout"'


def test_index_is_incremental(store, project):
    store.new("technique", "Dropout", body="## Idea\nRandomly zero activations.\n")
    index = MemoryIndex.for_project(project)
    try:
        first = index.refresh(store, [project.literature_dir])
        second = index.refresh(store, [project.literature_dir])
    finally:
        index.close()
    assert first["added"] >= 1 and second["added"] == second["updated"] == second["removed"] == 0


def test_promote_and_adopt(store, project, isolated_home):
    store.new("lesson", "Keep data on the GPU", {"kind": "strategy", "status": "supported",
                                                 "evidence": ["E001-x"], "scope": ["tabular"]})
    path = store.promote("keep-data-on-the-gpu")
    assert str(path).startswith(str(isolated_home))
    g = store.get("keep-data-on-the-gpu", "global")
    assert g.meta["origin_project"] == "testproj" and g.meta["evidence"] == ["testproj:E001-x"]
    with pytest.raises(MemoryError_, match="exists in global memory"):
        store.promote("keep-data-on-the-gpu")
    with pytest.raises(MemoryError_, match="only lessons"):
        store.promote(store.new("experiment", "Not promotable").id)


def test_issues_are_numbered_linted_and_shown(store, project):
    from labmind.status import format_status, project_status

    a = store.new("issue", "Minority class recall collapses", {"severity": "medium"})
    assert a.id == "I001-minority-class-recall-collapses" and a.path.parent.name == "issues"
    b = store.new("issue", "Validation loss spikes", {"severity": "low"})
    assert b.id.startswith("I002-")
    exp = store.new("experiment", "Class weights", {"hypothesis": "h", "sources": [a.id, "I099-missing"]})
    store.update(a.id, {"status": "resolved", "evidence": [exp.id]})

    def messages():
        return {(i.level, i.message) for i in lint(store, project)}

    found = messages()
    assert ("error", "status 'resolved' needs the experiment(s) that showed it in 'experiments'") in found
    assert ("error", "sources: unknown issue 'I099-missing'") in found
    assert ("warning", "issue without evidence (runs or experiments where it shows)") in found
    store.update(a.id, {"experiments": [exp.id]})
    assert not any("needs the experiment" in m for _, m in messages())
    with pytest.raises(DocumentError, match="use one of"):
        store.update(b.id, {"status": "fixed"})
    c = store.new("issue", "Calibration drifts", {"severity": "high"})
    st = project_status(project)
    assert [i["id"] for i in st["issues"]] == [c.id, b.id]  # open ones, most severe first
    assert "open issues (2):" in format_status(st)
    assert search_project(project, "minority recall", types=["issue"])[0]["id"] == a.id


def test_fix_workflow_phase_rules_and_status(store, project):
    from labmind.status import format_status, project_status

    issue = store.new("issue", "Edge AUC lags", {"severity": "high", "evidence": ["E001-x"]})
    assert issue.meta["phase"] == "evidence" and issue.meta.get("metric") is None
    with pytest.raises(DocumentError, match="use one of"):
        store.update(issue.id, {"phase": "thinking"})
    with pytest.raises(DocumentError, match="use one of"):
        store.update(issue.id, {"metric_mode": "biggest"})
    with pytest.raises(DocumentError, match="use one of"):
        store.new("experiment", "Bad stage", {"stage": "pilot"})

    def messages():
        return {(i.level, i.message) for i in lint(store, project) if i.path == str(issue.path)}

    assert ("warning", f"no report yet: labmind writeup {issue.id}") in messages()
    store.update(issue.id, {"phase": "testing"})
    assert ("error", "phase 'testing' needs the fix experiments in 'experiments'") in messages()
    screen = store.new("experiment", "Fix A", {"stage": "screening", "hypothesis": "h"})
    store.update(issue.id, {"phase": "done", "experiments": [screen.id], "status": "investigating"})
    found = messages()
    assert ("warning", "phase 'done' but none of its experiments has stage: final") in found
    assert ("warning", "phase 'done' but status is still 'investigating': set resolved, mitigated or wontfix") in found
    final = store.new("experiment", "Final model", {"stage": "final", "hypothesis": "h"})
    store.update(issue.id, {"experiments": [screen.id, final.id], "status": "resolved", "evidence": [screen.id]})
    report = project.reports_dir / issue.path.stem / "README.md"
    report.parent.mkdir(parents=True)
    report.write_text("# report\n")
    assert messages() == set()

    # a resolved issue whose study is still running stays on the status list, with its step
    store.update(issue.id, {"phase": "final"})
    st = project_status(project)
    row = next(i for i in st["issues"] if i["id"] == issue.id)
    assert (row["step"], row["step_name"]) == (5, "final model")
    assert "(step 5/6: final model)" in format_status(st)
    store.update(issue.id, {"phase": "done"})
    assert issue.id not in [i["id"] for i in project_status(project)["issues"]]
