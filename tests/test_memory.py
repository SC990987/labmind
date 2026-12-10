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
