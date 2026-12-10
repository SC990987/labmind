"""Study reports: generated blocks, kept narrative, citations, style checks, the index, and the
comparison helpers they rely on (``compare --also``, queue ``record``)."""

import textwrap

import numpy as np
import pytest

from labmind import report as rpt
from labmind import writeup as wu
from labmind.config import load_config
from labmind.memory.store import MemoryStore, file_stem
from labmind.tracking.run import Run
from labmind.tracking.runs import load_run
from labmind.util import write_json

CARD_BODY = textwrap.dedent("""\
    ## TL;DR

    ## Citation

    ```bibtex
    @article{Liu2018Partial,
      title = {Partial Convolution based Padding},
      author = {Liu, Guilin and Shih, Kevin J. and Wang, Ting-Chun},
      year = {2018},
      eprint = {1811.11718}
    }
    ```
    """)


def make_run(project, exp, width, seed, gain=0.0, edge_gain=0.0, epochs=5):
    """A finished run whose val auc rises with the epoch and whose edge_auc trails it by 0.07 - edge_gain."""
    overrides = [f"experiment.name={exp}", f"model.width={width}"]
    cfg = load_config(project.root / "configs" / "base.yaml", overrides)
    cfg["seed"] = seed
    run = Run.start(cfg, project=project, config_source="configs/base.yaml", overrides=overrides)
    rng = np.random.default_rng(seed * 1000 + width)
    for e in range(1, epochs + 1):
        auc = 0.80 + 0.01 * e + gain + rng.normal(0, 0.002)
        edge = auc - 0.07 + edge_gain + rng.normal(0, 0.003)
        run.log_eval("val", epoch=e, step=e * 10, auc=float(auc), edge_auc=float(edge), loss=float(1 - auc))
    run.finish("completed", summary={"epochs_completed": epochs})
    return run.run_id


@pytest.fixture
def fix_study(project):
    """An issue at step 4: a control and two fixes screened over three seeds, and a final model."""
    store = MemoryStore.for_project(project)
    control = [make_run(project, "screen", 4, s) for s in (1, 2, 3)]
    fix_a = [make_run(project, "screen", 8, s, gain=0.003, edge_gain=0.04) for s in (1, 2, 3)]
    fix_b = [make_run(project, "screen", 16, s, edge_gain=0.005) for s in (1, 2, 3)]
    final = [make_run(project, "final", 8, s, gain=0.004, edge_gain=0.045, epochs=6) for s in (1, 2)]
    store.new("paper", "Partial Convolution based Padding",
              {"authors": ["Guilin Liu", "Kevin J. Shih", "Ting-Chun Wang"], "year": 2018, "version": "v1",
               "source_sha256": "abc"}, doc_id="arxiv:1811.11718", body=CARD_BODY)
    e1 = store.new("experiment", "Control", {"stage": "screening", "hypothesis": "control arm", "runs": control})
    e2 = store.new("experiment", "Wider layers", {"stage": "screening", "baseline": e1.id, "hypothesis": "h",
                                                  "runs": fix_a, "sources": ["arxiv:1811.11718"]})
    e3 = store.new("experiment", "Much wider layers", {"stage": "screening", "baseline": e1.id, "hypothesis": "h",
                                                       "runs": fix_b})
    e4 = store.new("experiment", "Final model", {"stage": "final", "baseline": e1.id, "hypothesis": "h",
                                                 "runs": final})
    issue = store.new("issue", "Edge AUC lags the overall AUC",
                      {"severity": "high", "metric": "edge_auc", "phase": "selection", "status": "investigating",
                       "evidence": [f"run:{control[0]}", e1.id], "experiments": [e1.id, e2.id, e3.id, e4.id],
                       "sources": ["arxiv:1811.11718"]})
    return {"store": store, "issue": issue, "experiments": [e1, e2, e3, e4]}


def report_path(project, doc):
    return project.reports_dir / file_stem(doc.id) / "README.md"


def test_writeup_creates_the_report_and_index(project, fix_study):
    issue = fix_study["issue"]
    res = wu.writeup(project, issue.id, figures=False)
    readme = report_path(project, issue)
    assert res["created"] and readme.is_file()
    text = readme.read_text()
    assert text.startswith(f"# {issue.title}\n")
    for name in ("facts", "evidence", "experiments", "results", "provenance", "references"):
        assert f"<!-- labmind:begin {name} -->" in text and f"<!-- labmind:end {name} -->" in text
    assert "step 4 of 6" in text and "### Screening" in text and "### Final model" in text
    assert "None of the runs in this report has been evaluated on the test set." in text
    assert "edge_auc" in text and "No queue file is recorded for these experiments" in text
    # the final runs share the screening fix's config hash but not its overrides: both rows are listed
    assert "`experiment.name=final` `model.width=8`" in text and "`experiment.name=screen` `model.width=8`" in text
    tables = readme.parent / "tables"
    for stage in ("screening", "final"):
        for ext in ("csv", "md", "tex"):
            assert (tables / f"{stage}.{ext}").is_file()
    assert "\\toprule" in (tables / "screening.tex").read_text()
    assert "Summary" in res["to_write"] and "1. Problem and evidence" in res["to_write"]
    assert "References" not in res["to_write"] and "Reproducibility" not in res["to_write"]
    # the paper the issue relies on is not cited yet; nothing is cited, so there is no BibTeX file
    assert any("arxiv:1811.11718" in c and "does not cite it" in c for c in res["citations"])
    assert "The text cites no papers." in text and not (readme.parent / "references.bib").exists()
    assert res["style"] == []
    index = (project.reports_dir / "README.md").read_text()
    assert issue.id in index and "step 4 of 6 (best fix and memory update)" in index
    assert "The final models" in index


def test_refresh_keeps_the_narrative_and_checks_citations_and_style(project, fix_study):
    issue = fix_study["issue"]
    wu.writeup(project, issue.id, figures=False)
    readme = report_path(project, issue)
    text = readme.read_text()
    start = text.index("## Summary")
    end = text.index("## 1. Problem and evidence")
    summary = ("## Summary\n\nWider layers raise the edge AUC by 0.04 [@Liu2018Partial]; see also "
               "[@Nobody2031Fake] and arxiv:2101.00001. We delve into it — briefly.\n\n**Result:** better.\n\n")
    text = text[:start] + summary + text[end:]
    text = text.replace("<!-- labmind:begin facts -->\n", "<!-- labmind:begin facts -->\nSTALE GENERATED TEXT\n")
    pstart = text.index("<!-- labmind:begin provenance -->")
    pend = text.index("<!-- labmind:end provenance -->") + len("<!-- labmind:end provenance -->")
    text = text[:pstart] + text[pend:]
    readme.write_text(text)

    res = wu.writeup(project, issue.id, figures=False)
    new = readme.read_text()
    assert not res["created"]
    assert "Wider layers raise the edge AUC by 0.04 [@Liu2018Partial]" in new
    assert "STALE GENERATED TEXT" not in new
    assert new.rstrip().endswith("<!-- labmind:end provenance -->")
    assert any("'provenance' block's markers were missing" in w for w in res["warnings"])
    assert "Summary" not in res["to_write"]
    bib = (readme.parent / "references.bib").read_text()
    assert "@article{Liu2018Partial," in bib and "Nobody" not in bib
    assert "The text cites 1 paper" in new and "[arxiv:1811.11718]" in new
    problems = "\n".join(res["citations"])
    assert "[@Nobody2031Fake] is cited but matches no paper card" in problems
    assert "arxiv:2101.00001 is cited but matches no paper card (labmind lit get 2101.00001)" in problems
    assert "does not cite it" not in problems  # the relied-on paper is cited now
    style = "\n".join(res["style"])
    assert "em dash" in style and "('delve')" in style and "bold run-in label" in style


def test_unwritten_sections_and_style_scope():
    text = wu.ISSUE_TEMPLATE.format(title="T")
    todo = wu.unwritten_sections(text)
    assert todo[0] == "Summary" and "7. What changed in memory" in todo
    assert not set(wu.FULLY_GENERATED_SECTIONS) & set(todo)
    assert wu.style_findings(text) == []  # a fresh template has nothing to flag
    written = text.replace("## Summary\n", "## Summary\n\nThe fix raised edge AUC by 0.04 over three seeds.\n", 1)
    assert "Summary" not in wu.unwritten_sections(written)
    assert any("'Summary' is written but still carries its template comment" in f
               for f in wu.style_findings(written))
    ignored = ("## Notes\n\nUse `a — b` in code.\n\n```\nx — y\n```\n\n"
               "<!-- labmind:begin facts -->\nGenerated — text, robust.\n<!-- labmind:end facts -->\n")
    assert wu.style_findings(ignored) == []
    flagged = wu.style_findings("## Notes\n\nA robust, comprehensive result. TODO\n- *Label:* text\n")
    assert sum("avoid list" in f for f in flagged) == 1  # one finding per rule and line
    assert any("placeholder" in f for f in flagged) and any("italic run-in label" in f for f in flagged)


def test_fill_blocks_and_narrative():
    text = "# T\n\nmine\n\n<!-- labmind:begin a -->\nold\n<!-- labmind:end a -->\n\nalso mine\n"
    new, missing = wu.fill_blocks(text, {"a": "new", "b": "added"})
    assert "old" not in new and "new" in new and missing == ["b"]
    assert new.endswith("<!-- labmind:begin b -->\nadded\n<!-- labmind:end b -->\n")
    assert "new" not in wu.narrative(new) and "mine" in wu.narrative(new) and "also mine" in wu.narrative(new)


def test_progress_sentence_and_numbers():
    assert wu.progress_sentence(None) == "" and wu.progress_sentence("bogus") == ""
    s = wu.progress_sentence("testing")
    assert "step 3 of 6" in s and "Steps 1 and 2 are done" in s and "steps 4 to 6 remain" in s
    assert "Step 1 is done (problem and evidence)" in wu.progress_sentence("literature")
    assert "and step 6 remains (final report)." in wu.progress_sentence("final")
    assert wu.progress_sentence("evidence").endswith("final model; final report).")
    assert "final report" in wu.progress_sentence("done")
    assert wu._pm({"n": 3, "mean": 0.877213, "std": 0.000603}) == "0.8772 ± 0.0006"
    assert wu._pm({"n": 3, "mean": 0.5, "std": 0.00003}) == "0.5000 ± 0.000030"
    assert wu._pm({"n": 1, "mean": 0.5, "std": 0.0}) == "0.5000" and wu._pm(None) == "–"
    assert wu._num(float("nan")) == "–" and wu._num(2e-6) == "2.00e-06"
    assert wu.join_words(["a"]) == "a" and wu.join_words(["a", "b"]) == "a and b"
    assert wu.join_words(["a", "b", "c"]) == "a, b, and c"
    assert wu.tex_escape("a_b & 50%") == r"a\_b \& 50\%"


def test_experiment_runs_follow_queue_records(project):
    store = MemoryStore.for_project(project)
    (project.root / "queue").mkdir(exist_ok=True)
    (project.root / "queue" / "q001.yaml").write_text(textwrap.dedent("""\
        name: q001
        runs:
          - config: configs/base.yaml
            seeds: [1, 2]
            overrides: ["experiment.name=screen", "model.width=4"]
            record: E001-control
          - config: configs/base.yaml
            seeds: [1, 2]
            overrides: ["experiment.name=screen", "model.width=8"]
            record: E002
        """))
    for s in (1, 2):
        make_run(project, "screen", 4, s)
        make_run(project, "screen", 8, s, gain=0.01)
    e1 = store.new("experiment", "Control", {"stage": "screening", "queue": "queue/q001.yaml"})
    e2 = store.new("experiment", "Wider", {"stage": "screening", "queue": "queue/q001.yaml", "baseline": e1.id})
    assert wu.find_experiment(store, "E002").id == e2.id and wu.find_experiment(store, "I001") is None
    st = wu.study(project, store, e2)
    assert st["run_sources"][e2.id] == "queue" and st["warnings"] == []
    assert sorted(r.config["model"]["width"] for r in st["runs"][e2.id]) == [8, 8]
    assert sorted(r.config["model"]["width"] for r in st["runs"][e1.id]) == [4, 4]
    res = wu.writeup(project, "E002", figures=False)
    assert res["type"] == "experiment" and res["report"].endswith(f"{file_stem(e2.id)}/README.md")


def test_value_at_selection_and_compare_also(project):
    cfg = load_config(project.root / "configs" / "base.yaml", ["experiment.name=sel"])
    cfg["seed"] = 1
    run = Run.start(cfg, project=project, config_source="configs/base.yaml", overrides=["experiment.name=sel"])
    for e, (auc, edge) in enumerate([(0.70, 0.50), (0.90, 0.60), (0.80, 0.95)], 1):
        run.log_eval("val", epoch=e, step=e, auc=auc, edge_auc=edge)
    run.eval_dir.mkdir(exist_ok=True)
    write_json(run.eval_dir / "val.json", {"auc": 0.9, "calib": 0.12})
    run.finish("completed", summary={"epochs_completed": 3})
    rec = load_run(run.path)
    # read at the epoch where auc is best (epoch 2), not at edge_auc's own best (epoch 3)
    assert rpt.value_at_selection(rec, "edge_auc", "val", "auc", "max") == pytest.approx(0.60)
    assert rpt.value_at_selection(rec, "calib", "val", "auc", "max") == pytest.approx(0.12)  # eval file
    assert rpt.value_at_selection(rec, "missing", "val", "auc", "max") is None

    a = [make_run(project, "cmp", 4, s) for s in (1, 2, 3)]
    b = [make_run(project, "cmp", 8, s, edge_gain=0.05) for s in (1, 2, 3)]
    recs = [load_run(project.runs_dir / rid) for rid in a + b]
    res = rpt.compare_runs(recs, project, also=["edge_auc", "val_edge_auc", "auc"])
    assert res["also"] == ["val_edge_auc"]  # one metric however it is named; the primary is not repeated
    assert all(g["also"]["edge_auc"]["n"] == 3 for g in res["groups"])
    test = res["tests"][0]
    assert test["also"]["edge_auc"]["diff"] == pytest.approx(0.05, abs=0.01)
    out = rpt.format_compare(res)
    assert "val_edge_auc @sel" in out and "@sel: read at the evaluation where" in out


def test_writeup_rejects_other_documents(project, fix_study):
    with pytest.raises(wu.WriteupError, match="is a paper"):
        wu.writeup(project, "arxiv:1811.11718")
    with pytest.raises(wu.WriteupError, match="no project memory document"):
        wu.writeup(project, "I999-nothing")


def test_figures_are_written_and_shown(project, fix_study):
    pytest.importorskip("matplotlib")
    issue = fix_study["issue"]
    res = wu.writeup(project, issue.id, figures=True)
    pngs = [f for f in res["files"] if f.endswith(".png")]
    assert pngs and all(f.replace(".png", ".pdf") in res["files"] for f in pngs)
    text = report_path(project, issue).read_text()
    for f in pngs:
        assert f"figures/{f.rsplit('/', 1)[1]}" in text
    assert not any("not shown in the report" in w or "does not exist" in w for w in res["warnings"])
