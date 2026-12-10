"""The programmatic surface of labmind: one function per operation, plain
JSON-serializable dicts in and out.

The CLI is a thin layer over these functions, and anything else that wants
labmind's capabilities (an MCP server, another agent toolkit's tool
wrappers, a notebook, a scheduled job) should call them too. Each takes
``project_dir`` (default: discover from the working directory); none needs
torch. Docstrings are written to double as tool descriptions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np

from labmind import benchmarks as bmk
from labmind import report as rpt
from labmind.project import Project, find_project, load_project


def _project(project_dir: str | Path | None) -> Project:
    return load_project(project_dir) if project_dir else find_project()


# ---------------------------------------------------------------- runs
def status(project_dir: str | Path | None = None) -> dict[str, Any]:
    """Project overview: run states, active runs, recent results, best configs,
    queue progress, memory counts and lint, agenda next steps, test-set accesses."""
    from labmind.status import project_status

    return project_status(_project(project_dir))


def runs(project_dir: str | Path | None = None, selectors: Iterable[str] = (), state: str | None = None) -> dict[str, Any]:
    """List runs (oldest first) with state, epoch, primary metric and cost."""
    from labmind.tracking.runs import load_run, select_runs

    p = _project(project_dir)
    rows = []
    for path in select_runs(p.runs_dir, selectors):
        r = load_run(path)
        if state and r.state != state:
            continue
        best = r.best(p.primary_metric, p.primary_split, p.metric_mode)
        rows.append({"run_id": r.run_id, "state": r.state, "seed": r.seed, "epoch": r.epoch,
                     "best": best[0] if best else None, "best_epoch": best[1] if best else None,
                     "active_seconds": r.active_seconds, "created_at": r.meta.get("created_at"),
                     "config_source": r.meta.get("config_source"), "overrides": r.meta.get("overrides")})
    return {"metric": f"{p.primary_split}_{p.primary_metric}", "runs": rows}


def report(project_dir: str | Path | None = None, selectors: Iterable[str] = ("latest",)) -> dict[str, Any]:
    """Compact report per run: curve shape, best/last, generalization gap, schedule,
    events (resumes, NaNs, early stop), evaluations, test accesses, benchmark comparison."""
    from labmind.tracking.runs import load_run, select_runs

    p = _project(project_dir)
    return {"reports": [rpt.run_report(load_run(path), p) for path in select_runs(p.runs_dir, list(selectors))]}


def compare(project_dir: str | Path | None = None, selectors: Iterable[str] = (), benchmark: str | None = None,
            baseline: str | None = None, also: Iterable[str] = ()) -> dict[str, Any]:
    """Group runs by config (pooling seeds), show only the config keys that differ,
    test each group against a baseline (Welch over seeds) and optionally a published entry.
    ``also``: further eval metrics (such as an issue's metric), read at the checkpoint the
    primary metric selects and tested the same way."""
    from labmind.tracking.runs import load_run, select_runs

    p = _project(project_dir)
    recs = [load_run(path) for path in select_runs(p.runs_dir, list(selectors))]
    return rpt.compare_runs(recs, p, bench_ref=benchmark, baseline=baseline, also=also)


def writeup(doc_ids: Iterable[str] = (), figures: bool = True,
            project_dir: str | Path | None = None) -> dict[str, Any]:
    """Create or refresh paper-ready reports in ``reports/<id>/`` for issues or experiments:
    README.md (the agent's narrative around generated blocks: facts, evidence, experiments,
    results tables, figures, provenance, references), figures (PNG and PDF), tables (CSV,
    Markdown, LaTeX) and references.bib; then the index ``reports/README.md``. No ids refreshes
    every existing report. Each result lists the sections still to write and any warnings."""
    from labmind import writeup as wu

    p = _project(project_dir)
    ids = [i for i in doc_ids if i]
    reports = [wu.writeup(p, i, figures=figures) for i in ids] if ids else wu.writeup_all(p, figures=figures)
    if ids:
        wu.write_index(p)
    return {"reports": reports, "index": p.rel(p.reports_dir / "README.md")}


def leaderboard(project_dir: str | Path | None = None, top: int = 10) -> dict[str, Any]:
    """Best configs by validation metric (mean ± std over seeds), with test results and test-access counts."""
    return rpt.leaderboard(_project(project_dir), top=top)


def _scores(p: Project, selector: str, split: str) -> tuple[str, np.ndarray, np.ndarray]:
    from labmind.tracking.runs import load_run, select_runs

    paths = select_runs(p.runs_dir, [selector])
    if len(paths) != 1:
        raise LookupError(f"{selector!r} must select exactly one run (got {len(paths)})")
    rec = load_run(paths[0], with_metrics=False)
    f = paths[0] / "eval" / f"{split}_scores.npz"
    if not f.is_file():
        raise FileNotFoundError(f"{rec.run_id} has no saved {split} scores ({f.name}); the training/eval code "
                                "writes eval/<split>_scores.npz with arrays y and score")
    data = np.load(f)
    return rec.run_id, np.asarray(data["y"]), np.asarray(data["score"], dtype=np.float64)


def _ledger_if_test(p: Project, split: str, run_ids: list[str], reason: str, metrics: dict) -> None:
    if split == "test":
        from labmind.tracking.ledger import record_access

        for rid in run_ids:
            record_access(p, rid, "test", reason, metrics)


def delong(run_a: str, run_b: str, split: str = "val", project_dir: str | Path | None = None) -> dict[str, Any]:
    """Paired DeLong test of AUC(b) - AUC(a) on the same events, from saved scores.
    A test-split comparison is recorded in the test ledger."""
    from labmind.stats import delong_test

    p = _project(project_dir)
    ida, ya, sa = _scores(p, run_a, split)
    idb, yb, sb = _scores(p, run_b, split)
    if ya.shape != yb.shape or not np.array_equal(ya, yb):
        raise ValueError("the two runs were scored on different events; a paired test needs the same split rows")
    res = {"split": split, "run_a": ida, "run_b": idb, **delong_test(ya, sa, sb)}
    _ledger_if_test(p, split, [ida, idb], "delong comparison", {"diff": res["diff"]})
    return res


def ensemble(selectors: Iterable[str], split: str = "val", project_dir: str | Path | None = None) -> dict[str, Any]:
    """AUC of the average of saved scores over several runs, each member's AUC, and a
    DeLong test of the ensemble against its best member."""
    from labmind.metrics import roc_auc
    from labmind.stats import auc_ci, delong_test
    from labmind.tracking.runs import select_runs

    p = _project(project_dir)
    paths = select_runs(p.runs_dir, list(selectors))
    members = []
    y_ref = None
    total = None
    for path in paths:
        rid, y, s = _scores(p, str(path), split)
        if y_ref is None:
            y_ref = y
        elif not np.array_equal(y, y_ref):
            raise ValueError(f"{rid} was scored on different events")
        members.append({"run_id": rid, "auc": roc_auc(y, s)})
        total = s if total is None else total + s
    if not members:
        raise LookupError("no runs selected")
    avg = total / len(members)
    best = max(members, key=lambda m: m["auc"])
    _, _, best_scores = _scores(p, best["run_id"], split)
    res = {"split": split, "n_members": len(members), "members": members, "ensemble": auc_ci(y_ref, avg),
           "vs_best_member": {"run_id": best["run_id"], **delong_test(y_ref, best_scores, avg)}}
    _ledger_if_test(p, split, [m["run_id"] for m in members], "ensemble evaluation", {"auc": res["ensemble"]["auc"]})
    return res


# ---------------------------------------------------------------- queues and ledger
def queue_status(path: str, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Jobs of a queue file with their states and an estimate of the remaining time."""
    from labmind.queue import queue_status as qs

    return qs(_project(project_dir), path)


def queue_run(path: str, dry_run: bool = False, retry_failed: bool = False, keep_going: bool = False,
              notify: bool = False, only: list[int] | None = None, executor: str | None = None,
              project_dir: str | Path | None = None) -> dict[str, Any]:
    """Run a queue's pending jobs. Local executor: in order, blocking (training output goes to
    stderr and each run's stdout.log); meant for humans and schedulers, since queues take hours.
    Slurm executor: submits one batch job per pending run and returns."""
    import contextlib
    import sys

    from labmind.queue import queue_status as qs
    from labmind.queue import run_queue

    p = _project(project_dir)
    with contextlib.redirect_stdout(sys.stderr):
        code = run_queue(p, path, dry_run=dry_run, retry_failed=retry_failed, keep_going=keep_going,
                         notify=notify, only=only, executor=executor)
    return {"exit_code": code, **qs(p, path)}


def queue_reset(path: str, only: list[int] | None = None, yes: bool = False,
                project_dir: str | Path | None = None) -> dict[str, Any]:
    """Archive the run directories of a queue's jobs (to runs/_archive/<time>-<queue>/) so the
    queue starts from scratch; their records leave memory/experiments/runs.jsonl with them.
    Without ``yes`` only reports what would move. Refuses while a run is running or queued."""
    from labmind.queue import reset_queue

    return reset_queue(_project(project_dir), path, only=only, yes=yes)


def queue_list(project_dir: str | Path | None = None) -> dict[str, Any]:
    """All queue files in the project with job counts per state."""
    from labmind.queue import queue_status as qs

    p = _project(project_dir)
    out = []
    if p.queue_dir.is_dir():
        for q in sorted(p.queue_dir.glob("*.y*ml")):
            try:
                st = qs(p, q)
                out.append({"name": st["name"], "path": st["path"], "counts": st["counts"],
                            "remaining_seconds": st["remaining_seconds"], "description": st["description"]})
            except Exception as exc:  # noqa: BLE001
                out.append({"name": q.stem, "path": p.rel(q), "error": str(exc)})
    return {"queues": out}


# ---------------------------------------------------------------- executors and jobs
def executors(project_dir: str | Path | None = None) -> dict[str, Any]:
    """Executors configured in labmind.yaml (local plus Slurm ones), the default for queues,
    and whether sbatch is available on this machine."""
    from labmind import slurm
    from labmind.executors import configured, default_name

    p = _project(project_dir)
    return {"default": default_name(p), "executors": [e.to_dict() for e in configured(p).values()],
            "sbatch_available": slurm.available()}


def job_submit(command: list[str], executor: str | None = None, name: str | None = None,
               options: dict[str, Any] | None = None, time: str | None = None, write: str | None = None,
               dry_run: bool = False, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Submit a command that is not a queued run (data preparation, evaluation, analysis, a sweep
    driver) as a Slurm job with an executor's environment setup and sbatch options. ``{python}``
    in the command is the executor's interpreter; ``options`` adds or overrides sbatch options;
    ``write`` saves the script at that path (relative to the project); ``dry_run`` does not submit."""
    from labmind.jobs import submit_job

    return submit_job(_project(project_dir), list(command), executor=executor, name=name, options=options,
                      time=time, write=write, dry_run=dry_run)


def job_list(n: int = 20, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Slurm jobs submitted from this project (other jobs, queued runs and their automatic
    resubmissions) with their current states and log files."""
    from labmind.jobs import list_jobs

    return list_jobs(_project(project_dir), n=n)


def test_ledger(project_dir: str | Path | None = None) -> dict[str, Any]:
    """Every recorded test-set evaluation (run, reason, metrics)."""
    from labmind.tracking.ledger import read_ledger

    entries = read_ledger(_project(project_dir))
    return {"count": len(entries), "entries": entries}


# ---------------------------------------------------------------- memory
def memory_search(query: str, types: Iterable[str] | None = None, scope: str = "all",
                  status: Iterable[str] | None = None, k: int = 10, project_dir: str | Path | None = None) -> dict[str, Any]:
    """BM25 search over literature, experimental and procedural memory and fetched paper
    sources. types: paper, technique, experiment, issue, lesson, playbook, agenda, fulltext."""
    from labmind.memory.index import search_project

    p = _project(project_dir)
    return {"query": query, "results": search_project(p, query, types=types, scope=scope, status=status, k=k)}


def memory_list(types: Iterable[str] | None = None, status: str | None = None, scope: str = "all",
                project_dir: str | Path | None = None) -> dict[str, Any]:
    """Memory documents with id, type, status, title, path."""
    from labmind.memory.store import MemoryStore

    p = _project(project_dir)
    docs = []
    for d in MemoryStore.for_project(p).iter_documents(scope, types):
        if status and d.status != status:
            continue
        docs.append({"id": d.id, "type": d.type, "status": d.status, "scope": d.scope, "title": d.title,
                     "path": p.rel(d.path)})
    return {"documents": docs}


def memory_show(doc_id: str, project_dir: str | Path | None = None) -> dict[str, Any]:
    """One memory document: front matter, body and path."""
    from labmind.memory.store import MemoryStore

    p = _project(project_dir)
    d = MemoryStore.for_project(p).get(doc_id)
    if d is None:
        raise LookupError(f"no memory document {doc_id!r}")
    return {"id": d.id, "type": d.type, "scope": d.scope, "path": p.rel(d.path), "meta": d.meta, "body": d.body}


def memory_new(doc_type: str, title: str, fields: dict[str, Any] | None = None, scope: str = "project",
               doc_id: str | None = None, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Create a memory document from its template (paper, technique, experiment, issue, lesson,
    playbook, agenda); returns its id and path for the body to be filled in. Experiments and
    issues are numbered (E004-<slug>, I002-<slug>)."""
    from labmind.memory.store import MemoryStore

    p = _project(project_dir)
    d = MemoryStore.for_project(p).new(doc_type, title, fields, scope=scope, doc_id=doc_id)
    return {"id": d.id, "type": d.type, "scope": d.scope, "path": p.rel(d.path)}


def memory_set(doc_id: str, fields: dict[str, Any] | None = None, append: dict[str, Any] | None = None,
               project_dir: str | Path | None = None) -> dict[str, Any]:
    """Update front-matter fields of a document (e.g. status, result). ``append`` adds
    items to list fields (e.g. evidence) without repeating ones already there."""
    from labmind.memory.store import MemoryStore

    p = _project(project_dir)
    store = MemoryStore.for_project(p)
    updates = dict(fields or {})
    if append:
        doc = store.get(doc_id)
        if doc is None:
            raise LookupError(f"no memory document {doc_id!r}")
        for key, items in append.items():
            current = updates.get(key, doc.meta.get(key))
            current = [] if current is None else (list(current) if isinstance(current, list) else [current])
            for item in items if isinstance(items, list) else [items]:
                if item not in current:
                    current.append(item)
            updates[key] = current
    d = store.update(doc_id, updates)
    return {"id": d.id, "path": p.rel(d.path), "meta": d.meta}


def memory_lint(project_dir: str | Path | None = None) -> dict[str, Any]:
    """Consistency check of the memory (required fields, enums, references, evidence rules)."""
    from labmind.memory.lint import lint
    from labmind.memory.store import MemoryStore

    p = _project(project_dir)
    issues = lint(MemoryStore.for_project(p), p)
    return {"errors": sum(1 for i in issues if i.level == "error"), "issues": [i.to_dict() for i in issues]}


def memory_reindex(project_dir: str | Path | None = None, rebuild: bool = False) -> dict[str, Any]:
    """Refresh (or rebuild) the search index from the memory files and paper sources."""
    from labmind.memory.index import MemoryIndex
    from labmind.memory.store import MemoryStore

    p = _project(project_dir)
    index = MemoryIndex.for_project(p)
    try:
        fn = index.rebuild if rebuild else index.refresh
        return fn(MemoryStore.for_project(p), [p.literature_dir])
    finally:
        index.close()


def memory_sync_runs(project_dir: str | Path | None = None) -> dict[str, Any]:
    """Rewrite experiments/runs.jsonl records for every run directory present."""
    from labmind.memory.runlog import sync_all

    return {"synced": sync_all(_project(project_dir))}


def memory_promote(doc_id: str, force: bool = False, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Copy a project lesson/technique/paper/playbook into global memory for future projects."""
    from labmind.memory.store import MemoryStore

    p = _project(project_dir)
    return {"promoted": str(MemoryStore.for_project(p).promote(doc_id, force=force))}


def memory_adopt(doc_id: str, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Copy a global memory document into this project (to test it here and add evidence)."""
    from labmind.memory.store import MemoryStore

    p = _project(project_dir)
    return {"adopted": p.rel(MemoryStore.for_project(p).copy_into_project(doc_id))}


# ---------------------------------------------------------------- literature
def lit_search(query: str, n: int = 10, categories: Iterable[str] | None = None, sort: str = "relevance",
               project_dir: str | Path | None = None) -> dict[str, Any]:
    """Search arXiv (keywords or field syntax ti:/abs:/au:/cat:). Logged so later sessions
    can see what was already searched."""
    from labmind.literature import arxiv
    from labmind.literature.ingest import log_query

    res = arxiv.search(query, max_results=n, sort_by=sort, categories=list(categories or []) or None)
    papers = [pp.to_dict() for pp in res["papers"]]
    p = find_project(project_dir, required=False) if project_dir is None else load_project(project_dir)
    if p is not None:
        log_query(p, "arxiv", query, [pp["versioned_id"] for pp in papers], categories=list(categories or []))
    return {"query": query, "search_query": res["search_query"], "total": res["total"], "papers": papers}


def lit_get(arxiv_id: str, make_card: bool = True, force: bool = False,
            project_dir: str | Path | None = None) -> dict[str, Any]:
    """Fetch a paper's LaTeX source, index its sections, and create a pre-filled paper card."""
    from labmind.literature.ingest import ingest

    return ingest(_project(project_dir), arxiv_id, make_card=make_card, force=force)


def lit_sections(arxiv_id: str, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Sections of a fetched paper with their line ranges in source.tex."""
    from labmind.literature.ingest import list_sections

    return {"id": arxiv_id, "sections": list_sections(_project(project_dir), arxiv_id)}


def lit_read(arxiv_id: str, section: str, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Text of one section (by number or title) of a fetched paper."""
    from labmind.literature.ingest import read_section

    return {"id": arxiv_id, **read_section(_project(project_dir), arxiv_id, section)}


def lit_tables(arxiv_id: str, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Tables (caption, label, raw LaTeX) of a fetched paper: where published results live."""
    from labmind.literature.ingest import list_tables

    return {"id": arxiv_id, "tables": list_tables(_project(project_dir), arxiv_id)}


def lit_citations(ref: str, source: str = "s2", query: str | None = None, n: int = 20, sort: str = "citations",
                  project_dir: str | Path | None = None) -> dict[str, Any]:
    """Papers citing ``ref`` (follow-ups that may improve on it), filtered by keywords.
    source: s2 (Semantic Scholar) or inspire (INSPIRE-HEP)."""
    from labmind.literature.citations import citations
    from labmind.literature.ingest import log_query

    res = citations(ref, source=source, query=query, n=n, sort=sort)
    p = find_project(project_dir, required=False) if project_dir is None else load_project(project_dir)
    if p is not None:
        log_query(p, f"citations:{source}", f"{ref} {query or ''}".strip(),
                  [x.get("arxiv") or x.get("doi") or x.get("title") for x in res["papers"]])
    return res


def lit_references(ref: str, source: str = "s2", query: str | None = None, n: int = 50,
                   project_dir: str | Path | None = None) -> dict[str, Any]:
    """Papers that ``ref`` cites."""
    from labmind.literature.citations import references

    return references(ref, source=source, query=query, n=n)


def lit_queries(n: int = 30, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Literature searches already made in this project (most recent last), to avoid repeating them."""
    from labmind.literature.ingest import previous_queries

    return {"queries": previous_queries(_project(project_dir), n=n)}


def lit_verify(ids: Iterable[str] = (), report: str | None = None, doi_source: str | None = "s2",
               project_dir: str | Path | None = None) -> dict[str, Any]:
    """Check that paper cards describe real papers: title, authors and year against arXiv, and the DOI
    against Semantic Scholar or INSPIRE-HEP. ``report`` (an issue or experiment id) checks every paper its
    report cites or relies on, and lists citations in its text that match no card. A card whose verdict is
    'fabricated or wrong' must not be cited."""
    from labmind.literature.verify import verify_card
    from labmind.memory.store import MemoryStore

    p = _project(project_dir)
    store = MemoryStore.for_project(p)
    wanted = [i for i in ids if i]
    unresolved: list[str] = []
    if report:
        from labmind import writeup as wu

        doc = store.get(report, "project") or wu.find_experiment(store, report)
        if doc is None or doc.type not in ("issue", "experiment"):
            raise LookupError(f"no issue or experiment {report!r} in project memory")
        from labmind.memory.store import file_stem

        readme = p.reports_dir / file_stem(doc.id) / "README.md"
        text = readme.read_text(encoding="utf-8") if readme.is_file() else ""
        found = wu.collect_citations(p, store, doc, wu.study(p, store, doc), text)
        unresolved = found["unresolved"]
        wanted += [r for r in found["cited"] + found["uncited"] if r not in wanted]
    results = []
    for ref in wanted:
        card = store.get(ref)
        if card is None or card.type != "paper":
            results.append({"id": ref, "title": None, "verdict": "no card",
                            "checks": [{"level": "error", "check": "card", "message": "no paper card with this id"}]})
            continue
        results.append(verify_card(card, doi_source=None if doi_source in (None, "none") else doi_source))
    return {"report": report, "papers": results, "unresolved": unresolved,
            "ok": not unresolved and all(r["verdict"] in ("verified", "check") for r in results)}


def lit_bibtex(ref: str, source: str = "inspire", write: bool = False,
               project_dir: str | Path | None = None) -> dict[str, Any]:
    """BibTeX of a paper from the database authoritative for its field (INSPIRE-HEP for high-energy
    physics, Semantic Scholar otherwise, or arXiv). ``write`` puts it in the paper card's Citation section."""
    from labmind.literature.verify import fetch_bibtex, set_card_bibtex
    from labmind.memory.store import MemoryStore

    p = _project(project_dir)
    store = MemoryStore.for_project(p)
    card = store.get(ref if ":" in ref else f"arxiv:{ref}")
    lookup = ref
    if card is not None and not card.id.lower().startswith("arxiv:") and card.meta.get("doi"):
        lookup = f"doi:{card.meta['doi']}"
    elif card is not None:
        lookup = card.id.split(":", 1)[1]
    text = fetch_bibtex(lookup, source)
    if write:
        if card is None:
            raise LookupError(f"no paper card for {ref}: create it with labmind lit get first")
        set_card_bibtex(card, text, source)
    return {"ref": ref, "source": source, "bibtex": text, "card": p.rel(card.path) if card is not None else None,
            "written": bool(write)}


# ---------------------------------------------------------------- project setup
def init(root: str | Path = ".", name: str | None = None, upgrade_agents: bool = False,
         claude: bool = True) -> dict[str, Any]:
    """Scaffold a labmind project (manifest, TASK.md, memory, agent instructions, subagents,
    workflows). Never overwrites project files; ``upgrade_agents`` refreshes generated agent files."""
    from labmind.init import init_project

    return init_project(root, name=name, upgrade_agents=upgrade_agents, claude=claude)


# ---------------------------------------------------------------- benchmarks and guide
def benchmarks(bid: str | None = None, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Published-result files in benchmarks/ (all, or one by id) with validation issues."""
    p = _project(project_dir)
    items = bmk.list_benchmarks(p) if bid is None else [bmk.load_benchmark(p, bid)]
    return {"benchmarks": [{**{k: v for k, v in b.items() if k != "_path"}, "issues": bmk.validate(b)} for b in items]}


def guide(topic: str | None = None) -> dict[str, Any]:
    """labmind's operating guides for agents (overview, loop, kickoff, literature, experiments,
    analysis, diagnosis, rigor, memory, training-contract, hpc)."""
    from labmind.guide import get_topic, list_topics

    if topic is None:
        return {"topics": list_topics()}
    return {"topic": topic, "text": get_topic(topic)}
