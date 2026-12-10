"""Command line: ``labmind <command> ...``.

Each command wraps one function of :mod:`labmind.api`. Text output is compact
(it is read by agents as much as by people); ``--json`` prints the API result.
Errors print one line to stderr and exit 1 (``LABMIND_DEBUG=1`` shows the
traceback).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable

from labmind import __version__, api
from labmind.util import fmt_duration, fmt_float, json_default, table

MEMORY_TYPES = ["paper", "technique", "experiment", "lesson", "playbook", "agenda"]


@dataclass
class Out:
    data: Any
    text: str | None = None
    code: int = 0


class UsageError(ValueError):
    pass


# ---------------------------------------------------------------- helpers
def _clip(text: str | None, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def field_value(text: str) -> Any:
    """Value of a ``key=value`` front-matter assignment.

    Lists and mappings are parsed as YAML (``[E003-depth, run:exp/abc-s1]``);
    ``true``/``false``/``null`` and numbers become typed values; anything else
    stays a string, so prose containing ``: `` is never turned into a mapping.
    """
    s = text.strip()
    if s[:1] in "[{":
        from labmind.config import loads_yaml

        try:
            return loads_yaml(s)
        except Exception:  # noqa: BLE001 - not valid YAML: keep the text
            return text
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none", "~"):
        return None
    for conv in (int, float):
        try:
            return conv(s)
        except ValueError:
            pass
    return text


def parse_assignments(items: list[str] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """``key=value`` (set) and ``key+=value`` (append to a list) assignments."""
    sets: dict[str, Any] = {}
    appends: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise UsageError(f"expected key=value or key+=value, got {item!r}")
        key, _, value = item.partition("=")
        if key.endswith("+"):
            key = key[:-1].strip()
            if not key:
                raise UsageError(f"missing key in {item!r}")
            val = field_value(value)
            appends.setdefault(key, []).extend(val if isinstance(val, list) else [val])
        else:
            key = key.strip()
            if not key:
                raise UsageError(f"missing key in {item!r}")
            sets[key] = field_value(value)
    return sets, appends


def _project_obj(a: argparse.Namespace):
    from labmind.project import find_project, load_project

    return load_project(a.project) if a.project else find_project()


# ---------------------------------------------------------------- project and runs
def cmd_init(a) -> Out:
    res = api.init(a.path, name=a.name, upgrade_agents=a.upgrade_agents, claude=not a.no_claude)
    lines = [f"labmind project '{res['name']}' at {res['root']}"]
    for key in ("created", "updated", "skipped"):
        if res[key]:
            lines.append(f"{key}: " + ", ".join(res[key]))
    if res["created"] and "labmind.yaml" in res["created"]:
        lines.append("next: set train_command and primary_metric in labmind.yaml, describe the task in TASK.md, "
                     "then start your coding agent in this directory")
    return Out(res, "\n".join(lines))


def cmd_status(a) -> Out:
    from labmind.status import format_status

    res = api.status(a.project)
    return Out(res, format_status(res))


def cmd_runs(a) -> Out:
    res = api.runs(a.project, a.selectors, state=a.state)
    rows = [[r["state"], r["run_id"], r["seed"], r["epoch"] if r["epoch"] is not None else "-",
             fmt_float(r["best"]), r["best_epoch"] if r["best_epoch"] is not None else "-",
             fmt_duration(r["active_seconds"]) if r["active_seconds"] else "-", (r["created_at"] or "")[:16]]
            for r in res["runs"]]
    text = table(rows, ["state", "run", "seed", "epoch", f"best {res['metric']}", "@epoch", "active", "created"]) \
        if rows else "no runs"
    return Out(res, text)


def cmd_report(a) -> Out:
    from labmind.report import format_run_report

    res = api.report(a.project, a.selectors or ["latest"])
    text = "\n\n".join(format_run_report(r) for r in res["reports"]) or "no runs selected"
    return Out(res, text)


def cmd_compare(a) -> Out:
    from labmind.report import format_compare

    res = api.compare(a.project, a.selectors, benchmark=a.benchmark, baseline=a.baseline)
    return Out(res, format_compare(res))


def cmd_leaderboard(a) -> Out:
    from labmind.report import format_leaderboard

    res = api.leaderboard(a.project, top=a.top)
    return Out(res, format_leaderboard(res))


def cmd_delong(a) -> Out:
    r = api.delong(a.run_a, a.run_b, split=a.split, project_dir=a.project)
    lo, hi = r["diff"] - 1.959964 * r["se"], r["diff"] + 1.959964 * r["se"]
    text = (f"DeLong paired test on {r['split']}:\n"
            f"  a {r['run_a']}: AUC {r['auc_a']:.5f}\n  b {r['run_b']}: AUC {r['auc_b']:.5f}\n"
            f"  b - a = {r['diff']:+.5f} ± {r['se']:.5f} (95% CI [{lo:+.5f}, {hi:+.5f}]), z {r['z']:.2f}, p {r['p']:.3g}")
    if r["split"] == "test":
        text += "\n  recorded in the test ledger"
    return Out(r, text)


def cmd_ensemble(a) -> Out:
    r = api.ensemble(a.selectors, split=a.split, project_dir=a.project)
    e, v = r["ensemble"], r["vs_best_member"]
    lines = [table([[m["run_id"], f"{m['auc']:.5f}"] for m in r["members"]], ["member", f"{r['split']} AUC"])]
    lines.append(f"ensemble of {r['n_members']} (mean score): AUC {e['auc']:.5f} ± {e['se']:.5f} "
                 f"[{e['ci_low']:.5f}, {e['ci_high']:.5f}]")
    lines.append(f"vs best member {v['run_id']}: {v['diff']:+.5f} ± {v['se']:.5f}, p {v['p']:.3g}")
    if r["split"] == "test":
        lines.append("recorded in the test ledger")
    return Out(r, "\n".join(lines))


# ---------------------------------------------------------------- queues and ledger
def cmd_queue_run(a) -> Out:
    only = [int(x) for x in a.only.split(",")] if a.only else None
    if a.json:
        res = api.queue_run(a.file, dry_run=a.dry_run, retry_failed=a.retry_failed, keep_going=a.keep_going,
                            notify=a.notify, only=only, project_dir=a.project)
        return Out(res, None, res["exit_code"])
    from labmind.queue import run_queue

    code = run_queue(_project_obj(a), a.file, dry_run=a.dry_run, retry_failed=a.retry_failed,
                     keep_going=a.keep_going, notify=a.notify, only=only)
    return Out(None, None, code)


def cmd_queue_status(a) -> Out:
    from labmind.queue import format_queue_status

    res = api.queue_status(a.file, a.project)
    return Out(res, format_queue_status(res))


def cmd_queue_list(a) -> Out:
    res = api.queue_list(a.project)
    rows = []
    for q in res["queues"]:
        if "error" in q:
            rows.append([q["name"], "ERROR: " + _clip(q["error"], 80), "", ""])
        else:
            rem = q["remaining_seconds"]
            rows.append([q["name"], ", ".join(f"{k} {v}" for k, v in sorted(q["counts"].items())),
                         fmt_duration(rem) if rem is not None else "?", _clip(q.get("description"), 60)])
    return Out(res, table(rows, ["queue", "jobs", "left", "description"]) if rows else "no queue files")


def cmd_test_ledger(a) -> Out:
    res = api.test_ledger(a.project)
    rows = [[(e.get("at") or "")[:16], e.get("run_id"), e.get("split"), _clip(e.get("reason"), 40),
             " ".join(f"{k}={fmt_float(v)}" for k, v in (e.get("metrics") or {}).items())] for e in res["entries"]]
    text = table(rows, ["at", "run", "split", "reason", "metrics"]) if rows else "no test-set accesses recorded"
    return Out(res, text + (f"\n{res['count']} accesses" if rows else ""))


# ---------------------------------------------------------------- memory
def cmd_memory_search(a) -> Out:
    from labmind.memory.index import format_results

    res = api.memory_search(" ".join(a.query), types=a.type, scope=a.scope, status=a.status, k=a.k,
                            project_dir=a.project)
    return Out(res, format_results(res["results"], _project_obj(a).root))


def cmd_memory_list(a) -> Out:
    res = api.memory_list(types=a.type, status=a.status, scope=a.scope, project_dir=a.project)
    docs = sorted(res["documents"], key=lambda d: (d["type"], d["scope"], d["id"]))
    rows = [[d["type"], d["status"] or "-", d["scope"], d["id"], _clip(d["title"], 70)] for d in docs]
    return Out(res, table(rows, ["type", "status", "scope", "id", "title"]) if rows else "no documents")


def cmd_memory_show(a) -> Out:
    from labmind.memory.documents import render_document

    res = api.memory_show(a.id, a.project)
    return Out(res, f"# {res['path']} ({res['scope']})\n" + render_document(res["meta"], res["body"]))


def cmd_memory_new(a) -> Out:
    sets, appends = parse_assignments(a.set)
    for key, items in appends.items():
        cur = sets.get(key)
        cur = [] if cur is None else (cur if isinstance(cur, list) else [cur])
        sets[key] = cur + [i for i in items if i not in cur]
    res = api.memory_new(a.type, a.title, sets, scope=a.scope, doc_id=a.id, project_dir=a.project)
    return Out(res, f"created {res['type']} {res['id']}: {res['path']} (fill in the body with your editor)")


def cmd_memory_set(a) -> Out:
    sets, appends = parse_assignments(a.assignments)
    if not sets and not appends:
        raise UsageError("nothing to set: give key=value or key+=value")
    res = api.memory_set(a.id, sets, append=appends, project_dir=a.project)
    changed = ", ".join(f"{k}={json.dumps(res['meta'].get(k), default=json_default)}" for k in [*sets, *appends])
    return Out(res, f"updated {res['id']} ({res['path']}): {changed}")


def cmd_memory_lint(a) -> Out:
    from labmind.memory.lint import Issue, format_issues

    res = api.memory_lint(a.project)
    root = _project_obj(a).root
    return Out(res, format_issues([Issue(**i) for i in res["issues"]], root), 1 if res["errors"] else 0)


def cmd_memory_reindex(a) -> Out:
    res = api.memory_reindex(a.project, rebuild=a.rebuild)
    return Out(res, "index: " + ", ".join(f"{k} {v}" for k, v in res.items()))


def cmd_memory_sync_runs(a) -> Out:
    res = api.memory_sync_runs(a.project)
    return Out(res, f"synced {res['synced']} run records into memory/experiments/runs.jsonl")


def cmd_memory_promote(a) -> Out:
    res = api.memory_promote(a.id, force=a.force, project_dir=a.project)
    return Out(res, f"promoted to {res['promoted']}")


def cmd_memory_adopt(a) -> Out:
    res = api.memory_adopt(a.id, project_dir=a.project)
    return Out(res, f"copied into this project: {res['adopted']}")


# ---------------------------------------------------------------- literature
def cmd_lit_search(a) -> Out:
    res = api.lit_search(" ".join(a.query), n=a.n, categories=a.cat, sort=a.sort, project_dir=a.project)
    lines = [f"{res['total'] if res['total'] is not None else '?'} matches for {res['search_query']}"]
    for i, p in enumerate(res["papers"], 1):
        authors = ", ".join(p["authors"][:3]) + (" et al." if len(p["authors"]) > 3 else "")
        extra = " | ".join(x for x in (p.get("primary_category"), p.get("journal_ref")) if x)
        lines.append(f"{i}. arXiv:{p['versioned_id']} ({p['year']}) {p['title']}")
        lines.append(f"   {authors}" + (f" | {extra}" if extra else ""))
        lines.append("   " + (" ".join(p["summary"].split()) if a.full else _clip(p["summary"], 420)))
    return Out(res, "\n".join(lines))


def cmd_lit_get(a) -> Out:
    res = api.lit_get(a.arxiv_id, make_card=not a.no_card, force=a.force, project_dir=a.project)
    lines = [f"arXiv:{res['versioned_id']} {res['title']} ({res['year']})"
             + (" [from cache]" if res.get("from_cache") else "")]
    lines.append(f"  source: {res.get('source_tex') or res.get('pdf') or res['dir']} ({res.get('kind')})")
    if res.get("card"):
        lines.append(f"  card: {res['card']}" + (" (created; fill it in)" if res.get("card_created") else ""))
    if res["sections"]:
        lines.append("  sections (labmind lit read <id> <number|title>):")
        lines += [f"    {s}" for s in res["sections"]]
    elif res.get("pdf"):
        lines.append("  no LaTeX source: read the PDF directly")
    lines.append(f"  tables: {res['tables']}" + (" (labmind lit tables <id>)" if res["tables"] else ""))
    return Out(res, "\n".join(lines))


def cmd_lit_sections(a) -> Out:
    res = api.lit_sections(a.arxiv_id, a.project)
    rows = [f"{i}. {'  ' * max(s['level'] - 1, 0)}{s['title']}  (lines {s['start_line']}-{s['end_line']})"
            for i, s in enumerate(res["sections"])]
    return Out(res, "\n".join(rows) or "no sections found (PDF only?)")


def cmd_lit_read(a) -> Out:
    res = api.lit_read(a.arxiv_id, a.section, a.project)
    loc = f" (source.tex lines {res['start_line']}-{res['end_line']})" if "start_line" in res else ""
    return Out(res, f"§ {res['title']}{loc}\n\n{res['text']}")


def cmd_lit_tables(a) -> Out:
    res = api.lit_tables(a.arxiv_id, a.project)
    parts = []
    for i, t in enumerate(res["tables"]):
        head = f"[{i}] {t.get('label') or '(no label)'} (source.tex line {t['start_line']})"
        caption = "" if "\\caption" in t["body"] else f": {t['caption']}"
        parts.append(f"{head}{caption}\n{t['body']}")
    return Out(res, "\n\n".join(parts) or "no table environments found")


def _format_cited(res: dict, what: str) -> str:
    q = f" matching {res['query']!r}" if res.get("query") else ""
    lines = [f"{what} of {res['ref']} ({res['source']}): {res['fetched']} fetched, showing {len(res['papers'])}{q}"]
    for i, p in enumerate(res["papers"], 1):
        ident = f"arXiv:{p['arxiv']}" if p.get("arxiv") else (f"doi:{p['doi']}" if p.get("doi") else "")
        venue = f", {p['venue']}" if p.get("venue") else ""
        lines.append(f"{i}. {p.get('title')} ({p.get('year')}{venue}) cited {p.get('citations')} {ident}".rstrip())
        if p.get("abstract"):
            lines.append("   " + _clip(p["abstract"], 300))
    return "\n".join(lines)


def cmd_lit_citations(a) -> Out:
    res = api.lit_citations(a.ref, source=a.source, query=a.query, n=a.n, sort=a.sort, project_dir=a.project)
    return Out(res, _format_cited(res, "citations"))


def cmd_lit_references(a) -> Out:
    res = api.lit_references(a.ref, source=a.source, query=a.query, n=a.n, project_dir=a.project)
    return Out(res, _format_cited(res, "references"))


def cmd_lit_queries(a) -> Out:
    res = api.lit_queries(n=a.n, project_dir=a.project)
    rows = [[(q.get("at") or "")[:16], q.get("kind"), _clip(q.get("query"), 70), len(q.get("results") or [])]
            for q in res["queries"]]
    return Out(res, table(rows, ["at", "kind", "query", "results"]) if rows else "no searches recorded yet")


# ---------------------------------------------------------------- benchmarks and guide
def cmd_benchmarks(a) -> Out:
    from labmind.benchmarks import format_entry

    res = api.benchmarks(a.id, a.project)
    lines = []
    for b in res["benchmarks"]:
        hib = "higher is better" if b.get("higher_is_better", True) else "lower is better"
        lines.append(f"{b.get('id')}: {b.get('title') or ''} [{b.get('metric')} on {b.get('split', 'test')}, {hib}]")
        if b.get("source"):
            lines.append(f"  source: {b['source']}")
        for e in b.get("entries") or []:
            note = f"  ({_clip(e['note'], 90)})" if e.get("note") else ""
            lines.append(f"  {e.get('key')}: {format_entry(e)}{note}")
        lines += [f"  ! {i}" for i in b["issues"]]
    return Out(res, "\n".join(lines) or "no benchmark files in benchmarks/")


def cmd_guide(a) -> Out:
    res = api.guide(a.topic)
    if a.topic is None:
        return Out(res, table([[t["topic"], t["summary"]] for t in res["topics"]], ["topic", "summary"]))
    return Out(res, res["text"].rstrip())


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print the result as JSON")
    common.add_argument("-C", "--project", metavar="DIR",
                        help="project directory (default: nearest labmind.yaml above the working directory)")

    parser = argparse.ArgumentParser(
        prog="labmind",
        description="Agentic ML research: reproducible runs, offline queues, analysis, literature and memory.",
        epilog="Start with `labmind status`; `labmind guide` lists the operating guides.")
    parser.add_argument("--version", action="version", version=f"labmind {__version__}")
    parser.add_argument("--json", dest="g_json", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("-C", "--project", dest="g_project", metavar="DIR", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    def add(parent, name: str, fn: Callable[[argparse.Namespace], Out], help_: str, **kw) -> argparse.ArgumentParser:
        sp = parent.add_parser(name, parents=[common], help=help_, description=help_, **kw)
        sp.set_defaults(handler=fn)
        return sp

    sp = add(sub, "init", cmd_init, "scaffold a labmind project in a directory")
    sp.add_argument("path", nargs="?", default=".")
    sp.add_argument("--name", help="project name (default: directory name)")
    sp.add_argument("--upgrade-agents", action="store_true",
                    help="refresh the generated subagent and workflow files in .claude/")
    sp.add_argument("--no-claude", action="store_true", help="skip CLAUDE.md, AGENTS.md and .claude/")

    add(sub, "status", cmd_status, "where the project stands: runs, queues, best configs, agenda, memory")

    sp = add(sub, "runs", cmd_runs, "list runs")
    sp.add_argument("selectors", nargs="*", help="run ids, experiments, hash prefixes, latest[:N], all")
    sp.add_argument("--state", choices=["running", "completed", "interrupted", "failed", "diverged", "stale"])

    sp = add(sub, "report", cmd_report, "compact report of runs (default: latest)")
    sp.add_argument("selectors", nargs="*")

    sp = add(sub, "compare", cmd_compare, "compare configs (seeds pooled), differing keys, significance")
    sp.add_argument("selectors", nargs="*")
    sp.add_argument("--benchmark", metavar="ID:KEY", help="published entry to compare with")
    sp.add_argument("--baseline", help="group label, config-hash prefix or experiment used as baseline")

    sp = add(sub, "leaderboard", cmd_leaderboard, "best configs by the validation metric")
    sp.add_argument("--top", type=int, default=10)

    sp = add(sub, "delong", cmd_delong, "paired DeLong test of two runs' AUCs from saved scores")
    sp.add_argument("run_a")
    sp.add_argument("run_b")
    sp.add_argument("--split", default="val")

    sp = add(sub, "ensemble", cmd_ensemble, "AUC of the mean score of several runs vs the best member")
    sp.add_argument("selectors", nargs="+")
    sp.add_argument("--split", default="val")

    q = sub.add_parser("queue", help="offline batches of runs").add_subparsers(dest="queue_command",
                                                                               metavar="<run|status|list>")
    sp = add(q, "run", cmd_queue_run, "run a queue file's pending jobs (resumable; Ctrl-C stops cleanly)")
    sp.add_argument("file")
    sp.add_argument("--dry-run", action="store_true", help="print the commands only")
    sp.add_argument("--retry-failed", action="store_true", help="rerun failed and diverged jobs")
    sp.add_argument("--keep-going", action="store_true", help="continue after a failed job")
    sp.add_argument("--notify", action="store_true", help="desktop notification when the queue ends")
    sp.add_argument("--only", metavar="I,J", help="job indices to run")
    sp = add(q, "status", cmd_queue_status, "jobs of a queue file and their states")
    sp.add_argument("file")
    add(q, "list", cmd_queue_list, "all queue files with progress")

    add(sub, "test-ledger", cmd_test_ledger, "every recorded test-set evaluation")

    m = sub.add_parser("memory", help="literature, experimental and procedural memory").add_subparsers(
        dest="memory_command", metavar="<search|list|show|new|set|lint|reindex|sync-runs|promote|adopt>")
    sp = add(m, "search", cmd_memory_search, "search memory and fetched paper sources (BM25)")
    sp.add_argument("query", nargs="+")
    sp.add_argument("--type", action="append", choices=MEMORY_TYPES + ["fulltext"])
    sp.add_argument("--status", action="append")
    sp.add_argument("--scope", choices=["all", "project", "global"], default="all")
    sp.add_argument("-k", type=int, default=10, help="number of results")
    sp = add(m, "list", cmd_memory_list, "list memory documents")
    sp.add_argument("--type", action="append", choices=MEMORY_TYPES)
    sp.add_argument("--status")
    sp.add_argument("--scope", choices=["all", "project", "global"], default="all")
    sp = add(m, "show", cmd_memory_show, "print one document")
    sp.add_argument("id")
    sp = add(m, "new", cmd_memory_new, "create a document from its template")
    sp.add_argument("type", choices=MEMORY_TYPES)
    sp.add_argument("--title", required=True)
    sp.add_argument("--set", action="append", metavar="KEY=VALUE", help="front-matter field (repeatable)")
    sp.add_argument("--id", help="explicit id (default: from the title; experiments are numbered)")
    sp.add_argument("--scope", choices=["project", "global"], default="project")
    sp = add(m, "set", cmd_memory_set, "update front matter: key=value, or key+=value to append to a list")
    sp.add_argument("id")
    sp.add_argument("assignments", nargs="+", metavar="KEY=VALUE")
    add(m, "lint", cmd_memory_lint, "check memory consistency and evidence rules (exit 1 on errors)")
    sp = add(m, "reindex", cmd_memory_reindex, "refresh the search index")
    sp.add_argument("--rebuild", action="store_true", help="drop and rebuild it")
    add(m, "sync-runs", cmd_memory_sync_runs, "rewrite run records from the run directories")
    sp = add(m, "promote", cmd_memory_promote, "copy a lesson/technique/paper/playbook to global memory")
    sp.add_argument("id")
    sp.add_argument("--force", action="store_true", help="overwrite the global copy")
    sp = add(m, "adopt", cmd_memory_adopt, "copy a global document into this project")
    sp.add_argument("id")

    lit = sub.add_parser("lit", help="arXiv search, paper sources, citations").add_subparsers(
        dest="lit_command", metavar="<search|get|sections|read|tables|citations|references|queries>")
    sp = add(lit, "search", cmd_lit_search, "search arXiv (keywords or ti:/abs:/au:/cat: syntax)")
    sp.add_argument("query", nargs="+")
    sp.add_argument("-n", type=int, default=10, help="results (max 100)")
    sp.add_argument("--cat", action="append", help="arXiv category filter, e.g. hep-ex, cs.LG (repeatable)")
    sp.add_argument("--sort", choices=["relevance", "submitted", "updated"], default="relevance")
    sp.add_argument("--full", action="store_true", help="full abstracts")
    sp = add(lit, "get", cmd_lit_get, "fetch a paper's source, index it, create its card")
    sp.add_argument("arxiv_id")
    sp.add_argument("--no-card", action="store_true", help="do not create a paper card")
    sp.add_argument("--force", action="store_true", help="download again")
    sp = add(lit, "sections", cmd_lit_sections, "sections of a fetched paper")
    sp.add_argument("arxiv_id")
    sp = add(lit, "read", cmd_lit_read, "one section of a fetched paper, by number or title")
    sp.add_argument("arxiv_id")
    sp.add_argument("section")
    sp = add(lit, "tables", cmd_lit_tables, "tables of a fetched paper (raw LaTeX)")
    sp.add_argument("arxiv_id")
    for name, fn, what, n in (("citations", cmd_lit_citations, "papers citing a paper", 20),
                              ("references", cmd_lit_references, "papers a paper cites", 50)):
        sp = add(lit, name, fn, what)
        sp.add_argument("ref", help="arXiv id, doi:<doi> or corpusid:<id>")
        sp.add_argument("--query", help="keep papers whose title/abstract mention these words")
        sp.add_argument("--source", choices=["s2", "inspire"], default="s2",
                        help="Semantic Scholar (default) or INSPIRE-HEP")
        sp.add_argument("-n", type=int, default=n)
        if name == "citations":
            sp.add_argument("--sort", choices=["citations", "year"], default="citations")
    sp = add(lit, "queries", cmd_lit_queries, "searches already made in this project")
    sp.add_argument("-n", type=int, default=30)

    sp = add(sub, "benchmarks", cmd_benchmarks, "published results in benchmarks/")
    sp.add_argument("id", nargs="?")

    sp = add(sub, "guide", cmd_guide, "operating guides for agents")
    sp.add_argument("topic", nargs="?")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        # `labmind`, or a command group without its subcommand
        group = {"queue": "queue_command", "memory": "memory_command", "lit": "lit_command"}.get(args.command or "")
        parser.parse_args([args.command, "--help"] if group else ["--help"])
        return 2
    args.json = args.json or args.g_json
    args.project = args.project or args.g_project
    try:
        out = handler(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - one-line errors for agents; LABMIND_DEBUG for tracebacks
        if os.environ.get("LABMIND_DEBUG"):
            raise
        name = type(exc).__name__
        msg = str(exc) or name
        if args.json:
            print(json.dumps({"error": msg, "type": name}))
        print(f"labmind: error: {msg}" if isinstance(exc, (LookupError, ValueError, RuntimeError, OSError))
              else f"labmind: {name}: {msg}", file=sys.stderr)
        return 1
    if args.json:
        if out.data is not None:
            print(json.dumps(out.data, indent=2, default=json_default, ensure_ascii=False))
    elif out.text:
        print(out.text)
    return out.code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
