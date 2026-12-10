"""Project status: the agent's first call in a session.

One compact page answers "where are we?": what is training, what finished
since last time, the best configs so far, queue progress, the agenda's next
steps, open issues, memory health and how often the test set has been touched.
"""

from __future__ import annotations

import time
from typing import Any

from labmind.memory.documents import ISSUE_PHASES, strip_comments
from labmind.memory.lint import lint
from labmind.memory.store import MemoryStore
from labmind.project import Project
from labmind.queue import queue_status
from labmind.report import leaderboard
from labmind.tracking import ledger
from labmind.tracking.runs import load_run, select_runs
from labmind.util import fmt_duration, fmt_float, parse_iso, table


def _states(recs: list) -> dict[str, str]:
    """Run states, with runs whose Slurm job has ended counted as stale at once
    (the heartbeat alone would take up to 30 minutes to tell)."""
    states = {r.run_id: r.state for r in recs}
    jobs = {r.run_id: str(r.status["slurm_job_id"]) for r in recs
            if states[r.run_id] == "running" and r.status.get("slurm_job_id")}
    if jobs:
        from labmind.slurm import ACTIVE_STATES, job_states

        known = job_states(jobs.values()) or {}
        for run_id, job in jobs.items():
            if job in known and known[job] not in ACTIVE_STATES:
                states[run_id] = "stale"
    return states


def project_status(project: Project) -> dict[str, Any]:
    metric, split, mode = project.primary_metric, project.primary_split, project.metric_mode
    recs = [load_run(p) for p in select_runs(project.runs_dir)]
    state = _states(recs)
    counts: dict[str, int] = {}
    for r in recs:
        counts[state[r.run_id]] = counts.get(state[r.run_id], 0) + 1
    now = time.time()
    active = []
    for r in recs:
        if state[r.run_id] in ("running", "stale"):
            upd = parse_iso(r.status.get("updated_at"))
            last = r.last(metric, split)
            active.append({"run_id": r.run_id, "state": state[r.run_id], "epoch": r.epoch, "step": r.step,
                           "heartbeat_age_s": round(now - upd.timestamp()) if upd else None,
                           "last": last[0] if last else None, "slurm_job_id": r.status.get("slurm_job_id"),
                           "slurm_node": r.status.get("slurm_node")})
    finished = [r for r in recs if state[r.run_id] not in ("running", "stale")]
    finished.sort(key=lambda r: r.status.get("finished_at") or r.status.get("updated_at") or "", reverse=True)
    recent = []
    for r in finished[:6]:
        best = r.best(metric, split, mode)
        recent.append({"run_id": r.run_id, "state": r.state, "finished_at": r.status.get("finished_at"),
                       "best": best[0] if best else None, "epochs": r.epoch, "active_seconds": r.active_seconds,
                       "stop_reason": r.summary.get("stop_reason") or r.status.get("reason")})
    queues = []
    if project.queue_dir.is_dir():
        for q in sorted(project.queue_dir.glob("*.y*ml")):
            try:
                st = queue_status(project, q)
                queues.append({"name": st["name"], "path": st["path"], "counts": st["counts"],
                               "remaining_seconds": st["remaining_seconds"]})
            except Exception as exc:  # noqa: BLE001 - a broken queue file should not hide the rest
                queues.append({"name": q.stem, "path": project.rel(q), "error": str(exc)})
    store = MemoryStore.for_project(project)
    mem: dict[str, dict[str, int]] = {}
    open_issues = []
    for doc in store.iter_documents():
        key = f"{doc.scope}:{doc.type}"
        bucket = mem.setdefault(key, {})
        bucket[doc.status or "-"] = bucket.get(doc.status or "-", 0) + 1
        phase = doc.meta.get("phase")
        # resolved or mitigated at step 4 while its final model (step 5) is still to train or report
        in_progress = doc.status in ("mitigated", "resolved") and phase in ("selection", "final")
        if doc.type == "issue" and doc.scope == "project" and (doc.status in ("open", "investigating") or in_progress):
            step = list(ISSUE_PHASES).index(phase) + 1 if phase in ISSUE_PHASES else None
            open_issues.append({"id": doc.id, "title": doc.title, "status": doc.status,
                                "severity": doc.meta.get("severity"), "phase": phase, "step": step,
                                "step_name": ISSUE_PHASES.get(phase)})
    rank = {"high": 0, "medium": 1, "low": 2}
    open_issues.sort(key=lambda i: (rank.get(str(i["severity"]), 3), i["id"]))
    issues = lint(store, project)
    agenda = store.get("agenda", "project")
    agenda_out = None
    if agenda is not None:
        agenda_out = {"updated": agenda.meta.get("updated"), "path": project.rel(agenda.path)}
        for name in ("In flight", "Next up"):
            text = agenda.section(name)
            if text:
                lines = [ln for ln in strip_comments(text).splitlines() if ln.strip()]
                more = len(lines) - 12
                agenda_out[name] = lines[:12] + ([f"... {more} more line{'s' * (more > 1)} in {agenda_out['path']}"] if more > 0 else [])
    return {
        "project": project.name,
        "root": str(project.root),
        "metric": f"{split}_{metric} ({mode})",
        "runs": counts,
        "active": active,
        "recent": recent,
        "leaderboard": leaderboard(project, top=3, recs=recs)["rows"],
        "queues": queues,
        "memory": mem,
        "issues": open_issues,
        "lint": {"errors": sum(1 for i in issues if i.level == "error"),
                 "warnings": sum(1 for i in issues if i.level == "warning")},
        "agenda": agenda_out,
        "test_accesses": ledger.count_accesses(project),
    }


def format_status(st: dict[str, Any]) -> str:
    lines = [f"project {st['project']}  metric {st['metric']}  runs: "
             + (", ".join(f"{k} {v}" for k, v in sorted(st["runs"].items())) or "none")]
    if st["active"]:
        lines.append("active:")
        for a in st["active"]:
            age = fmt_duration(a["heartbeat_age_s"]) if a["heartbeat_age_s"] is not None else "?"
            where = f"  Slurm job {a['slurm_job_id']}" + (f" on {a['slurm_node']}" if a.get("slurm_node") else "") \
                if a.get("slurm_job_id") else ""
            lines.append(f"  {a['state']:7s} {a['run_id']}  epoch {a['epoch']} step {a['step']}  "
                         f"last {fmt_float(a['last'])}  heartbeat {age} ago{where}")
    if st["recent"]:
        lines.append("recent:")
        lines.append(table([[r["state"], r["run_id"], fmt_float(r["best"]), r["epochs"],
                             fmt_duration(r["active_seconds"]), (r["finished_at"] or "")[:16], r["stop_reason"] or ""]
                            for r in st["recent"]], ["state", "run", "best", "epochs", "active", "finished", "reason"]))
    if st["leaderboard"]:
        lines.append("best configs (validation, mean over seeds):")
        for i, r in enumerate(st["leaderboard"], 1):
            b = r["best"]
            val = fmt_float(b["mean"]) + (f" ± {fmt_float(b['std'])}" if b["n"] > 1 else "")
            test = r["test"]
            ttxt = f"  test {fmt_float(test['mean'])}" if test and test.get("n") else ""
            lines.append(f"  {i}. {','.join(r['experiments'])} [{r['config_hash'][:8]}] {val} (n={b['n']}){ttxt}")
    for q in st["queues"]:
        if "error" in q:
            lines.append(f"queue {q['name']}: ERROR {q['error']}")
        else:
            rem = q["remaining_seconds"]
            lines.append(f"queue {q['name']}: " + ", ".join(f"{k} {v}" for k, v in sorted(q["counts"].items()))
                         + (f"; ~{fmt_duration(rem)} left" if rem else ""))
    if st["memory"]:
        mem = "; ".join(f"{k} " + ",".join(f"{s}:{n}" for s, n in sorted(v.items())) for k, v in sorted(st["memory"].items()))
        lines.append(f"memory: {mem}")
    if st.get("issues"):
        lines.append(f"open issues ({len(st['issues'])}):")
        for i in st["issues"][:8]:
            step = f"  (step {i['step']}/{len(ISSUE_PHASES)}: {i['step_name']})" if i.get("step") else ""
            lines.append(f"  {i['id']} [{i['status']}, {i['severity'] or '-'}] {i['title']}{step}")
        if len(st["issues"]) > 8:
            lines.append(f"  ... {len(st['issues']) - 8} more (labmind memory list --type issue)")
    lint_c = st["lint"]
    if lint_c["errors"] or lint_c["warnings"]:
        lines.append(f"memory lint: {lint_c['errors']} errors, {lint_c['warnings']} warnings (labmind memory lint)")
    lines.append(f"test-set accesses so far: {st['test_accesses']}")
    ag = st.get("agenda")
    if ag:
        for name in ("In flight", "Next up"):
            if ag.get(name):
                lines.append(f"agenda / {name} (updated {ag.get('updated')}):")
                lines += [f"  {ln}" for ln in ag[name]]
    else:
        lines.append("no memory/agenda.md yet")
    return "\n".join(lines)
