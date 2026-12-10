"""Compact reports over runs. Reading a raw ``metrics.jsonl`` costs thousands of
tokens; these summaries carry what an analysis needs (curve shape, best and
last values, generalization gap, cost, anomalies, comparison with seeds and
published numbers) in a few hundred. Every function returns a dict (for JSON
and MCP tools) and has a ``format_*`` companion that renders text.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable

import numpy as np

from labmind import benchmarks as bmk
from labmind.config import diff_configs, flatten, format_value
from labmind.project import Project
from labmind.stats import compare_to_published, seed_summary, welch_test
from labmind.tracking import ledger
from labmind.tracking.runs import RunRecord, load_run, select_runs
from labmind.util import fmt_duration, fmt_float, fmt_int, table

DEFAULT_KEY_SECTIONS = ("model", "optim", "train", "data", "schedule")


# ---------------------------------------------------------------- curves
def summarize_curve(points: list[tuple[Any, Any, float]], mode: str = "max", tail: int = 10) -> dict:
    """Shape of a learning curve: best/last, a few samples, tail slope and trend."""
    pts = [p for p in points if p[2] is not None and math.isfinite(p[2])]
    if not pts:
        return {}
    xs = [p[0] if p[0] is not None else i for i, p in enumerate(pts)]
    ys = [p[2] for p in pts]
    n = len(ys)
    best_i = int(np.argmax(ys) if mode == "max" else np.argmin(ys))
    idxs = sorted({0, n // 10, n // 4, n // 2, (3 * n) // 4, n - 1})
    out: dict[str, Any] = {
        "n": n,
        "best": ys[best_i],
        "best_epoch": xs[best_i],
        "last": ys[-1],
        "last_epoch": xs[-1],
        "since_best": (xs[-1] - xs[best_i]) if isinstance(xs[-1], (int, float)) else None,
        "samples": [(xs[i], ys[i]) for i in idxs],
    }
    k = min(tail, n)
    if k >= 3:
        x = np.asarray(xs[-k:], dtype=float)
        y = np.asarray(ys[-k:], dtype=float)
        if np.ptp(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            resid = y - (slope * x + intercept)
            noise = float(np.std(resid, ddof=1)) if k > 2 else 0.0
            change = float(slope * np.ptp(x))
            sign = 1.0 if mode == "max" else -1.0
            if abs(change) <= 2 * noise or abs(change) < 1e-12:
                trend = "plateau"
            elif sign * change > 0:
                trend = "improving"
            else:
                trend = "degrading"
            out.update(slope=float(slope), tail_noise=noise, tail_change=change, trend=trend, tail_points=k)
    else:
        out["trend"] = "too short"
    return out


def _key_params(rec: RunRecord, project: Project | None) -> dict[str, Any]:
    flat = flatten({k: v for k, v in rec.config.items() if k in DEFAULT_KEY_SECTIONS})
    keys = project.key_params if project and project.key_params else [
        k for k, v in flat.items() if not isinstance(v, dict)
    ][:16]
    return {k: flat.get(k) for k in keys if k in flat}


def _bench_ref(rec: RunRecord) -> Any:
    return rec.meta.get("benchmark") or rec.config.get("benchmark")


# ---------------------------------------------------------------- one run
def run_report(rec: RunRecord, project: Project | None = None) -> dict:
    metric = project.primary_metric if project else "auc"
    split = project.primary_split if project else "val"
    mode = project.metric_mode if project else "max"
    report: dict[str, Any] = {
        "run_id": rec.run_id,
        "state": rec.state,
        "stop_reason": rec.summary.get("stop_reason") or rec.status.get("reason"),
        "seed": rec.seed,
        "config_hash": rec.config_hash,
        "config_source": rec.meta.get("config_source"),
        "overrides": rec.meta.get("overrides") or [],
        "key_params": _key_params(rec, project),
        "progress": {
            "epoch": rec.epoch,
            "step": rec.step,
            "active_seconds": rec.active_seconds,
            "samples_per_second": rec.samples_per_second(),
            "params": rec.summary.get("params"),
            "device": rec.summary.get("device"),
            "resumes": rec.status.get("resumes", 0),
        },
        "primary": {"metric": f"{split}_{metric}", **summarize_curve(rec.eval_series(metric, split), mode)},
    }
    val_loss = summarize_curve(rec.eval_series("loss", split), "min")
    train_loss = rec.train_series("loss")
    if val_loss:
        report["val_loss"] = val_loss
    if train_loss:
        tail = [v for _, _, v in train_loss[-20:]]
        report["train_loss_last"] = float(np.mean(tail))
        if val_loss:
            report["generalization_gap"] = val_loss["last"] - report["train_loss_last"]
    for name in ("lr", "momentum"):
        series = rec.train_series(name)
        if series:
            report[name] = {"first": series[0][2], "last": series[-1][2]}
    counts: dict[str, int] = defaultdict(int)
    for ev in rec.events:
        counts[ev.get("event", "?")] += 1
    report["events"] = dict(counts)
    evals = rec.eval_files()
    if evals:
        report["eval_files"] = evals
    if project is not None:
        report["test_accesses_run"] = ledger.count_accesses(project, rec.run_id)
        bm, entry = bmk.resolve(project, _bench_ref(rec))
        if bm and entry:
            report["benchmark"] = _bench_compare(bm, entry, [rec], split, metric)
    return report


def _bench_compare(bm: dict, entry: dict, recs: list[RunRecord], split: str, metric: str) -> dict:
    """Compare runs with a published entry: on the benchmark's split if evaluated, else a proxy."""
    bsplit = bm.get("split", "test")
    bmetric = bm.get("metric", metric)
    values = []
    for rec in recs:
        ev = rec.eval_files().get(bsplit)
        if ev and bmetric in ev:
            values.append(float(ev[bmetric]))
    basis = bsplit
    if not values:
        basis = f"{split} (proxy: {bsplit} not evaluated)"
        for rec in recs:
            best = rec.best(bmetric, split, "max" if bm.get("higher_is_better", True) else "min")
            if best:
                values.append(best[0])
    cmp = compare_to_published(values, float(entry["value"]), entry.get("std"), entry.get("n"),
                               higher_is_better=bm.get("higher_is_better", True))
    proxy = basis != bsplit
    if proxy and cmp.get("verdict"):
        cmp["verdict"] += f" [proxy only: {split} vs published {bsplit}; not evidence for a claim]"
    return {"id": bm.get("id"), "key": entry.get("key"), "entry": bmk.format_entry(entry),
            "basis": basis, "proxy": proxy, **cmp}


def format_run_report(rep: dict) -> str:
    lines = []
    head = f"run {rep['run_id']}  [{rep['state']}"
    head += f": {rep['stop_reason']}]" if rep.get("stop_reason") else "]"
    lines.append(head)
    src = rep.get("config_source") or "?"
    ov = " ".join(rep.get("overrides") or [])
    lines.append(f"  config: {src}{(' + ' + ov) if ov else ''}  (hash {rep['config_hash']}, seed {rep['seed']})")
    if rep.get("key_params"):
        kp = "  ".join(f"{k}={format_value(v, 28)}" for k, v in rep["key_params"].items())
        lines.append(f"  params: {kp}")
    p = rep["progress"]
    prog = f"  progress: epoch {p.get('epoch')}  step {fmt_int(p.get('step'))}  active {fmt_duration(p.get('active_seconds'))}"
    if p.get("samples_per_second"):
        prog += f"  {fmt_int(p['samples_per_second'])} samples/s"
    if p.get("params"):
        prog += f"  {fmt_int(p['params'])} weights"
    if p.get("device"):
        prog += f"  on {p['device']}"
    if p.get("resumes"):
        prog += f"  resumed {p['resumes']}x"
    lines.append(prog)
    pr = rep.get("primary") or {}
    if pr.get("n"):
        samples = " ".join(f"ep{e}:{fmt_float(v)}" for e, v in pr.get("samples", []))
        line = (f"  {pr['metric']}: best {fmt_float(pr['best'])} @ep{pr['best_epoch']} | last {fmt_float(pr['last'])}"
                f" | {samples}")
        lines.append(line)
        if pr.get("trend") == "too short":
            lines.append(f"  trend: too few evaluations to tell ({pr['n']})")
        elif "trend" in pr:
            extra = f"  trend(last {pr.get('tail_points', '?')} evals): {pr['trend']}"
            if "slope" in pr:
                extra += f", slope {pr['slope']:+.2e}/epoch vs noise {pr['tail_noise']:.1e}"
            if pr.get("since_best"):
                extra += f", {pr['since_best']} epochs since best"
            lines.append(extra)
    else:
        lines.append(f"  {pr.get('metric', 'metric')}: no evaluations logged yet")
    vl = rep.get("val_loss")
    if vl:
        txt = f"  val loss: best {fmt_float(vl['best'])} @ep{vl['best_epoch']} | last {fmt_float(vl['last'])}"
        if "train_loss_last" in rep:
            txt += f" | train loss {fmt_float(rep['train_loss_last'])} | gap {rep['generalization_gap']:+.4f}"
        lines.append(txt)
    sched = []
    for name in ("lr", "momentum"):
        if name in rep:
            sched.append(f"{name} {fmt_float(rep[name]['first'])} -> {fmt_float(rep[name]['last'])}")
    if sched:
        lines.append("  schedule: " + "; ".join(sched))
    if rep.get("events"):
        lines.append("  events: " + ", ".join(f"{k} x{v}" for k, v in sorted(rep["events"].items())))
    for split, ev in (rep.get("eval_files") or {}).items():
        bits = [f"{k}={fmt_float(v)}" for k, v in ev.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and k in
                ("auc", "auc_se", "accuracy", "log_loss", "discovery_z", "signal_eff_at_bkg_eff_0.1")]
        ck = ev.get("checkpoint")
        lines.append(f"  eval[{split}{(' ' + ck) if ck else ''}]: " + " ".join(bits))
    if "test_accesses_run" in rep:
        lines.append(f"  test-set accesses for this run: {rep['test_accesses_run']}")
    if rep.get("benchmark"):
        lines.append("  " + _format_bench(rep["benchmark"]))
    return "\n".join(lines)


def _format_bench(b: dict) -> str:
    ours = b.get("ours") or {}
    if ours.get("n"):
        ours_txt = f"{fmt_float(ours['mean'])}" + (f" ± {fmt_float(ours['std'])}" if ours.get("n", 0) > 1 else "")
        ours_txt += f" (n={ours['n']})"
    else:
        ours_txt = "no values"
    txt = f"vs {b['id']}:{b['key']} = {b['entry']} | ours on {b['basis']}: {ours_txt}"
    if "diff" in b:
        txt += f" | diff {b['diff']:+.4f}"
    test = b.get("test")
    if test:
        txt += f" (Welch p={test['p']:.3g})"
    return txt + f" -> {b['verdict']}"


# ---------------------------------------------------------------- many runs
def group_by_config(recs: Iterable[RunRecord]) -> list[list[RunRecord]]:
    groups: dict[str, list[RunRecord]] = {}
    for rec in recs:
        groups.setdefault(rec.config_hash, []).append(rec)
    return list(groups.values())


def value_at_selection(rec: RunRecord, metric: str, split: str = "val", primary: str = "auc",
                       mode: str = "max") -> float | None:
    """``metric`` at the evaluation where ``primary`` is best: the checkpoint model selection keeps.

    Reading a secondary metric at its own best epoch would pick a different checkpoint per metric and
    flatter every one of them; this reads all metrics off the one model a run would deliver. Falls back
    to ``eval/<split>.json`` (an evaluation of the saved checkpoint) when the metric is not logged per epoch.
    """
    chosen = None
    for ev in rec.evals:
        if ev.get("split", "val") != split:
            continue
        try:
            p = float(ev[primary])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(p) and (chosen is None or (p > chosen[0] if mode == "max" else p < chosen[0])):
            chosen = (p, ev)
    candidates = [chosen[1]] if chosen is not None else []
    candidates.append(rec.eval_files().get(split) or {})
    for source in candidates:
        if metric in source:
            try:
                value = float(source[metric])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                return value
    return None


def group_values(g: list[RunRecord], metric: str, split: str, mode: str,
                 also: Iterable[str] = ()) -> dict[str, list[float]]:
    """Per-seed values of a config group: the selected (best) primary metric, the extra metrics read at
    that selection, and the primary metric on the test split where it was evaluated."""
    out: dict[str, list[float]] = {"best": [b[0] for b in (r.best(metric, split, mode) for r in g) if b]}
    for m in also:
        out[m] = [v for v in (value_at_selection(r, m, split, metric, mode) for r in g) if v is not None]
    out["test"] = [float(r.eval_files()["test"][metric]) for r in g
                   if "test" in r.eval_files() and metric in r.eval_files()["test"]]
    return out


def compare_runs(recs: list[RunRecord], project: Project | None = None, bench_ref: Any = None,
                 baseline: str | None = None, also: Iterable[str] = ()) -> dict:
    """Group runs by config (seeds pooled), show what differs, test against a baseline.

    ``also`` names further eval metrics (an issue's metric, say), each read at the checkpoint the primary
    metric selects (:func:`value_at_selection`) and tested against the baseline like the primary metric.
    """
    metric = project.primary_metric if project else "auc"
    split = project.primary_split if project else "val"
    mode = project.metric_mode if project else "max"
    # "val_edge_auc" and "edge_auc" name the same metric: eval records keep the split apart
    also = [m[len(split) + 1:] if m and m.startswith(f"{split}_") else m for m in also]
    also = list(dict.fromkeys(m for m in also if m and m != metric))
    groups = group_by_config(recs)
    if not groups:
        return {"groups": []}
    diffs = diff_configs([g[0].config for g in groups]) if len(groups) > 1 else {}
    out_groups = []
    for label_i, g in enumerate(groups):
        vals = group_values(g, metric, split, mode, also)
        bests, tests = vals["best"], vals["test"]
        out_groups.append({
            "label": chr(ord("A") + label_i) if label_i < 26 else str(label_i),
            "config_hash": g[0].config_hash,
            "experiments": sorted({r.experiment for r in g}),
            "runs": [r.run_id for r in g],
            "states": dict(_count(r.state for r in g)),
            "seeds": [r.seed for r in g],
            "best": seed_summary(bests),
            "also": {m: seed_summary(vals[m]) for m in also},
            "test": seed_summary(tests) if tests else None,
            "epochs": [r.epoch for r in g],
            "active_seconds_mean": float(np.mean([r.active_seconds for r in g if r.active_seconds] or [np.nan])),
            "differs": {k: v[label_i] for k, v in diffs.items()},
        })
    base = out_groups[0]
    if baseline:
        for grp in out_groups:
            if grp["label"] == baseline or grp["config_hash"].startswith(baseline) or baseline in grp["experiments"]:
                base = grp
                break
    tests = []
    for grp in out_groups:
        if grp is base or not grp["best"].get("n") or not base["best"].get("n"):
            continue
        t = _difference(base["best"], grp["best"])
        extra = {m: _difference(base["also"][m], grp["also"][m]) for m in also
                 if base["also"][m].get("n") and grp["also"][m].get("n")}
        tests.append({"group": grp["label"], "vs": base["label"], **t, "also": extra})
    result: dict[str, Any] = {"metric": f"{split}_{metric}", "mode": mode, "groups": out_groups,
                              "baseline": base["label"], "tests": tests, "also": [f"{split}_{m}" for m in also]}
    if project is not None and bench_ref:
        bm, entry = bmk.resolve(project, bench_ref)
        if bm and entry:
            result["benchmark"] = [
                {"group": grp["label"], **_bench_compare(bm, entry, [r for r in recs if r.config_hash == grp["config_hash"]], split, metric)}
                for grp in out_groups
            ]
    return result


def _difference(b: dict, o: dict) -> dict[str, Any]:
    """Difference of means o - b; Welch's test when both sides have two or more seeds."""
    if b["n"] > 1 and o["n"] > 1:
        return welch_test(b["mean"], b["std"], b["n"], o["mean"], o["std"], o["n"])
    return {"diff": o["mean"] - b["mean"], "p": None}


def _count(items: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for it in items:
        out[it] += 1
    return out


def _fmt_summary(s: dict | None) -> str:
    if not s or not s.get("n"):
        return "-"
    if s["n"] == 1:
        return fmt_float(s["mean"])
    return f"{fmt_float(s['mean'])} ± {fmt_float(s['std'])}"


def format_compare(res: dict) -> str:
    if not res.get("groups"):
        return "no runs"
    diff_keys: list[str] = []
    for g in res["groups"]:
        for k in g["differs"]:
            if k not in diff_keys:
                diff_keys.append(k)
    also = list(res["groups"][0].get("also", {}))
    split = res["metric"].split("_", 1)[0]
    header = ["grp", "config", "experiment", "n", "states", f"best {res['metric']}"]
    header += [f"{split}_{m} @sel" for m in also] + ["test", "epochs", "time/run"] + diff_keys
    rows = []
    for g in res["groups"]:
        states = ",".join(f"{k}:{v}" for k, v in g["states"].items())
        epochs = [e for e in g["epochs"] if e is not None]
        rows.append([
            g["label"], g["config_hash"][:8], ",".join(g["experiments"])[:28], g["best"].get("n", 0), states,
            _fmt_summary(g["best"])] + [_fmt_summary(g["also"].get(m)) for m in also] + [_fmt_summary(g["test"]),
            f"{min(epochs)}-{max(epochs)}" if epochs and min(epochs) != max(epochs) else (epochs[0] if epochs else "-"),
            fmt_duration(g["active_seconds_mean"]),
        ] + [format_value(g["differs"].get(k), 24) for k in diff_keys])
    lines = [table(rows, header)]
    for t in res.get("tests", []):
        lines.append(f"{t['group']} vs {t['vs']}: {res['metric']} " + _fmt_diff(t))
        for m, d in (t.get("also") or {}).items():
            lines.append(f"{t['group']} vs {t['vs']}: {split}_{m} @sel " + _fmt_diff(d))
    if also:
        lines.append(f"@sel: read at the evaluation where {res['metric']} is best (the checkpoint selection keeps)")
    for b in res.get("benchmark", []) or []:
        lines.append(f"[{b['group']}] " + _format_bench(b))
    return "\n".join(lines)


def _fmt_diff(t: dict) -> str:
    p = t.get("p")
    return f"diff {t['diff']:+.5f}" + (f" (Welch p={p:.3g})" if p is not None else " (single seed: no test)")


def leaderboard(project: Project, top: int = 10, recs: list[RunRecord] | None = None) -> dict:
    metric, split, mode = project.primary_metric, project.primary_split, project.metric_mode
    if recs is None:
        recs = [load_run(p) for p in select_runs(project.runs_dir)]
    rows = []
    for g in group_by_config(recs):
        bests = [b[0] for b in (r.best(metric, split, mode) for r in g) if b]
        if not bests:
            continue
        tests = [float(r.eval_files()["test"][metric]) for r in g
                 if "test" in r.eval_files() and metric in r.eval_files()["test"]]
        rows.append({
            "config_hash": g[0].config_hash,
            "experiments": sorted({r.experiment for r in g}),
            "best": seed_summary(bests),
            "test": seed_summary(tests) if tests else None,
            "test_accesses": sum(ledger.count_accesses(project, r.run_id) for r in g),
            "active_hours": sum((r.active_seconds or 0) for r in g) / 3600.0,
            "states": dict(_count(r.state for r in g)),
            "runs": [r.run_id for r in g],
        })
    rows.sort(key=lambda r: r["best"]["mean"], reverse=(mode == "max"))
    return {"metric": f"{split}_{metric}", "mode": mode, "rows": rows[:top], "total_configs": len(rows),
            "test_accesses_total": ledger.count_accesses(project)}


def format_leaderboard(lb: dict) -> str:
    if not lb["rows"]:
        return "no evaluated runs yet"
    rows = []
    for i, r in enumerate(lb["rows"], 1):
        rows.append([i, ",".join(r["experiments"])[:34], r["config_hash"][:8], r["best"]["n"],
                     _fmt_summary(r["best"]), fmt_float(r["best"].get("max")), _fmt_summary(r["test"]),
                     r["test_accesses"], f"{r['active_hours']:.1f}h"])
    header = ["#", "experiment", "config", "seeds", f"{lb['metric']} (mean±std)", "max", "test", "test looks", "compute"]
    return (table(rows, header)
            + f"\n{lb['total_configs']} configs evaluated; {lb['test_accesses_total']} test-set accesses recorded")
