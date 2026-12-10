"""Published results as machine-readable files, ``benchmarks/<id>.yaml``::

    id: higgs_baldi2014
    title: ...
    source: {arxiv: 1402.4735v2, doi: 10.1038/ncomms5308, code: https://...}
    dataset: higgs
    metric: auc
    split: test                 # the split the published numbers were measured on
    higher_is_better: true
    protocol: {...}             # what a fair comparison has to match
    entries:
      - key: DN/all             # referenced from configs as benchmark: {id, key}
        method: deep network, 4 hidden layers of 300 tanh units
        value: 0.885
        std: 0.002              # null when not reported
        n: 5                    # independent runs behind value/std, null if unknown
        where: Table 1
        quote: "DN & 0.880 (0.001) & 0.800 (<0.001) & 0.885 (0.002)"

A config points at the entry it should be judged against with
``benchmark: {id: higgs_baldi2014, key: DN/all}``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from labmind.config import load_yaml
from labmind.project import Project

REQUIRED = ("id", "metric", "entries")
ENTRY_REQUIRED = ("key", "value")


class BenchmarkError(LookupError):
    pass


def list_benchmarks(project: Project) -> list[dict]:
    out = []
    if project.benchmarks_dir.is_dir():
        for path in sorted(project.benchmarks_dir.glob("*.y*ml")):
            data = load_yaml(path) or {}
            if isinstance(data, dict):
                data.setdefault("id", path.stem)
                data["_path"] = str(path)
                out.append(data)
    return out


def load_benchmark(project: Project, bid: str) -> dict:
    for bm in list_benchmarks(project):
        if bm.get("id") == bid:
            return bm
    raise BenchmarkError(f"no benchmark {bid!r} in {project.benchmarks_dir}")


def parse_ref(ref: Any) -> tuple[str, str | None] | None:
    """``"id:key"`` or ``{"id": ..., "key": ...}`` -> ``(id, key)``."""
    if not ref:
        return None
    if isinstance(ref, dict):
        return (str(ref["id"]), ref.get("key")) if ref.get("id") else None
    text = str(ref)
    if ":" in text:
        bid, key = text.split(":", 1)
        return bid, key or None
    return text, None


def get_entry(bm: dict, key: str) -> dict:
    for entry in bm.get("entries") or []:
        if entry.get("key") == key:
            return entry
    keys = [e.get("key") for e in bm.get("entries") or []]
    raise BenchmarkError(f"benchmark {bm.get('id')!r} has no entry {key!r}; entries: {keys}")


def resolve(project: Project, ref: Any) -> tuple[dict | None, dict | None]:
    parsed = parse_ref(ref)
    if parsed is None:
        return None, None
    bid, key = parsed
    try:
        bm = load_benchmark(project, bid)
    except BenchmarkError:
        return None, None
    if key is None:
        return bm, None
    try:
        return bm, get_entry(bm, key)
    except BenchmarkError:
        return bm, None


def validate(bm: dict) -> list[str]:
    issues = [f"missing '{k}'" for k in REQUIRED if k not in bm]
    seen = set()
    for i, entry in enumerate(bm.get("entries") or []):
        for k in ENTRY_REQUIRED:
            if k not in entry:
                issues.append(f"entry {i}: missing '{k}'")
        key = entry.get("key")
        if key in seen:
            issues.append(f"duplicate entry key {key!r}")
        seen.add(key)
        if not entry.get("where"):
            issues.append(f"entry {key!r}: no 'where' (table/figure) - published numbers need a location")
    return issues


def format_entry(entry: dict) -> str:
    val = entry.get("value")
    std = entry.get("std")
    n = entry.get("n")
    txt = f"{val}"
    if std is not None:
        txt += f" ± {std}"
    if n:
        txt += f" (n={n})"
    if entry.get("where"):
        txt += f" [{entry['where']}]"
    return txt


def benchmark_path(project: Project, bid: str) -> Path:
    return project.benchmarks_dir / f"{bid}.yaml"
