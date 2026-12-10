"""Study write-ups: paper-ready Markdown reports with tables, figures and references.

``labmind writeup <id>`` documents an issue or one experiment in
``reports/<id>/``. An issue's report covers the problem seen in the runs,
the fixes tested for it and the final model::

    README.md            the report: the agent's prose around generated blocks
    figures/*.png|pdf    learning curves and comparisons (PNG for Markdown, PDF for LaTeX)
    tables/*.csv|md|tex  results, one row per configuration
    references.bib       BibTeX of the papers cited, taken from their paper cards

``reports/README.md`` indexes all reports. Generated content sits between
``<!-- labmind:begin NAME -->`` and ``<!-- labmind:end NAME -->`` and is
rewritten from the runs and memory on every call. Everything outside the
markers belongs to the agent or a person and is never touched. The numbers
always come from the records, so a report can be refreshed at any time and
stays true.

Each call also checks the hand-written text: sections still to write,
template comments left in written sections, images that do not exist, and
the patterns that ``labmind guide writing`` rules out (em dashes, a list of
words and stock phrases, placeholders, bold run-in labels, curly quotes).
"""

from __future__ import annotations

import csv
import io
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from labmind import __version__
from labmind import report as rpt
from labmind.config import format_value
from labmind.memory.documents import ISSUE_PHASES, Document, strip_comments
from labmind.memory.store import MemoryStore, file_stem
from labmind.project import Project
from labmind.tracking import ledger
from labmind.tracking.runs import RunRecord, iter_run_dirs, load_run
from labmind.util import atomic_write_text, fmt_duration, fmt_float, today

STAGES = ("screening", "confirmation", "final")
STAGE_TITLES = {"screening": "Screening", "confirmation": "Confirmation", "final": "Final model", None: "Results"}
FULLY_GENERATED_SECTIONS = ("Reproducibility", "References")

_BLOCK = re.compile(r"(<!-- labmind:begin (?P<name>[\w-]+) -->\n)(?P<body>.*?)(<!-- labmind:end (?P=name) -->)", re.S)
_IMAGE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_ARXIV_TEXT = re.compile(r"\barxiv:(\d{4}\.\d{4,5}|[a-z][a-z.\-]*/\d{7})(?:v\d+)?", re.I)
_BIBTEX = re.compile(r"```bibtex[ \t]*\n(.*?)```", re.S)
_BIB_KEY = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")
_EXP_ID = re.compile(r"^E\d{3,}")

ISSUE_TEMPLATE = """# {title}

<!-- labmind:begin facts -->
<!-- labmind:end facts -->

## Summary
<!-- Written last, three to six sentences, for a reader who opens nothing else: the problem and its size, its
cause, the fix and the paper it came from, its effect with uncertainty on the issue metric and on the primary
metric, and the final model's result. This paragraph becomes the abstract. Delete this comment when done. -->

## 1. Problem and evidence
<!-- labmind:begin evidence -->
<!-- labmind:end evidence -->

<!-- One to three paragraphs: what goes wrong, where and how much (the measurement, the numbers over seeds, the
analysis script by path), with figures saved in figures/ and shown here as ![caption](figures/<name>.png), then
what the diagnosis checked and ruled out. Delete this comment when done. -->

## 2. Fixes from the literature
<!-- How the search was run (phrasings, sources, citations followed), then a table with one row per candidate
(fix, source with section or table, mechanism it addresses, reported effect and setting, cost, decision) and a
paragraph on why each was tested or set aside. Cite papers as [@BibTeXKey], the key in each paper card's
Citation section. Delete this comment when done. -->

## 3. Experiments
<!-- labmind:begin experiments -->
<!-- labmind:end experiments -->

<!-- The design in one or two paragraphs: the control, what each arm changes, fidelity, seeds, and the decision
rules fixed before the runs, quoted from the experiment records. Delete this comment when done. -->

## 4. Results
<!-- labmind:begin results -->
<!-- labmind:end results -->

<!-- What the numbers show, rule by rule, and the rigor review's verdict with its caveats. Delete this comment
when done. -->

## 5. Best fix and final model
<!-- The fix chosen and why; how it was combined with the best configuration so far; the final runs (seeds,
fidelity); the pre-registered test evaluation and its result; where the final model's checkpoints are. Delete
this comment when done. -->

## 6. Discussion and limitations
<!-- Why the fix works (the mechanism), when it should not be expected to, the largest threat to validity and what
would remove it, open questions. Delete this comment when done. -->

## 7. What changed in memory
<!-- The issue's status, the experiments' verdicts, the lessons and techniques created or updated, and the agenda
decisions, by id. Delete this comment when done. -->

## Reproducibility
<!-- labmind:begin provenance -->
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
<!-- labmind:end references -->
"""

EXPERIMENT_TEMPLATE = """# {title}

<!-- labmind:begin facts -->
<!-- labmind:end facts -->

## Summary
<!-- Three to five sentences: the question, what was run, the result with uncertainty, the conclusion. Delete this
comment when done. -->

## 1. Question and hypothesis
<!-- The hypothesis, why it was expected (cite papers as [@BibTeXKey]), and the decision rule fixed before the
runs. Delete this comment when done. -->

## 2. Method
<!-- Data and splits, model, training protocol, what was varied, seeds, fidelity, compute. Delete this comment
when done. -->

## 3. Experiments
<!-- labmind:begin experiments -->
<!-- labmind:end experiments -->

## 4. Results
<!-- labmind:begin results -->
<!-- labmind:end results -->

<!-- What the numbers show against the decision rule, and the rigor review's verdict. Delete this comment when
done. -->

## 5. Discussion and limitations
<!-- The mechanism, the largest threat to validity and what would remove it, what to try next. Delete this comment
when done. -->

## Reproducibility
<!-- labmind:begin provenance -->
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
<!-- labmind:end references -->
"""

INDEX_TEMPLATE = """# Reports

This folder holds a paper-ready write-up of each study in the project, one folder per issue or experiment. Each
folder has the report (README.md), its figures (PNG for Markdown, PDF for LaTeX), its tables (CSV, Markdown and
LaTeX) and the BibTeX of the papers it cites. `labmind writeup <id>` refreshes the generated parts from the runs
and memory and keeps the rest of the text.

<!-- labmind:begin index -->
<!-- labmind:end index -->
"""


class WriteupError(ValueError):
    pass


# ---------------------------------------------------------------- blocks and checks
def fill_blocks(text: str, blocks: dict[str, str]) -> tuple[str, list[str]]:
    """Replace the content of each generated block. A block whose markers were removed is added back
    at the end. Returns the new text and the names added back."""
    seen: set[str] = set()

    def replace(m: re.Match) -> str:
        name = m.group("name")
        if name not in blocks:
            return m.group(0)
        seen.add(name)
        body = blocks[name].strip("\n")
        return f"{m.group(1)}{body}\n{m.group(4)}" if body else f"{m.group(1)}{m.group(4)}"

    text = _BLOCK.sub(replace, text)
    missing = [name for name in blocks if name not in seen]
    for name in missing:
        text = text.rstrip("\n") + f"\n\n<!-- labmind:begin {name} -->\n{blocks[name].strip()}\n<!-- labmind:end {name} -->\n"
    return text, missing


def narrative(text: str) -> str:
    """The report without its generated blocks: what the agent or a person wrote."""
    return _BLOCK.sub("", text)


def unwritten_sections(text: str) -> list[str]:
    """``##`` sections with no text of their own yet (generated blocks and template comments do not count)."""
    out = []
    parts = re.split(r"^## +(.+?)[ \t]*$", narrative(text), flags=re.M)
    for heading, body in zip(parts[1::2], parts[2::2]):
        if heading.strip() in FULLY_GENERATED_SECTIONS:
            continue
        if not strip_comments(body).strip():
            out.append(heading.strip())
    return out


def check_links(text: str, out_dir: Path) -> list[str]:
    """Images the report shows that do not exist, and figures in figures/ that it never shows."""
    warnings = []
    shown = set()
    for target in _IMAGE.findall(text):
        if re.match(r"^[a-z]+://", target):
            continue
        shown.add(os.path.normpath(target))
        if not (out_dir / target).exists():
            warnings.append(f"the report shows {target}, which does not exist")
    fig_dir = out_dir / "figures"
    if fig_dir.is_dir():
        for p in sorted(fig_dir.glob("*.png")):
            rel = os.path.normpath(os.path.relpath(p, out_dir))
            if rel not in shown:
                warnings.append(f"{rel} is not shown in the report (show it in the text, or delete it)")
    return warnings


# Patterns ruled out by `labmind guide writing`. A match is a prompt to reread the sentence: a word on the list
# is fine as a precise technical term ("robust loss"), and the fix is usually a specific fact, not a synonym.
_AVOID_WORDS = (
    "bolster(?:s|ed|ing)?", "boast(?:s|ed|ing)?", "comprehensive", "crucial(?:ly)?", "cutting-edge", "deep dive",
    "delv(?:e|es|ed|ing)", "dependable", "enduring", "enhanc(?:e|es|ed|ing|ement)", "foster(?:s|ed|ing)?",
    "garner(?:s|ed|ing)?", "groundbreaking", "highlight(?:s|ed|ing)?", "interplay", "intricate", "intricacies",
    "landscape", "leverag(?:e|es|ed|ing)", "meticulous(?:ly)?", "multifaceted", "pivotal", "quietly",
    "robust(?:ly|ness)?", "seamless(?:ly)?", "showcas(?:e|es|ed|ing)", "tapestry", "testament",
    "underscor(?:e|es|ed|ing)", "valuable", "vibrant",
)
_AVOID_PHRASES = (
    r"it is important to (?:note|remember|consider)", r"it is worth noting", r"valuable insights?",
    r"resonates? with", r"plays? an? (?:crucial|pivotal|vital|key) role", r"(?:serves|stands|functions|operates) as",
    r"not only\b.{0,80}\bbut also", r"(?:^|[.!?]\s+)in (?:summary|conclusion)\b",
    r"(?:^|[.!?]\s+)(?:overall|notably|importantly|additionally),", r"this matters because",
    r"a key (?:role|factor|step|insight|component)",
    r", (?:highlighting|underscoring|reflecting|ensuring|contributing to|fostering|showcasing|emphasizing)\b",
    r"let me know", r"i hope this helps", r"(?:^|[.!?]\s+)certainly\b", r"\bas an ai\b", r"knowledge cutoff",
    r"here is (?:the|a|an) (?:revised|updated|draft|new)",
)
_STYLE_RULES: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile("—"), "em dash: rewrite with a comma, colon, semicolon or parentheses"),
    (re.compile("[“”‘’]"), "curly quotation mark: use straight quotes"),
    (re.compile(r"^\s*(?:[-*+]\s+|\d+\.\s+)?(?:\*\*|__)[^*_\n]{1,80}?(?:[:.](?:\*\*|__)|(?:\*\*|__)\s*[:.])"),
     "bold run-in label: use a heading or plain prose"),
    (re.compile(r"^\s*(?:[-*+]\s+)?\*[^*\n]{1,60}?[:.]\*(?!\*)"), "italic run-in label: use a heading or plain prose"),
    (re.compile(r"\b(?:TODO|TBD|FIXME)\b|\[(?:citation needed|insert[^\]]*|tbd)\]", re.I), "placeholder"),
    (re.compile("[\U0001F300-\U0001FAFF✀-➿⭐]"), "emoji or dingbat: use words"),
    (re.compile(r"\b(?:" + "|".join(_AVOID_WORDS) + r")\b", re.I), "word on the avoid list"),
    (re.compile("|".join(f"(?:{p})" for p in _AVOID_PHRASES), re.I), "stock phrase"),
)


def style_findings(text: str, limit: int = 30) -> list[str]:
    """Lines of the hand-written text that break ``labmind guide writing``, and written sections that still
    carry their template comment. Generated blocks, code and link targets are not checked."""
    findings: list[str] = []
    in_block = in_fence = in_comment = False
    section = ""
    has_text: set[str] = set()
    with_comment: list[str] = []
    for no, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("<!-- labmind:begin "):
            in_block = True
            continue
        if stripped.startswith("<!-- labmind:end "):
            in_block = False
            continue
        if in_block:
            continue
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        visible = line
        if in_comment:
            if "-->" not in visible:
                continue
            in_comment = False
            visible = visible.split("-->", 1)[1]
        while "<!--" in visible:
            before, _, after = visible.partition("<!--")
            if section and section not in with_comment:
                with_comment.append(section)
            if "-->" in after:
                visible = before + after.split("-->", 1)[1]
            else:
                visible, in_comment = before, True
        heading = re.match(r"^## +(.+?)\s*$", visible)
        if heading:
            section = heading.group(1)
            continue
        visible = re.sub(r"`[^`]*`", "", visible)
        visible = re.sub(r"\]\([^)]*\)", "]", visible)
        if visible.strip() and not visible.lstrip().startswith("#"):
            has_text.add(section)
        for pattern, message in _STYLE_RULES:
            m = pattern.search(visible)
            if m:
                found = m.group(0).strip(" ,.")
                findings.append(f"line {no}: {message}" + (f" ('{found}')" if "word" in message or "phrase" in message else ""))
    for name in with_comment:
        if name in has_text:
            findings.append(f"section '{name}' is written but still carries its template comment: delete the comment")
    if len(findings) > limit:
        findings = findings[:limit] + [f"... and {len(findings) - limit} more"]
    return findings


# ---------------------------------------------------------------- formatting
def _cell(value: Any, n: int | None = None) -> str:
    text = " ".join(str(value if value is not None else "").split())
    if n and len(text) > n:
        text = text[: n - 1].rstrip() + "…"
    return text.replace("|", "\\|")


def md_table(rows: list[list[Any]], header: list[str], align: str | None = None) -> str:
    align = align or "l" * len(header)
    marks = {"l": ":--", "r": "--:", "c": ":-:"}
    lines = ["| " + " | ".join(_cell(h) for h in header) + " |",
             "| " + " | ".join(marks[a] for a in align) + " |"]
    lines += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _num(x: float, digits: int = 4) -> str:
    """Fixed decimals for values of ordinary size (metrics, losses); scientific notation only far outside it."""
    if x is None or not math.isfinite(x):
        return "–"
    if x != 0 and (abs(x) < 1e-4 or abs(x) >= 1e6):
        return f"{x:.2e}"
    return f"{x:.{digits}f}"


def _pm(summary: dict | None, digits: int = 4) -> str:
    """``mean ± std`` with the std at the mean's precision (a tiny std keeps one significant digit)."""
    if not summary or not summary.get("n"):
        return "–"
    mean = summary["mean"]
    if summary["n"] == 1:
        return _num(mean, digits)
    std = summary["std"]
    text = _num(mean, digits)
    if "e" in text:
        return f"{text} ± {std:.1e}"
    s = f"{std:.{digits}f}"
    if std > 0 and float(s) == 0:
        s = f"{std:.1g}" if std >= 1e-12 else "0"
        s = s if "e" not in s else f"{std:.{digits + 2}f}"
    return f"{text} ± {s}"


def _duration(seconds: float | None) -> str:
    return fmt_duration(seconds) if seconds is not None and math.isfinite(seconds) else "–"


def _p(p: float | None) -> str:
    if p is None:
        return "one seed, no test"
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"


def _delta(t: dict | None) -> str:
    if not t:
        return "–"
    return f"{t['diff']:+.4f} ({_p(t.get('p'))})"


def direction(mode: str) -> str:
    return "lower is better" if str(mode).lower() == "min" else "higher is better"


def join_words(items: list[str]) -> str:
    """``a``, ``a and b``, ``a, b, and c``."""
    items = [i for i in items if i]
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(text: Any) -> str:
    return "".join(_TEX_SPECIAL.get(ch, ch) for ch in str(text))


def _short(doc_id: str) -> str:
    return doc_id.split("-", 1)[0] if _EXP_ID.match(doc_id) else doc_id


def _clip(text: Any, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _rel(path: Path, out_dir: Path) -> str:
    return os.path.relpath(path, out_dir).replace(os.sep, "/")


# ---------------------------------------------------------------- the study: experiments, runs, comparisons
class _Runs:
    """Run directories by id, loaded on demand."""

    def __init__(self, project: Project):
        self.paths = {f"{p.parent.name}/{p.name}": p for p in iter_run_dirs(project.runs_dir)}
        self.cache: dict[str, RunRecord] = {}

    def get(self, run_id: str) -> RunRecord | None:
        run_id = run_id[4:] if run_id.startswith("run:") else run_id
        if run_id not in self.cache:
            path = self.paths.get(run_id)
            if path is None:
                return None
            self.cache[run_id] = load_run(path)
        return self.cache[run_id]

    def siblings(self, run_id: str) -> list[RunRecord]:
        """The run and the other seeds of its config."""
        run_id = run_id[4:] if run_id.startswith("run:") else run_id
        exp, _, name = run_id.partition("/")
        stem = name.rsplit("-s", 1)[0]
        ids = [rid for rid in self.paths if rid.startswith(f"{exp}/{stem}-s")]
        return [r for r in (self.get(rid) for rid in sorted(ids)) if r is not None]


def find_experiment(store: MemoryStore, ref: str) -> Document | None:
    """An experiment record by full id, or by its number alone (E004) when that is unambiguous."""
    if not _EXP_ID.match(str(ref)):
        return None
    doc = store.get(str(ref), "project")
    if doc is not None:
        return doc if doc.type == "experiment" else None
    short = _short(str(ref))
    found = [d for d in store.iter_documents("project", ["experiment"]) if _short(d.id) == short]
    return found[0] if len(found) == 1 else None


def _experiment_runs(project: Project, runs: _Runs, exp: Document, warnings: list[str]) -> tuple[list[RunRecord], str]:
    """An experiment's runs: those its record lists, else those its queue file has produced so far."""
    listed = [str(r) for r in exp.meta.get("runs") or []]
    if listed:
        out = []
        for rid in listed:
            rec = runs.get(rid)
            if rec is None:
                warnings.append(f"{exp.id}: run {rid} is not in runs/ (archived, or not run on this machine)")
            else:
                out.append(rec)
        return out, "record"
    queue_file = exp.meta.get("queue")
    if not queue_file:
        return [], "none"
    from labmind.queue import QueueError, expand_jobs, load_queue

    try:
        jobs = expand_jobs(project, load_queue(project, queue_file))
    except (QueueError, OSError, ValueError) as exc:
        warnings.append(f"{exp.id}: cannot read its queue {queue_file}: {exc}")
        return [], "none"
    if any(j.record for j in jobs):
        jobs = [j for j in jobs if j.record and _short(j.record) == _short(exp.id)]
    out = [r for r in (runs.get(j.run_id) for j in jobs) if r is not None]
    return out, "queue"


def study(project: Project, store: MemoryStore, doc: Document) -> dict[str, Any]:
    """Experiments of an issue (or one experiment), their runs, and one comparison per stage."""
    warnings: list[str] = []
    runs = _Runs(project)
    ids = [str(x) for x in doc.meta.get("experiments") or []] if doc.type == "issue" else [doc.id]
    exps: list[Document] = []
    for eid in ids:
        e = find_experiment(store, eid)
        if e is None:
            warnings.append(f"experiment {eid} is not in project memory")
        elif all(e.id != x.id for x in exps):
            exps.append(e)
    exp_runs: dict[str, list[RunRecord]] = {}
    sources: dict[str, str] = {}
    for e in exps:
        exp_runs[e.id], sources[e.id] = _experiment_runs(project, runs, e, warnings)

    baselines: dict[str, Document] = {}
    comparisons = []
    for stage in (*STAGES, None):
        members = [e for e in exps if (e.meta.get("stage") or None) == stage]
        if not members:
            continue
        refs = [str(e.meta["baseline"]) for e in members if e.meta.get("baseline")]
        base_ref = Counter(refs).most_common(1)[0][0] if refs else None
        recs: list[RunRecord] = []
        owners: dict[str, list[str]] = {}

        def add(rs: Iterable[RunRecord], owner: str) -> None:
            for r in rs:
                if all(r.run_id != x.run_id for x in recs):
                    recs.append(r)
                names = owners.setdefault(r.config_hash, [])
                if owner not in names:
                    names.append(owner)

        base_recs: list[RunRecord] = []
        base_owner = None
        if base_ref:
            bdoc = find_experiment(store, base_ref)
            if bdoc is not None:
                base_owner = bdoc.id
                if bdoc.id in exp_runs:
                    base_recs = exp_runs[bdoc.id]
                else:
                    base_recs, sources[bdoc.id] = _experiment_runs(project, runs, bdoc, warnings)
                    exp_runs[bdoc.id] = base_recs
                    baselines[bdoc.id] = bdoc
            elif runs.get(base_ref) is not None:
                base_recs = runs.siblings(base_ref)
                base_owner = base_recs[0].experiment if base_recs else base_ref
            else:
                warnings.append(f"baseline {base_ref} is neither an experiment record nor a run in runs/")
        add(base_recs, base_owner or "baseline")
        for e in members:
            add(exp_runs[e.id], e.id)
        base_hash = Counter(r.config_hash for r in base_recs).most_common(1)[0][0] if base_recs else None
        comparisons.append({"stage": stage, "members": members, "baseline_ref": base_ref, "base_hash": base_hash,
                            "recs": recs, "owners": owners})
    return {"experiments": exps, "baselines": baselines, "runs": exp_runs, "run_sources": sources,
            "comparisons": comparisons, "warnings": warnings, "index": runs}


def _labels(comp: dict, groups: list[dict], store: MemoryStore) -> dict[str, dict[str, str]]:
    """config hash -> {"label", "title"}: the experiment number (E005, or E005a and E005b when one experiment
    has several configurations) and the experiment's title."""
    raw = {}
    for g in groups:
        owners = comp["owners"].get(g["config_hash"]) or g["experiments"]
        raw[g["config_hash"]] = ("/".join(_short(o) for o in owners), owners[0])
    counts = Counter(label for label, _ in raw.values())
    seen: Counter = Counter()
    out = {}
    for g in groups:
        label, owner = raw[g["config_hash"]]
        if counts[label] > 1:
            suffix = chr(ord("a") + seen[label])
            seen[label] += 1
            label = f"{label}{suffix}"
        doc = find_experiment(store, owner)
        out[g["config_hash"]] = {"label": label, "title": doc.title if doc is not None else owner}
    return out


def _all_runs(st: dict) -> list[RunRecord]:
    out: list[RunRecord] = []
    for comp in st["comparisons"]:
        for r in comp["recs"]:
            if all(r.run_id != x.run_id for x in out):
                out.append(r)
    return out


# ---------------------------------------------------------------- generated blocks
def progress_sentence(phase: str | None) -> str:
    """Where an issue stands in the six-step fix workflow, in words."""
    if phase not in ISSUE_PHASES:
        return ""
    names = list(ISSUE_PHASES)
    if phase == "done":
        return f"All {len(names)} steps of the fix workflow are done, so this is the final report."
    k = names.index(phase)
    text = f"The study is at step {k + 1} of {len(names)} of the fix workflow ({ISSUE_PHASES[phase]})."
    done = [ISSUE_PHASES[n] for n in names[:k]]
    later = [ISSUE_PHASES[n] for n in names[k + 1:]]

    def steps(first: int, last: int) -> str:
        if first == last:
            return f"step {first}"
        return f"steps {first} {'and' if last == first + 1 else 'to'} {last}"

    def names_of(items: list[str]) -> str:
        # step names contain "and" themselves, so a list of them is separated by semicolons
        return "; ".join(items)

    parts = []
    if done:
        parts.append(f"{steps(1, k)} {'is' if k == 1 else 'are'} done ({names_of(done)})")
    if later:
        parts.append(f"{steps(k + 2, len(names))} {'remains' if len(later) == 1 else 'remain'} ({names_of(later)})")
    rest = ", and ".join(parts)
    return f"{text} {rest[0].upper()}{rest[1:]}." if rest else text


def facts_block(project: Project, doc: Document, st: dict, out_dir: Path) -> str:
    metric = f"{project.primary_split}_{project.primary_metric}"
    paras = []
    if doc.type == "issue":
        first = (f"This report documents issue [{doc.id}]({_rel(doc.path, out_dir)}), which has status "
                 f"{doc.status} and severity {doc.meta.get('severity') or 'unset'}.")
        first += " " + progress_sentence(doc.meta.get("phase"))
        paras.append(first.rstrip())
        im = doc.meta.get("metric")
        measure = ""
        if im:
            mode = doc.meta.get("metric_mode") or project.metric_mode
            measure = (f"The problem is measured by `{project.primary_split}_{im}` ({direction(mode)}), read at the "
                       f"checkpoint that `{metric}` selects. ")
        paras.append(measure + f"The primary metric is `{metric}` ({direction(project.metric_mode)}), and models "
                               "are selected on validation data only.")
    else:
        stage = f", stage {doc.meta['stage']}" if doc.meta.get("stage") else ""
        first = (f"This report documents experiment [{doc.id}]({_rel(doc.path, out_dir)}) (status {doc.status}, "
                 f"result {doc.meta.get('result') or 'pending'}{stage}).")
        if doc.meta.get("hypothesis"):
            first += f" Its hypothesis, recorded before the runs: {_clip(doc.meta['hypothesis'], 500)}"
            first += "" if first.endswith((".", "?", "!")) else "."
        paras.append(first)
        paras.append(f"The primary metric is `{metric}` ({direction(project.metric_mode)}), and models are selected "
                     "on validation data only.")
    exps = st["experiments"] + list(st["baselines"].values())
    if doc.type == "issue" and exps:
        items = [f"[{_short(e.id)}]({_rel(e.path, out_dir)}) ({', '.join(x for x in (e.meta.get('stage'), e.status) if x)})"
                 for e in exps]
        paras[-1] += f" The study's experiments are {join_words(items)}."
    ids = {r.run_id for r in _all_runs(st)}
    accesses = sum(1 for e in ledger.read_ledger(project) if e.get("split") == "test" and e.get("run_id") in ids)
    if not ids:
        pass
    elif accesses == 0:
        paras[-1] += " None of the runs in this report has been evaluated on the test set."
    else:
        times = "once" if accesses == 1 else f"{accesses} times"
        paras[-1] += f" The runs in this report have been evaluated on the test set {times}."
    paras.append(f"The tables, figures, reproducibility record and references are generated from the run records "
                 f"and memory by `labmind writeup {doc.id}` (labmind {__version__}, {today()}); the rest of the "
                 "text is kept when they are refreshed.")
    return "\n\n".join(paras)


def evidence_block(project: Project, doc: Document, st: dict, out_dir: Path, store: MemoryStore) -> str:
    """The issue's evidence: the runs (with their numbers) and the experiments where the problem shows."""
    items = [str(x) for x in doc.meta.get("evidence") or []]
    if not items:
        return "No evidence is recorded for this issue yet."
    metric, split, mode = project.primary_metric, project.primary_split, project.metric_mode
    im = doc.meta.get("metric")
    im = im if im and im != metric else None
    found, others = [], []
    for item in items:
        rec = st["index"].get(item) if not _EXP_ID.match(item) else None
        if rec is None:
            others.append(item)
            continue
        best = rec.best(metric, split, mode)
        issue_value = rpt.value_at_selection(rec, im, split, metric, mode) if im else None
        found.append((rec, best, issue_value))
    out = []
    if len(found) == 1:
        rec, best, iv = found[0]
        text = f"The problem shows in run `{rec.run_id}` (seed {rec.seed}, {rec.state})"
        if best:
            text += f": its best `{split}_{metric}` is {fmt_float(best[0])} at epoch {best[1]}"
            if im:
                text += (f", and `{split}_{im}` at that checkpoint is {fmt_float(iv)}" if iv is not None
                         else f"; `{split}_{im}` was not logged")
        out.append(text + ".")
    elif found:
        rows = []
        for rec, best, iv in found:
            row = [f"`{rec.run_id}`", rec.state, rec.seed, fmt_float(best[0]) if best else "–",
                   best[1] if best else "–"]
            if im:
                row.append(fmt_float(iv) if iv is not None else "not logged")
            rows.append(row)
        header = ["Run", "State", "Seed", f"Best {split}_{metric}", "At epoch"] + ([f"{split}_{im} at that checkpoint"] if im else [])
        out.append("The problem shows in these runs, listed in the issue's `evidence` field:\n\n"
                   + md_table(rows, header, "lllrr" + ("r" if im else "")))
    if others:
        links = []
        for item in others:
            ref = find_experiment(store, item)
            links.append(f"[{_short(item)}]({_rel(ref.path, out_dir)})" if ref is not None else f"`{item}`")
        out.append(f"The issue also cites {join_words(links)} as evidence.")
    return "\n\n".join(out)


def experiments_block(project: Project, doc: Document, st: dict, out_dir: Path) -> str:
    exps = st["experiments"] + list(st["baselines"].values())
    if not exps:
        return "No experiments belong to this study yet."

    def n_runs(e: Document) -> str:
        n = len(st["runs"].get(e.id) or [])
        via = " (found through its queue)" if st["run_sources"].get(e.id) == "queue" and n else ""
        return _plural(n, "run") + via

    if len(exps) == 1:
        e = exps[0]
        queue = f" Its queue file is `{e.meta['queue']}`." if e.meta.get("queue") else ""
        return (f"[{_short(e.id)}]({_rel(e.path, out_dir)}) has status {e.status} and result "
                f"{e.meta.get('result') or 'pending'}, with {n_runs(e)}.{queue} Its decision rule is written in the "
                "record, before the runs.")
    rows = []
    for e in exps:
        role = " (baseline)" if e.id in st["baselines"] else ""
        rows.append([f"[{_short(e.id)}]({_rel(e.path, out_dir)}){role}", _clip(e.title, 60), e.meta.get("stage") or "–",
                     e.status or "–", e.meta.get("result") or "–", n_runs(e),
                     f"`{e.meta['queue']}`" if e.meta.get("queue") else "–", _clip(e.meta.get("hypothesis"), 220)])
    table = md_table(rows, ["Experiment", "Title", "Stage", "Status", "Result", "Runs", "Queue", "Hypothesis"],
                     "lllllrll")
    return table + "\n\nEach decision rule is written in the experiment record (linked above), before the runs."


def _curve_runs(recs: list[RunRecord], metric: str, split: str) -> tuple[list[list[tuple[float, float]]], str]:
    series = [r.eval_series(metric, split) for r in recs]
    use_epoch = all(e is not None for s in series for e, _, _ in s)
    xlabel = "epoch" if use_epoch else "step"
    out = []
    for s in series:
        pts = [((e if use_epoch else stp), v) for e, stp, v in s]
        pts = [(float(x), float(y)) for x, y in pts if x is not None]
        if pts:
            out.append(pts)
    return out, xlabel


def results_block(project: Project, doc: Document, st: dict, out_dir: Path, store: MemoryStore,
                  figures: bool = True) -> tuple[str, list[str], list[str]]:
    """One part per stage: the results, what each configuration changes, figures and table files."""
    metric, split, mode = project.primary_metric, project.primary_split, project.metric_mode
    im = doc.meta.get("metric") if doc.type == "issue" else None
    im = im if im and im != metric else None
    im_mode = (doc.meta.get("metric_mode") or mode) if im else mode
    files: list[str] = []
    warnings: list[str] = []
    plots_ok = figures
    if figures:
        from labmind import plots

        if not plots.available():
            plots_ok = False
            warnings.append('figures skipped: matplotlib is not installed (pip install "labmind[plots]")')
    comps = st["comparisons"]
    parts = []
    if len(comps) > 1:
        names = join_words([STAGE_TITLES[c["stage"]].lower() for c in comps])
        parts.append(f"The results are grouped by stage ({names}). Each part compares that stage's configurations "
                     "with its baseline.")
    for comp in comps:
        stage = comp["stage"]
        title = STAGE_TITLES[stage]
        slug = stage or "results"
        head = f"### {title}\n\n" if len(comps) > 1 or stage is not None else ""
        if not comp["recs"]:
            pending = join_words([f"{_short(e.id)} ({e.status})" for e in comp["members"]])
            parts.append(f"{head}No runs yet: {pending}.")
            continue
        res = rpt.compare_runs(comp["recs"], project, baseline=comp["base_hash"], also=[im] if im else [])
        groups = res["groups"]
        labels = _labels(comp, groups, store)
        base = next(g for g in groups if g["label"] == res["baseline"])
        tests = {t["group"]: t for t in res["tests"]}
        has_test = any(g["test"] and g["test"].get("n") for g in groups)
        provisional = any(k != "completed" for g in groups for k in g["states"])
        rows, csv_rows = [], []
        header = ["Configuration", "Experiment", "Runs", f"{split}_{metric}", "Δ vs. baseline"]
        align = "lllrr"
        if im:
            header += [f"{split}_{im}", "Δ vs. baseline"]
            align += "rr"
        if has_test:
            header.append(f"test_{metric}")
            align += "r"
        header += ["Epochs", "Time per run"]
        align += "rr"
        for g in groups:
            lab = labels[g["config_hash"]]
            is_base = g is base
            t = tests.get(g["label"])
            states = ", ".join(f"{v} {k}" for k, v in sorted(g["states"].items()))
            epochs = [e for e in g["epochs"] if e is not None]
            ep = (f"{min(epochs)}–{max(epochs)}" if min(epochs) != max(epochs) else str(epochs[0])) if epochs else "–"
            row = [lab["label"] + (" (baseline)" if is_base and len(groups) > 1 else ""), _clip(lab["title"], 48),
                   states, _pm(g["best"]), "–" if is_base else _delta(t)]
            if im:
                row += [_pm(g["also"].get(im)), "–" if is_base else _delta((t or {}).get("also", {}).get(im))]
            if has_test:
                row.append(_pm(g["test"]) + (f" (n = {g['test']['n']})" if g["test"] and g["test"].get("n") else ""))
            row += [ep, _duration(g["active_seconds_mean"])]
            rows.append(row)
            csv_rows.append(_csv_row(g, lab, is_base, t, metric, split, im, has_test))
        section = []
        if len(groups) == 1:
            g = groups[0]
            lab = labels[g["config_hash"]]
            text = (f"{head}{lab['label']} ({_clip(lab['title'], 80)}; {', '.join(f'{v} {k}' for k, v in sorted(g['states'].items()))}) "
                    f"reaches a best `{split}_{metric}` of {_pm(g['best'])} over {_plural(g['best'].get('n', 0), 'seed')}")
            if im:
                text += f", with `{split}_{im}` {_pm(g['also'].get(im))} at the same checkpoint"
            if has_test:
                text += f"; its pre-registered test evaluation gives `test_{metric}` {_pm(g['test'])}"
            text += (". Values are the mean ± sample standard deviation over seeds of each run's best validation value, "
                     "the checkpoint that model selection keeps.")
            if provisional:
                text += " Some runs have not finished, so these numbers are provisional."
            section.append(text)
        else:
            blab = labels[base["config_hash"]]
            intro = (f"{head}The baseline is {blab['label']} ({_clip(blab['title'], 80)}). Each value is the mean ± sample "
                     f"standard deviation over seeds of a run's best `{split}_{metric}`, the checkpoint that model "
                     "selection keeps" + (f"; `{split}_{im}` is read at that same checkpoint" if im else "") + ". "
                     "Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides "
                     "have at least two seeds.")
            if has_test:
                intro += f" `test_{metric}` comes from the pre-registered evaluations recorded in the test ledger."
            if provisional:
                intro += " Some runs have not finished, so these numbers are provisional."
            section += [intro, md_table(rows, header, align)]
            section.append(_differences(groups, labels, base))
        if plots_ok:
            figs, fw = _figures(comp, groups, labels, base, out_dir, slug, title, metric, split, mode, im, im_mode)
            warnings += fw
            for f in figs:
                files += [f["png"], f["pdf"]]
                png, pdf = _rel(Path(f["png"]), out_dir), _rel(Path(f["pdf"]), out_dir)
                section.append(f"![{f['alt']}]({png})\n\n{f['title']}. {f['caption']} [PDF]({pdf})")
        tfiles = _write_tables(out_dir, slug, title, doc, rows, header, align, csv_rows, metric, split, im)
        files += tfiles
        csv_p, md_p, tex_p = (_rel(Path(p), out_dir) for p in tfiles)
        what = "The table is" if len(groups) > 1 else "These numbers are"
        section.append(f"{what} also available as [CSV]({csv_p}), [Markdown]({md_p}) and [LaTeX]({tex_p}).")
        parts.append("\n\n".join(section))
    if not comps:
        return "No runs yet.", files, warnings
    return "\n\n".join(parts), files, warnings


def _differences(groups: list[dict], labels: dict, base: dict) -> str:
    keys: list[str] = []
    for g in groups:
        for k in g["differs"]:
            if k not in keys:
                keys.append(k)
    if not keys:
        return "The configurations do not differ in any config key; they differ in code or data only."
    if len(groups) == 2:
        other = next(g for g in groups if g is not base)
        changes = [f"`{k}` (`{format_value(other['differs'].get(k), 36)}` instead of `{format_value(base['differs'].get(k), 36)}`)"
                   for k in keys]
        return (f"{labels[other['config_hash']]['label']} differs from the baseline "
                f"{labels[base['config_hash']]['label']} in {join_words(changes)}.")
    rows = [[labels[g["config_hash"]]["label"]] + [f"`{format_value(g['differs'].get(k), 36)}`" for k in keys]
            for g in groups]
    return "The configurations differ in these config keys:\n\n" + md_table(rows, ["Configuration"] + [f"`{k}`" for k in keys])


def _csv_row(g: dict, lab: dict, is_base: bool, t: dict | None, metric: str, split: str, im: str | None,
             has_test: bool) -> dict[str, Any]:
    b = g["best"]
    row: dict[str, Any] = {"configuration": lab["label"], "experiment": lab["title"], "baseline": is_base,
                           "config_hash": g["config_hash"], "runs": len(g["runs"]), "seeds": b.get("n", 0)}
    for key in ("mean", "std", "ci_low", "ci_high"):
        row[f"{split}_{metric}_{key}"] = b.get(key)
    row[f"{split}_{metric}_diff"] = None if is_base or not t else t.get("diff")
    row[f"{split}_{metric}_p"] = None if is_base or not t else t.get("p")
    if im:
        a = g["also"].get(im) or {}
        for key in ("mean", "std", "ci_low", "ci_high"):
            row[f"{split}_{im}_{key}"] = a.get(key)
        d = ((t or {}).get("also") or {}).get(im) or {}
        row[f"{split}_{im}_diff"] = None if is_base else d.get("diff")
        row[f"{split}_{im}_p"] = None if is_base else d.get("p")
    if has_test:
        tt = g["test"] or {}
        row[f"test_{metric}_mean"] = tt.get("mean")
        row[f"test_{metric}_std"] = tt.get("std")
        row[f"test_{metric}_n"] = tt.get("n")
    epochs = [e for e in g["epochs"] if e is not None]
    row["epochs_min"] = min(epochs) if epochs else None
    row["epochs_max"] = max(epochs) if epochs else None
    row["active_seconds_mean"] = g["active_seconds_mean"]
    for k, v in g["differs"].items():
        row[k] = format_value(v, 200)
    return row


def slug_of(doc_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", doc_id.lower()).strip("-")[:40]


def _write_tables(out_dir: Path, slug: str, title: str, doc: Document, rows: list[list[str]], header: list[str],
                  align: str, csv_rows: list[dict], metric: str, split: str, im: str | None) -> list[str]:
    tdir = out_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in csv_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    for r in csv_rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})
    paths = {"csv": tdir / f"{slug}.csv", "md": tdir / f"{slug}.md", "tex": tdir / f"{slug}.tex"}
    atomic_write_text(paths["csv"], buf.getvalue())
    caption = (f"{title}. Mean ± sample standard deviation over seeds of each run's best {split}_{metric}"
               + (f", with {split}_{im} read at the same checkpoint" if im else "")
               + "; Δ is the difference from the baseline mean, with Welch's two-sided p.")
    atomic_write_text(paths["md"], f"<!-- generated by labmind writeup {doc.id}; regenerate instead of editing -->\n"
                                   f"{caption}\n\n{md_table(rows, header, align)}\n")
    atomic_write_text(paths["tex"], _tex_table(rows, header, align, caption, f"tab:{slug_of(doc.id)}-{slug}", doc.id))
    return [str(paths["csv"]), str(paths["md"]), str(paths["tex"])]


def _tex_cell(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", str(text))
    text = text.replace("`", "")
    out = tex_escape(text)
    out = out.replace("±", r"$\pm$").replace("Δ", r"$\Delta$").replace("–", "--").replace("…", r"\dots{}")
    return out.replace("p < 0.001", r"$p<0.001$")


def _tex_table(rows: list[list[str]], header: list[str], align: str, caption: str, label: str, doc_id: str) -> str:
    lines = [f"% generated by labmind writeup {doc_id}; regenerate instead of editing. Needs \\usepackage{{booktabs}}.",
             "\\begin{table}[t]", "\\centering", "\\small",
             f"\\caption{{{_tex_cell(caption)}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{align}}}", "\\toprule",
             " & ".join(_tex_cell(h) for h in header) + " \\\\", "\\midrule"]
    lines += [" & ".join(_tex_cell(c) for c in r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def _figures(comp: dict, groups: list[dict], labels: dict, base: dict, out_dir: Path, slug: str, title: str,
             metric: str, split: str, mode: str, im: str | None, im_mode: str) -> tuple[list[dict], list[str]]:
    from labmind import plots

    warnings: list[str] = []
    by_hash: dict[str, list[RunRecord]] = {}
    for r in comp["recs"]:
        by_hash.setdefault(r.config_hash, []).append(r)
    ordered = [base] + [g for g in groups if g is not base]
    out = []
    several = len(ordered) > 1

    def name(g: dict) -> str:
        lab = labels[g["config_hash"]]
        return f"{lab['label']} {_clip(lab['title'], 30)}"

    for m, m_mode in [(metric, mode)] + ([(im, im_mode)] if im else []):
        series = []
        xlabel = "epoch"
        for g in ordered:
            runs, xlabel = _curve_runs(by_hash[g["config_hash"]], m, split)
            series.append({"label": name(g), "runs": runs, "baseline": several and g is base})
        if not any(s["runs"] for s in series):
            if m != metric:
                warnings.append(f"{title}: {split}_{m} is not logged at each evaluation, so it has no learning curve")
            continue
        try:
            res = plots.plot_curves(series, out_dir / "figures" / f"{slug}-{m}-curves", ylabel=f"{split}_{m}",
                                    xlabel=xlabel, mode=m_mode)
        except plots.PlotError as exc:
            warnings.append(f"{title}: {exc}")
            continue
        out.append({**res, "alt": f"{title}: {split}_{m} by {xlabel}", "title": f"{title}: `{split}_{m}` by {xlabel}"})
    if several:
        panels = []
        for m, m_mode, key in [(metric, mode, "best")] + ([(im, im_mode, im)] if im else []):
            values = [rpt.group_values(by_hash[g["config_hash"]], metric, split, mode, [im] if im else [])[key]
                      for g in ordered]
            if any(values):
                panels.append({"label": f"{split}_{m}", "mode": m_mode, "values": values})
        if panels:
            try:
                res = plots.plot_comparison([{"label": name(g), "baseline": g is base} for g in ordered], panels,
                                            out_dir / "figures" / f"{slug}-comparison")
                what = join_words([f"`{p['label']}`" for p in panels])
                out.append({**res, "alt": f"{title}: comparison of configurations",
                            "title": f"{title}: {what} by configuration"})
            except plots.PlotError as exc:
                warnings.append(f"{title}: {exc}")
    return out, warnings


def provenance_block(project: Project, st: dict) -> str:
    recs = _all_runs(st)
    if not recs:
        return "No runs yet."
    rows = []
    dirty = 0
    software: Counter = Counter()
    hardware: Counter = Counter()
    for r in recs:
        env = r.meta.get("env") or {}
        git = env.get("git") or {}
        hw = env.get("hardware") or {}
        commit = git.get("commit")
        code = (f"`{commit[:10]}`" if commit else "no commit") + (" with uncommitted changes" if git.get("dirty") else "")
        dirty += bool(git.get("dirty"))
        device = r.summary.get("device") or ("mps" if hw.get("mps") else ("cuda" if hw.get("gpus") else "cpu"))
        rows.append([f"`{r.run_id}`", r.seed, r.state, r.epoch if r.epoch is not None else "–",
                     _duration(r.active_seconds) if r.active_seconds else "–", code, device])
        pk = env.get("packages") or {}
        sw = ", ".join(f"{k} {v}" for k, v in sorted(pk.items()) if k not in ("labmind", "agentml"))
        if hw.get("python"):
            sw = f"Python {hw['python']}" + (f", {sw}" if sw else "")
        software[sw or "versions not recorded"] += 1
        slurm = env.get("slurm") or {}
        desc = ", ".join(x for x in (hw.get("cpu"), ", ".join(hw.get("gpus") or []),
                                     "Apple GPU (MPS)" if hw.get("mps") else "",
                                     f"Slurm partition {slurm['partition']}" if slurm.get("partition") else "") if x)
        hardware[desc or "hardware not recorded"] += 1
    out = ["Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its "
           "environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps "
           "one compact record per run in git."]
    out.append("### Runs")
    if len(rows) == 1:
        r = rows[0]
        out.append(f"The single run is {r[0]} (seed {r[1]}, {r[2]}, {r[3]} epochs, {r[4]} of training, code {r[5]}, "
                   f"device {r[6]}).")
    else:
        out.append(md_table(rows, ["Run", "Seed", "State", "Epochs", "Training time", "Code (git)", "Device"], "lrlrrll"))
    # one row per config file and override list; runs of two experiments can share a config hash
    # (the experiment name is not part of it) while their overrides differ
    configs: list[tuple[str, str, str]] = []
    for r in recs:
        ov = " ".join(f"`{o}`" for o in (r.meta.get("overrides") or []))
        row = (r.config_hash, f"`{r.meta.get('config_source') or '?'}`", ov or "none")
        if row not in configs:
            configs.append(row)
    out.append("### Configurations")
    if len(configs) == 1:
        (h, src, ov), = configs
        out.append(f"All runs use configuration `{h}`: {src}" + (f" with the overrides {ov}." if ov != "none" else "."))
    else:
        out.append(md_table([[f"`{h}`", src, ov] for h, src, ov in configs],
                            ["Config hash", "Config file", "Overrides"]))
    queues: list[str] = []
    for e in st["experiments"] + list(st["baselines"].values()):
        q = e.meta.get("queue")
        if q and q not in queues:
            queues.append(q)
    out.append("### Re-running the experiments")
    if queues:
        out.append("Run ids are functions of config and seed, so in a clone at the recorded commit these commands "
                   "re-create the runs; finished runs are skipped.\n\n```\n"
                   + "\n".join(f"labmind queue run {q}" for q in queues) + "\n```")
    else:
        cmd = f" (`{project.train_command}`)" if project.train_command else ""
        out.append("No queue file is recorded for these experiments. Each run is repeated by the project's training "
                   f"command{cmd} with the config file, overrides and seed listed above, in a clone at the recorded "
                   "commit.")
    out.append("### Software and hardware")
    sw_text = "; ".join(f"{k} ({_plural(v, 'run')})" for k, v in software.items())
    hw_text = "; ".join(f"{k} ({_plural(v, 'run')})" for k, v in hardware.items())
    text = f"Software: {sw_text}. Hardware: {hw_text}."
    if dirty:
        text += (f" {_plural(dirty, 'run')} started from a working tree with uncommitted changes; each of those run "
                 "directories holds the exact diff as `code.diff`.")
    out.append(text)
    ids = {r.run_id for r in recs}
    entries = [e for e in ledger.read_ledger(project) if e.get("run_id") in ids]
    total = ledger.count_accesses(project)
    out.append("### Test-set evaluations")
    if not entries:
        out.append(f"None of these runs has been evaluated on the test set ({_plural(total, 'test-set evaluation')} "
                   "in the whole project, from `memory/experiments/test_ledger.jsonl`).")
    else:
        lrows = [[(e.get("at") or "")[:16].replace("T", " "), f"`{e.get('run_id')}`", e.get("split"),
                  _clip(e.get("reason"), 60),
                  ", ".join(f"{k} {fmt_float(v)}" for k, v in (e.get("metrics") or {}).items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool))] for e in entries]
        lead = (f"These runs account for {len(entries)} of the project's {_plural(total, 'test-set evaluation')}, "
                "recorded in `memory/experiments/test_ledger.jsonl`")
        if len(lrows) == 1:
            r = lrows[0]
            out.append(f"{lead}: {r[1]} on {r[2]} at {r[0]} UTC, for the reason \"{r[3]}\" ({r[4] or 'no metrics recorded'}).")
        else:
            out.append(f"{lead}:\n\n" + md_table(lrows, ["When (UTC)", "Run", "Split", "Reason", "Metrics"]))
    return "\n\n".join(out)


def bib_index(store: MemoryStore) -> dict[str, Document]:
    """BibTeX key -> paper card, for every paper card in project and global memory."""
    out: dict[str, Document] = {}
    for card in store.iter_documents(types=["paper"]):
        m = _BIB_KEY.search(_bibtex(card))
        if m:
            out.setdefault(m.group(1), card)
    return out


def _benchmark_papers(project: Project, recs: list[RunRecord]) -> list[str]:
    """arXiv ids of the papers behind the benchmarks these runs are compared with."""
    from labmind import benchmarks as bmk

    out: list[str] = []
    for ref in {str(r.meta.get("benchmark") or r.config.get("benchmark") or "") for r in recs} - {""}:
        parsed = bmk.parse_ref(ref)
        if not parsed:
            continue
        try:
            source = bmk.load_benchmark(project, parsed[0]).get("source")
        except (LookupError, OSError, ValueError):
            continue
        text = str(source.get("arxiv") or "") if isinstance(source, dict) else str(source or "")
        m = re.search(r"(?:arxiv:?\s*)?(\d{4}\.\d{4,5})", text, re.I)
        if m and f"arxiv:{m.group(1)}" not in out:
            out.append(f"arxiv:{m.group(1)}")
    return out


def collect_citations(project: Project, store: MemoryStore, doc: Document, st: dict, text: str) -> dict[str, Any]:
    """The papers a report cites and the papers its study relies on.

    ``cited``: paper cards cited in the hand-written text, as ``[@BibTeXKey]`` (Pandoc) or ``arxiv:<id>``, in
    order of first citation. ``unresolved``: citations that match no paper card; they may be fabricated and must
    not stay in the text. ``uncited``: papers the study's records rely on (sources of the issue and its
    experiments, the techniques and lessons those cite, paper ids in their text, the benchmark's paper) that the
    text does not cite yet.
    """
    keys = bib_index(store)
    body = strip_comments(narrative(text))
    cited: list[str] = []
    unresolved: list[str] = []
    for m in re.finditer(r"\[([^\[\]]*@[^\[\]]*)\]", body):
        for key in re.findall(r"@([A-Za-z0-9_:.+\-]*[A-Za-z0-9_])", m.group(1)):
            card = keys.get(key)
            if card is None:
                if f"[@{key}]" not in unresolved:
                    unresolved.append(f"[@{key}]")
            elif card.id not in cited:
                cited.append(card.id)
    for m in _ARXIV_TEXT.finditer(body):
        ref = f"arxiv:{m.group(1)}"
        card = store.get(ref)
        if card is None:
            if ref not in unresolved:
                unresolved.append(ref)
        elif card.id not in cited:
            cited.append(card.id)

    relied: list[str] = []

    def add(ref: Any, depth: int = 0) -> None:
        ref = str(ref)
        other = store.get(ref)
        if other is not None and other.type in ("technique", "lesson") and depth == 0:
            for sub in other.meta.get("sources") or []:
                add(sub, 1)
            return
        rid = other.id if other is not None and other.type == "paper" else (ref if ref.lower().startswith("arxiv:") else None)
        if rid and rid not in relied:
            relied.append(rid)

    records = [doc] + st["experiments"] + list(st["baselines"].values())
    for rec_doc in records:
        for ref in rec_doc.meta.get("sources") or []:
            add(ref)
        for m in _ARXIV_TEXT.finditer(strip_comments(rec_doc.body)):
            add(f"arxiv:{m.group(1)}")
    for ref in _benchmark_papers(project, _all_runs(st)):
        add(ref)
    uncited = [r for r in relied if r not in cited]
    return {"cited": cited, "unresolved": unresolved, "uncited": uncited}


def references(project: Project, store: MemoryStore, doc: Document, st: dict, text: str,
               out_dir: Path) -> tuple[str, str, list[str]]:
    """The References block and references.bib (the papers the text cites), plus citation findings."""
    found = collect_citations(project, store, doc, st, text)
    problems: list[str] = []
    for ref in found["unresolved"]:
        hint = f" (labmind lit get {ref.split(':', 1)[1]})" if ref.lower().startswith("arxiv:") else ""
        problems.append(f"{ref} is cited but matches no paper card{hint}: fetch and read the paper, or remove the "
                        "citation; a citation without a card may be fabricated")
    for ref in found["uncited"]:
        card = store.get(ref)
        what = f"{ref} ({_clip(card.title, 60)})" if card is not None else f"{ref} (no paper card yet)"
        problems.append(f"{what} is a source of this study but the text does not cite it: cite it where its "
                        "content is used, or say in section 2 why it was set aside")
    if not found["cited"]:
        if found["uncited"]:
            problems.append("cite papers in the text as [@BibTeXKey] (the key is in each paper card's Citation "
                            "section) or as arxiv:<id>")
        return "The text cites no papers.", "", problems
    lines, bibs, keys = [], [], set()
    for ref in found["cited"]:
        card = store.get(ref)
        if card.id.lower().startswith("arxiv:") and not (card.meta.get("source_sha256") or card.meta.get("version")):
            problems.append(f"{card.id} was not fetched with labmind lit get, so its text was never read here; fetch it "
                            "and check what the report attributes to it")
        bib = _bibtex(card)
        m = _BIB_KEY.search(bib)
        key = m.group(1) if m else "ref"
        if key in keys:  # two cards with one key: keep both entries apart
            n = 2
            while f"{key}{chr(ord('a') + n - 1)}" in keys:
                n += 1
            new_key = f"{key}{chr(ord('a') + n - 1)}"
            bib = bib.replace(f"{{{key},", f"{{{new_key},", 1)
            problems.append(f"{card.id} has the BibTeX key {key}, which another card also has; it is {new_key} in "
                            "references.bib: give one of the cards a distinct key")
            key = new_key
        keys.add(key)
        bibs.append(bib)
        authors = [str(a) for a in card.meta.get("authors") or []]
        who = join_words(authors) if len(authors) <= 3 else f"{', '.join(authors[:3])}, et al."
        venue = f" {str(card.meta['venue']).rstrip('.')}." if card.meta.get("venue") else ""
        arx = card.id.split(":", 1)[1] if card.id.lower().startswith("arxiv:") else None
        link = f" [arXiv:{arx}](https://arxiv.org/abs/{arx})." if arx else ""
        if card.meta.get("doi"):
            link += f" [doi:{card.meta['doi']}](https://doi.org/{card.meta['doi']})."
        lines.append(f"- {who or 'Unknown authors'} ({card.meta.get('year') or 'n.d.'}). *{card.title}*.{venue}{link} "
                     f"BibTeX key `{key}`; paper card [{card.id}]({_rel(card.path, out_dir)}).")
    bib_text = (f"% BibTeX of the papers cited in reports/{file_stem(doc.id)}, from their paper cards "
                f"(generated by labmind writeup {doc.id})\n\n" + "\n\n".join(bibs) + "\n")
    lead = (f"The text cites {_plural(len(lines), 'paper')}, listed in order of first citation; every entry comes "
            "from a paper card, and the BibTeX entries are in [references.bib](references.bib).")
    return lead + "\n\n" + "\n".join(lines), bib_text, problems


def _bibtex(card: Document) -> str:
    m = _BIBTEX.search(card.body)
    if m and _BIB_KEY.search(m.group(1)):
        return m.group(1).strip()
    authors = [str(a) for a in card.meta.get("authors") or []]
    first = re.sub(r"[^A-Za-z]", "", authors[0].split()[-1]) if authors else "anon"
    word = re.sub(r"[^A-Za-z]", "", (card.title.split() or ["x"])[0])
    key = f"{first}{card.meta.get('year') or ''}{word[:1].upper()}{word[1:].lower()}"
    fields = [("title", card.title), ("author", " and ".join(authors)), ("year", card.meta.get("year"))]
    if card.id.lower().startswith("arxiv:"):
        fields += [("eprint", card.id.split(":", 1)[1]), ("archivePrefix", "arXiv")]
    fields += [("doi", card.meta.get("doi")), ("url", card.meta.get("url"))]
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields if v)
    return f"@misc{{{key},\n{body}\n}}"


# ---------------------------------------------------------------- entry points
def writeup(project: Project, doc_id: str, figures: bool = True) -> dict[str, Any]:
    """Create or refresh ``reports/<id>/`` for an issue or an experiment, then the index."""
    store = MemoryStore.for_project(project)
    doc = store.get(doc_id, "project")
    if doc is None or doc.type == "experiment":
        doc = find_experiment(store, doc_id) or doc
    if doc is None:
        raise WriteupError(f"no project memory document {doc_id!r}: give an issue (I...) or experiment (E...) id")
    if doc.type not in ("issue", "experiment"):
        raise WriteupError(f"{doc.id} is a {doc.type}; reports are written for issues and experiments")
    out_dir = project.reports_dir / file_stem(doc.id)
    out_dir.mkdir(parents=True, exist_ok=True)
    st = study(project, store, doc)
    warnings = list(st["warnings"])
    readme = out_dir / "README.md"
    created = not readme.exists()
    template = ISSUE_TEMPLATE if doc.type == "issue" else EXPERIMENT_TEMPLATE
    text = template.format(title=doc.title) if created else readme.read_text(encoding="utf-8")
    blocks = {"facts": facts_block(project, doc, st, out_dir),
              "experiments": experiments_block(project, doc, st, out_dir)}
    if doc.type == "issue":
        blocks["evidence"] = evidence_block(project, doc, st, out_dir, store)
        if not doc.meta.get("evidence"):
            warnings.append(f"the issue lists no evidence: labmind memory set {doc.id} evidence+=run:<run id>")
        if not doc.meta.get("experiments") and doc.meta.get("phase") in ("testing", "selection", "final", "done"):
            warnings.append(f"the issue lists no experiments: labmind memory set {doc.id} experiments+=<experiment id>")
    blocks["results"], files, w = results_block(project, doc, st, out_dir, store, figures=figures)
    warnings += w
    blocks["provenance"] = provenance_block(project, st)
    blocks["references"], bib, citation_problems = references(project, store, doc, st, text, out_dir)
    text, readded = fill_blocks(text, blocks)
    for name in readded:
        warnings.append(f"the '{name}' block's markers were missing, so it was added at the end of the report")
    atomic_write_text(readme, text)
    bib_path = out_dir / "references.bib"
    if bib:
        atomic_write_text(bib_path, bib)
        files.append(str(bib_path))
    elif bib_path.exists():
        bib_path.unlink()
    warnings += check_links(text, out_dir)
    index = write_index(project, store)
    return {"id": doc.id, "type": doc.type, "report": project.rel(readme), "created": created,
            "phase": doc.meta.get("phase"), "files": [project.rel(f) for f in files],
            "to_write": unwritten_sections(text), "citations": citation_problems, "style": style_findings(text),
            "warnings": warnings, "index": project.rel(index)}


def write_index(project: Project, store: MemoryStore | None = None) -> Path:
    """``reports/README.md``: every report with its state, the best configurations and the final models."""
    store = store or MemoryStore.for_project(project)
    root = project.reports_dir
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "README.md").is_file()):
        doc = store.get(d.name, "project")
        summary = _summary_line(d / "README.md")
        if doc is None:
            rows.append([f"[{d.name}]({d.name}/README.md)", "–", "–", "memory record not found", summary])
            continue
        if doc.type == "issue":
            phase = doc.meta.get("phase")
            state = doc.status or "–"
            if phase in ISSUE_PHASES:
                state += f", step {list(ISSUE_PHASES).index(phase) + 1} of {len(ISSUE_PHASES)} ({ISSUE_PHASES[phase]})"
        else:
            state = f"{doc.status}, result {doc.meta.get('result') or 'pending'}"
        rows.append([f"[{doc.id}]({d.name}/README.md)", doc.type, _clip(doc.title, 70), state, summary])
    parts = [md_table(rows, ["Report", "Kind", "Title", "State", "Summary"]) if rows else "No reports yet."]
    lb = rpt.leaderboard(project, top=5)
    if lb["rows"]:
        lrows = [[i, ", ".join(r["experiments"]), f"`{r['config_hash'][:10]}`", r["best"]["n"], _pm(r["best"]),
                  _pm(r["test"]) if r["test"] else "–"] for i, r in enumerate(lb["rows"], 1)]
        parts.append(f"The best configurations by `{lb['metric']}` ({direction(lb['mode'])}; mean ± standard "
                     f"deviation over seeds; {_plural(lb['test_accesses_total'], 'test-set evaluation')} in the "
                     "project so far):\n\n"
                     + md_table(lrows, ["Rank", "Run folder", "Config", "Seeds", lb["metric"], "test"], "rllrrr"))
    finals = [e for e in store.iter_documents("project", ["experiment"]) if e.meta.get("stage") == "final"]
    if finals:
        frows = [[f"[{_short(e.id)}]({_rel(e.path, root)})", _clip(e.title, 70), e.status,
                  e.meta.get("result") or "pending"] for e in finals]
        parts.append("The final models (experiments with `stage: final`):\n\n"
                     + md_table(frows, ["Experiment", "Title", "Status", "Result"]))
    parts.append(f"Updated {today()} by labmind {__version__}.")
    index = root / "README.md"
    text = index.read_text(encoding="utf-8") if index.exists() else INDEX_TEMPLATE
    text, _ = fill_blocks(text, {"index": "\n\n".join(parts)})
    atomic_write_text(index, text)
    return index


def _summary_line(path: Path) -> str:
    text = narrative(path.read_text(encoding="utf-8"))
    m = re.search(r"^## +Summary[ \t]*$(.*?)(?=^## |\Z)", text, re.M | re.S)
    body = strip_comments(m.group(1)).strip() if m else ""
    return _clip(body, 160) if body else "–"


def writeup_all(project: Project, figures: bool = True) -> list[dict[str, Any]]:
    """Refresh every report whose memory document still exists, and the index."""
    store = MemoryStore.for_project(project)
    out = []
    root = project.reports_dir
    if root.is_dir():
        for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "README.md").is_file()):
            if store.get(d.name, "project") is not None:
                out.append(writeup(project, d.name, figures=figures))
    write_index(project, store)
    return out
