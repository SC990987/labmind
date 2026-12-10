"""LaTeX source handling: main-file detection, ``\\input`` flattening, comment
stripping, and splitting into sections and tables so the agent reads only
the part it needs (``labmind lit read <id> <section>``)."""

from __future__ import annotations

import re
from pathlib import Path

_COMMENT = re.compile(r"(?<!\\)%.*$", re.M)
_IFFALSE = re.compile(r"\\iffalse\b.*?\\fi\b", re.S)
_INPUT = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")
_SECTION = re.compile(r"\\(part|chapter|section|subsection|subsubsection|paragraph)\*?\s*(?:\[[^\]]*\])?\s*\{")
LEVELS = {"part": 0, "chapter": 0, "section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4}


def strip_comments(text: str) -> str:
    text = _IFFALSE.sub("", text)
    return _COMMENT.sub("", text)


def find_main(source_dir: str | Path) -> Path | None:
    """The file with ``\\documentclass`` (preferring one with ``\\begin{document}``; largest wins)."""
    candidates = []
    for p in Path(source_dir).rglob("*.tex"):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        body = strip_comments(text)
        if "\\documentclass" in body:
            candidates.append(("\\begin{document}" in body, p.stat().st_size, p))
    if not candidates:
        return None
    candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
    return candidates[0][2]


def flatten(main: str | Path, _depth: int = 0) -> str:
    """Main file with ``\\input``/``\\include`` inlined (recursively) and comments removed."""
    main = Path(main)
    text = strip_comments(main.read_text(encoding="utf-8", errors="replace"))
    if _depth > 20:
        return text

    def repl(m: re.Match) -> str:
        name = m.group(1).strip()
        for cand in (main.parent / name, main.parent / f"{name}.tex"):
            if cand.is_file():
                return flatten(cand, _depth + 1)
        return m.group(0)

    return _INPUT.sub(repl, text)


def _braced(text: str, start: int) -> tuple[str, int]:
    """Content of the brace group opening at ``text[start] == '{'`` and the index after it."""
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "\\":
            continue
        if ch == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    return text[start + 1:], len(text)


def _line_of(text: str, idx: int) -> int:
    return text.count("\n", 0, idx) + 1


def clean_title(title: str) -> str:
    title = re.sub(r"\\(?:label|footnote)\{[^}]*\}", "", title)
    title = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", "", title)
    return " ".join(title.replace("{", "").replace("}", "").split())


def split_sections(text: str) -> list[dict]:
    """Sections in document order: ``{title, level, start_line, end_line, text}``.

    Includes an ``Abstract`` entry when an abstract environment exists, and a
    ``(front)`` entry for anything before the first heading.
    """
    marks: list[tuple[int, int, str, int]] = []  # (start index, level, title, content start)
    for m in _SECTION.finditer(text):
        title, end = _braced(text, m.end() - 1)
        marks.append((m.start(), LEVELS[m.group(1)], clean_title(title), end))
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, re.S)
    sections: list[dict] = []
    body_start = text.find("\\begin{document}")
    body_start = 0 if body_start < 0 else body_start
    first = marks[0][0] if marks else len(text)
    if abs_m:
        sections.append({"title": "Abstract", "level": 1, "start_line": _line_of(text, abs_m.start()),
                         "end_line": _line_of(text, abs_m.end()), "text": abs_m.group(1).strip()})
    front = text[body_start:first]
    if abs_m:
        front = front.replace(abs_m.group(0), "")
    if front.strip():
        sections.append({"title": "(front)", "level": 1, "start_line": _line_of(text, body_start),
                         "end_line": _line_of(text, first), "text": front.strip()})
    for i, (start, level, title, cstart) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        sections.append({"title": title or "(untitled)", "level": level, "start_line": _line_of(text, start),
                         "end_line": _line_of(text, end), "text": text[cstart:end].strip()})
    return sections


def extract_tables(text: str) -> list[dict]:
    """Table environments: ``{caption, label, start_line, body}`` (body = raw LaTeX)."""
    out = []
    for m in re.finditer(r"\\begin\{(table\*?)\}(.*?)\\end\{\1\}", text, re.S):
        body = m.group(2)
        caption = ""
        cap = re.search(r"\\caption\s*(?:\[[^\]]*\])?\s*\{", body)
        if cap:
            caption, _ = _braced(body, cap.end() - 1)
        label = re.search(r"\\label\{([^}]*)\}", body)
        out.append({"caption": " ".join(caption.split()), "label": label.group(1) if label else None,
                    "start_line": _line_of(text, m.start()), "body": body.strip()})
    return out


def extract_title(text: str) -> str | None:
    m = re.search(r"\\title\s*(?:\[[^\]]*\])?\s*\{", text)
    if not m:
        return None
    title, _ = _braced(text, m.end() - 1)
    return clean_title(title)
