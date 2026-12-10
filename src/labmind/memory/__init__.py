"""The agent's memory, in three parts.

* **Literature memory**: paper cards (claims with verbatim quotes, equations,
  architectures, protocols, published results, ambiguities, citations) and
  technique notes that aggregate across papers; full paper sources are
  indexed for search.
* **Experimental memory**: one record per run, written automatically
  (``experiments/runs.jsonl``), the test-set ledger, and hypothesis-level
  experiment records the agent writes (hypothesis, decision rule, result).
* **Procedural memory**: lessons (strategies, fixes, pitfalls) whose status
  moves hypothesis -> supported -> validated (or deprecated) as evidence
  accumulates, and playbooks (step-by-step procedures).

Knowledge from papers enters as hypotheses; only experiments promote it to
validated procedure. That is what keeps the memory dynamic and self-correcting
rather than a growing pile of claims.
"""

from labmind.memory.documents import TYPES, Document, load_document, parse_document, render_document
from labmind.memory.index import MemoryIndex, search_project
from labmind.memory.lint import Issue, lint
from labmind.memory.store import MemoryStore

__all__ = [
    "TYPES",
    "Document",
    "Issue",
    "MemoryIndex",
    "MemoryStore",
    "lint",
    "load_document",
    "parse_document",
    "render_document",
    "search_project",
]
