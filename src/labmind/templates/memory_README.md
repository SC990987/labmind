# Project memory

Human-readable, git-tracked memory of this project, kept by the agent with `labmind memory ...`.

| path | contents |
|---|---|
| `agenda.md` | the working plan between sessions: current best, in flight, next up, decision log |
| `literature/papers/` | paper cards: claims with quotes, protocol, published results, ambiguities, ideas |
| `literature/techniques/` | ideas reported across several papers, and what they did here |
| `literature/queries.jsonl` | searches already made (automatic) |
| `experiments/*.md` | experiment records: hypothesis, decision rule, stage, runs, result |
| `experiments/runs.jsonl` | one record per training run: config, metrics, cost, code version (automatic) |
| `experiments/test_ledger.jsonl` | every test-set evaluation and its reason (automatic) |
| `issues/` | problems seen in runs: symptom, diagnosis, literature, candidate fixes, resolution, and the step (`phase`) of the study that fixes them |
| `procedural/lessons/` | strategies, fixes and pitfalls with evidence and a status |
| `procedural/playbooks/` | step-by-step procedures |

`.index/` holds the search index; it is derived from these files and git-ignored.
Study reports (paper-ready write-ups with figures, tables and BibTeX) are in `../reports/`, generated
from this memory by `labmind writeup`.
Validated, general lessons are promoted to `~/.labmind/memory` for use in other projects.
