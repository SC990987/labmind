# Project memory

Human-readable, git-tracked memory of this project, kept by the agent with `labmind memory ...`.

| path | contents |
|---|---|
| `agenda.md` | the working plan between sessions: current best, in flight, next up, decision log |
| `literature/papers/` | paper cards: claims with quotes, protocol, published results, ambiguities, ideas |
| `literature/techniques/` | ideas reported across several papers, and what they did here |
| `literature/queries.jsonl` | searches already made (automatic) |
| `experiments/*.md` | experiment records: hypothesis, decision rule, runs, result |
| `experiments/runs.jsonl` | one record per training run: config, metrics, cost, code version (automatic) |
| `experiments/test_ledger.jsonl` | every test-set evaluation and its reason (automatic) |
| `procedural/lessons/` | strategies, fixes and pitfalls with evidence and a status |
| `procedural/playbooks/` | step-by-step procedures |

`.index/` holds the search index; it is derived from these files and git-ignored.
Validated, general lessons are promoted to `~/.labmind/memory` for use in other projects.
