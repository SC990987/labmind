# labmind

An agentic machine-learning research loop. A coding agent (Claude Code, or any agent that reads
`AGENTS.md`) acts as the research lead. It reads papers, writes and maintains reproducible training
code, plans experiments, and analyzes the results. You run the training on your own hardware whenever
it suits you, with no agent attached and no tokens spent. labmind supplies the parts that make this
work: run tracking with exact resume, offline queues, compact analysis and statistics, an arXiv
literature tool, and three kinds of memory that persist across sessions and projects.

```
 agent session                                      you, offline
 ─────────────                                      ────────────
 status → memory → literature → hypothesis
        → code + configs + smoke test
        → queue/<name>.yaml  ─────────────────────▶  labmind queue run queue/<name>.yaml
                                                     (checkpoints; Ctrl-C and rerun resumes)
 analyze ◀── runs/ (metrics, evals, scores) ◀──────  runs finish
        → experiment record, lessons, agenda
```

## Install

```bash
python3 -m venv .venv && . .venv/bin/activate     # see the macOS note below
pip install labmind                               # core: numpy + PyYAML
pip install "labmind[torch]"                      # adds torch, for training code and checkpoints
```

To work on labmind itself, install a checkout in editable mode instead: `pip install -e "/path/to/labmind[dev]"`.

**macOS:**
- If the project is in an iCloud-synced folder such as `~/Documents`, name the venv `.venv.nosync` so
  iCloud skips it. Python 3.13 and later ignore `.pth` files that carry the hidden flag, so an editable
  install synced through iCloud can stop importing; Python's verbose mode then prints
  "Skipping hidden .pth file". `chflags nohidden` on the file fixes it.
- python.org builds ship without CA certificates. labmind falls back to `certifi` or `/etc/ssl/cert.pem`
  on its own; `SSL_CERT_FILE` overrides both.

## Start a project

```bash
cd my-project
labmind init                    # labmind.yaml, TASK.md, CLAUDE.md (+ AGENTS.md link), memory/, queue/, .claude/
```

1. In `labmind.yaml`, set `train_command`, `primary_metric` and `primary_split`.
2. Describe the task, data, protocol and reference results in `TASK.md`.
3. Write training code that follows the run contract (`labmind guide training-contract`), or let the
   agent write it.
4. Start your agent in the directory. In Claude Code the subagents and slash commands are already
   installed:

| workflow | what it does |
|---|---|
| `/research <question>` | searches memory and literature, then writes ranked hypotheses with decision rules |
| `/reproduce <arxiv id>` | reads the paper into a card and a benchmark file, implements the protocol, queues a faithful reproduction |
| `/next` | picks the next experiment from the agenda and evidence, implements it, smoke-tests it and queues it |
| `/analyze [runs]` | after a queue finishes: reports, statistics, experiment record, lessons, agenda |
| `/consolidate` | merges and re-grades lessons, promotes the general ones to global memory |

| subagent | role |
|---|---|
| literature-scout | finds and reads papers; writes paper cards and benchmark entries with exact quotes and locations |
| ml-engineer | implements changes behind config keys; writes tests, smoke runs and queue files |
| experiment-analyst | turns finished runs into verdicts and records |
| rigor-reviewer | adversarial check before any "beats the paper" claim or validated lesson |

Refresh the generated agent files after upgrading labmind with `labmind init --upgrade-agents`. Only
files that still carry the generated marker are overwritten.

## Commands

Every command accepts `--json` and `-C <project dir>`.

```
labmind status                               runs, queues, best configs, agenda, memory health, test-set accesses
labmind runs | report | compare | leaderboard
labmind delong <run_a> <run_b> [--split val] paired AUC test from saved scores
labmind ensemble <runs> [--split val]        AUC of averaged scores vs the best member
labmind queue run|status|list                offline batches (idempotent and resumable)
labmind test-ledger                          every test-set evaluation and its reason
labmind memory search|list|show|new|set|lint|reindex|sync-runs|promote|adopt
labmind lit search|get|sections|read|tables|citations|references|queries
labmind benchmarks [id]                      published results with locations
labmind guide [topic]                        the operating guides the agent follows
```

## How it fits together

**Runs.** A run's id is `<experiment>/<config hash>-s<seed>`. It is a function of the config:
`experiment`, `seed`, `runtime` and `benchmark` are excluded from the hash, everything else counts.
Launching the same config and seed again therefore resumes the run, or skips it if it is complete.
That is what makes queues idempotent. Checkpoints hold the model, the optimizer, the position inside
the epoch and every RNG state, and data order is a function of (seed, epoch), so a resumed run is
bit-identical to an uninterrupted one. Run layout:

```
runs/<experiment>/<hash>-s<seed>/
  config.yaml   meta.json (code version, environment)   status.json (state, heartbeat)
  metrics.jsonl (train/eval/event lines)   summary.json   code.diff   stdout.log
  checkpoints/last.pt, best.pt   eval/<split>.json, eval/<split>_scores.npz
```

**Analysis.** Reports compress a run into a few lines: curve shape and trend against noise, best and
last values, generalization gap, schedule, events, cost. Comparisons pool seeds, show only the config
keys that differ, and test the difference (Welch). Paired DeLong tests and ensembles reuse the saved
scores, so nothing is re-inferred. Published results live in `benchmarks/<id>.yaml` with their
table or figure location. A comparison against them reports a verdict, and a validation-split proxy is
labelled as such.

**Test-set hygiene.** Models are selected on validation data. Every test-set evaluation is appended to
`memory/experiments/test_ledger.jsonl` with its reason, and `status` shows the running count. Repeated
looks at the test set are visible instead of silent.

**Memory.** Everything is Markdown with YAML front matter, kept in git and searched with SQLite FTS5
(BM25):

- *literature*: paper cards (claims with verbatim quotes and locations, protocol, published results,
  ambiguities, ideas) and technique notes;
- *experimental*: experiment records (hypothesis, decision rule, result), an automatic record of every
  run with its config, metrics, cost and code version, and the test ledger;
- *procedural*: lessons (strategies, fixes, pitfalls) and playbooks.

A lesson earns its status from evidence:

```
hypothesis → supported (1 piece of evidence) → validated (2 independent pieces) → deprecated (contradicted, with a reason)
```

`memory lint` enforces these counts and the field values. `memory promote` copies a validated lesson to
`~/.labmind/memory` (or `$LABMIND_HOME`), where every later project's searches find it. This is how the
system's knowledge changes over time: papers suggest hypotheses, and experiments decide which ones
become lessons.

**Why lexical search rather than embeddings (RAG).** The memory is small, technical and full of exact
tokens: hyperparameter names, numbers, method names, arXiv ids. BM25 finds these exactly and needs no
model, network or re-embedding step. Search results point at whole, human-readable documents, which
the agent then reads. The index sits behind one class (`labmind.memory.index.MemoryIndex`), so an
embedding or hybrid index can replace it if a memory ever grows past what BM25 handles well.

**Literature.** The arXiv client is built on the standard library alone. It searches the official API
(rate-limited to one request every 3 s, as arXiv asks), fetches LaTeX sources with safe extraction,
splits them into sections and tables for selective reading, and writes a paper card pre-filled with
metadata, the verbatim abstract and BibTeX. Forward and backward citations come from Semantic Scholar
(set `S2_API_KEY` for higher limits) or INSPIRE-HEP. Requests send a generic User-Agent and the query
only. Searches are logged, so later sessions don't repeat them.

## Using labmind from other agent frameworks

The CLI is a thin layer over `labmind.api`: one function per operation, JSON-serializable dicts in
and out, docstrings written as tool descriptions, no torch import. Any tool framework can wrap it. For
example, an MCP server takes a few lines with the MCP Python SDK (not a dependency of labmind):

```python
from mcp.server.fastmcp import FastMCP
from labmind import api

server = FastMCP("labmind")
for fn in (api.status, api.report, api.compare, api.leaderboard, api.memory_search, api.memory_show,
           api.memory_new, api.memory_set, api.lit_search, api.lit_get, api.lit_read, api.lit_citations):
    server.tool()(fn)
server.run()
```

Every function takes `project_dir`, so a long-running server can serve several projects.
`api.queue_run` writes progress to stderr, so stdio protocols stay clean. Queues are still best left
to a human or a scheduler, because they take hours.

## Development

```bash
pip install -e ".[dev]" && pytest          # offline; the scipy/sklearn/torch checks run when those are installed
```

## License

MIT; see [LICENSE](LICENSE).
