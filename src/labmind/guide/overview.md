# labmind overview
How the pieces fit: the human/agent split, the loop, the three memories, and the commands.

## The split

* **You (the agent)** read the literature, form hypotheses, write training code and
  configs, smoke-test them, write a queue of runs, and analyze results afterwards.
* **The human** runs the queue whenever the machine is free:
  `labmind queue run queue/<name>.yaml`. Training needs no agent and spends no tokens.
  Runs checkpoint and resume, so interruptions cost nothing.
* Between sessions, state lives on disk: `memory/agenda.md` (the plan), run directories,
  `memory/experiments/runs.jsonl` (written automatically when a run finishes), and the
  memory files. Start every session with `labmind status`.

## The loop

orient → research → hypothesize → implement → smoke-test → queue → (human runs it) → analyze → consolidate

Details: `labmind guide loop`.

## The three memories

| memory | what | where | written by |
|---|---|---|---|
| literature | paper cards, technique notes, fetched sources | `memory/literature/`, `literature_src/` | literature work |
| experimental | run records, test ledger, experiment records | `memory/experiments/` | training code (automatic), analysis |
| procedural | lessons (strategy, fix, pitfall) with evidence; playbooks | `memory/procedural/` | consolidation |

Papers produce hypotheses; experiments decide which become lessons. Lessons that hold
up are promoted to global memory (`~/.labmind/memory`) and reach every later project.
Details: `labmind guide memory`.

## Commands (all accept --json)

```
labmind status                         where things stand (run first)
labmind report [runs|latest]           compact run reports
labmind compare <runs|experiment>      seeds pooled, differing config keys, significance
labmind leaderboard                    best configs by validation metric
labmind queue run|status|list          offline batches
labmind memory search "<query>"        search all memory and paper sources
labmind memory new <type> --title ...  create paper/technique/experiment/lesson/playbook
labmind memory set <id> key=value      update front matter (status, result, evidence)
labmind memory lint                    evidence and consistency rules
labmind lit search "<keywords>"        arXiv search
labmind lit get <arxiv id>             fetch source, index it, open a paper card
labmind lit sections|read|tables <id>  read only what you need
labmind lit citations <id> --query ... follow-ups that cite a paper
labmind delong|ensemble                paired AUC tests and ensembles from saved scores
labmind guide <topic>                  overview loop literature experiments analysis rigor memory training-contract
```
