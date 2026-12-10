# labmind overview
How the pieces fit: the human/agent split, the loop, the three memories, and the commands.

## The split

* **You (the agent)** read the literature, form hypotheses, write training code and
  configs, smoke-test them, write a queue of runs, and analyze results afterwards.
* **The human** runs the queue whenever the machine is free:
  `labmind queue run queue/<name>.yaml`, or submits it to a Slurm cluster with the same
  command and a cluster executor (`labmind guide hpc`). Training needs no agent and spends
  no tokens. Runs checkpoint and resume, so interruptions cost nothing.
* Between sessions, state lives on disk: `memory/agenda.md` (the plan), run directories,
  `memory/experiments/runs.jsonl` (written automatically when a run finishes), and the
  memory files. Start every session with `labmind status`.

## The loop

orient → research → hypothesize → implement → smoke-test → queue → (human runs it) → analyze → consolidate

Details: `labmind guide loop`. With a dataset but no paper to reproduce, start with
`labmind guide kickoff`. Problems seen in the results (not only the score) drive what to read
and try next: each one becomes an issue taken through the fix workflow, from its evidence to
the best model, with the user told what happens at every step (`labmind guide diagnosis`).
Every study ends in a paper-ready report in `reports/` (`labmind guide reporting`).

## The three memories

| memory | what | where | written by |
|---|---|---|---|
| literature | paper cards, technique notes, fetched sources | `memory/literature/`, `literature_src/` | literature work |
| experimental | run records, test ledger, experiment records, issues | `memory/experiments/`, `memory/issues/` | training code (automatic), analysis |
| procedural | lessons (strategy, fix, pitfall) with evidence; playbooks | `memory/procedural/` | consolidation |

Papers and issues (problems seen in runs) produce hypotheses; experiments decide which become lessons. Lessons that hold
up are promoted to global memory (`~/.labmind/memory`) and reach every later project.
Details: `labmind guide memory`.

## Commands (all accept --json)

```
labmind status                         where things stand (run first)
labmind report [runs|latest]           compact run reports
labmind compare <runs|experiment>      seeds pooled, differing config keys, significance
                                       (--also <metric>: another metric at the selected checkpoint)
labmind leaderboard                    best configs by validation metric
labmind queue run|status|list|reset    offline batches (local or Slurm)
labmind executors                      where jobs can run
labmind job submit|list                other Slurm jobs (data preparation, evaluation, ...)
labmind memory search "<query>"        search all memory and paper sources
labmind memory new <type> --title ...  create paper/technique/experiment/issue/lesson/playbook
labmind memory set <id> key=value      update front matter (status, result, evidence)
labmind memory lint                    evidence and consistency rules
labmind lit search "<keywords>"        arXiv search
labmind lit get <arxiv id>             fetch source, index it, open a paper card
labmind lit sections|read|tables <id>  read only what you need
labmind lit citations <id> --query ... follow-ups that cite a paper
labmind lit verify [ids|--report <id>] check paper cards against arXiv (and the DOI registry)
labmind lit bibtex <id> [--write]      authoritative BibTeX from INSPIRE, Semantic Scholar or arXiv
labmind writeup [id...]                create or refresh study reports in reports/
labmind delong|ensemble                paired AUC tests and ensembles from saved scores
labmind guide <topic>                  overview loop kickoff literature experiments analysis diagnosis
                                       rigor memory reporting writing training-contract hpc
```
