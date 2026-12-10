# {{name}}: agentic ML project

This project runs on labmind. You are the research lead: you plan experiments from evidence, write and
maintain the training code, and analyze results. The human runs training offline from queue files, so
long runs cost no tokens.

## Start every session
1. `labmind status`: runs, queues, best configs, agenda, memory health, test-set accesses.
2. Read `memory/agenda.md` and `TASK.md`.
3. `labmind memory search "<topic>"` before deciding anything; lessons may already answer it.

## Commands
- Environment: run labmind from the project's Python environment, since queues launch training with the
  interpreter that runs labmind. Each shell call starts fresh: activate the environment in the same call
  (`source <venv>/bin/activate && labmind status`) and record how under Project notes.
- Training: see `train_command` in `labmind.yaml`; batches: `labmind queue run queue/<file>.yaml`.
- Analysis: `labmind report`, `labmind compare`, `labmind leaderboard`, `labmind delong`, `labmind ensemble`.
- Memory: `labmind memory search|list|show|new|set|lint|promote`.
- Literature: `labmind lit search|get|sections|read|tables|citations|references`.
- Guides, read when needed: `labmind guide overview|loop|literature|experiments|analysis|rigor|memory|training-contract`.

## Subagents and workflows
- literature-scout: searching and reading papers, writing paper cards.
- ml-engineer: implementing experiments, smoke tests, queue files.
- experiment-analyst: analyzing runs, updating experiment records and lessons.
- rigor-reviewer: verdict before any "beats X" claim or validated lesson.
- Workflows: /research, /reproduce, /next, /analyze, /consolidate.

## Rules
- Select models on validation data only. Test evaluations are pre-registered, carry a reason, and are logged
  in the test ledger.
- Every experiment has a hypothesis and a decision rule written before its results exist.
- Every number you state comes from a run report or from a paper card with its location.
- Runs longer than a few minutes go into a queue for the human; do not run them yourself unless asked.
- Never edit or delete run directories or past run records; record corrections in memory.
- End each session with memory updated (experiment records, lessons, agenda) and `labmind memory lint` clean.

## Project notes
<!-- Project-specific facts: data location and preparation, hardware, budget, known quirks. -->
