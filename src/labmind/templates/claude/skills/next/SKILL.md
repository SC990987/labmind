---
name: next
description: Plan the next batch of experiments from the agenda, memory and latest results; implement and smoke-test them; write a queue file for the human to run offline.
argument-hint: "[time budget, e.g. 8h] [focus]"
disable-model-invocation: true
---
<!-- labmind:generated {{version}}: refresh with `labmind init --upgrade-agents` (local edits are overwritten) -->

Plan the next batch: $ARGUMENTS

1. `labmind status`; read `memory/agenda.md` "Next up" and the planned experiment records; run
   `labmind memory search` for relevant lessons (global memory included) so validated strategies are used and
   known pitfalls avoided.
2. Choose experiments by expected gain per unit of compute within the budget: screening runs at reduced
   fidelity for new ideas, full-fidelity confirmation with seeds for screened winners.
3. Delegate implementation to the ml-engineer subagent (code, configs, tests, smoke tests, queue file).
4. Verify: tests pass, `labmind queue run <file> --dry-run` lists the intended jobs, and `estimated_hours`
   fits the budget.
5. Update the experiment records (`status=queued`, `queue=<file>`) and the agenda's "In flight" with what to
   look at when the queue finishes.
6. Tell the user the exact command, e.g. `labmind queue run queue/<file>.yaml --notify`, and the expected duration.
