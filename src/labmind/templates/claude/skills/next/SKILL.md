---
name: next
description: Plan the next batch of experiments from the agenda, open issues, memory and latest results; implement and smoke-test them; write a queue file for the human to run offline or submit to the cluster.
argument-hint: "[time budget, e.g. 8h or 200 GPU-hours] [focus]"
disable-model-invocation: true
---
<!-- labmind:generated {{version}}: refresh with `labmind init --upgrade-agents` (local edits are overwritten) -->

Plan the next batch: $ARGUMENTS

1. `labmind status`; read `memory/agenda.md` "Next up", the planned experiment records and the open issues; run
   `labmind memory search` for relevant lessons (global memory included) so validated strategies are used and
   known pitfalls avoided.
2. Choose experiments by expected gain per unit of compute within the budget. Issues with a fix study in
   progress (`labmind status` shows their step) are run by the fix-issue skill; plan around their queues. Screen
   new ideas at reduced fidelity; confirm screened winners at full fidelity with seeds.
3. Decide where it runs: this machine (`executor: local`), or the cluster if `labmind executors` lists a Slurm
   executor and the batch exceeds what runs locally overnight (`labmind guide hpc`).
4. Delegate implementation to the ml-engineer subagent (code, configs, tests, smoke tests, queue file with
   `estimated_hours`, and `executor` / `resources` for the cluster).
5. Verify: tests pass, `labmind queue run <file> --dry-run` lists the intended jobs (and shows the first Slurm
   script), and the estimate fits the budget.
6. Update the experiment records (`status=queued`, `queue=<file>`) and the agenda's "In flight" with what to
   look at when the queue finishes.
7. Tell the user the exact command and the expected duration: `labmind queue run queue/<file>.yaml --notify`
   locally, or `labmind queue run queue/<file>.yaml` on the cluster's login node (it submits and returns;
   progress with `labmind queue status queue/<file>.yaml`). Submit yourself only if the user asked you to.
