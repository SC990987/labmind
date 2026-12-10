---
name: analyze
description: Analyze training runs that finished or are in progress, decide experiments by their pre-stated rules, and update experimental and procedural memory. Use after a queue has run or when asked how training went.
argument-hint: "[run ids | experiment name | latest]"
---
<!-- labmind:generated {{version}}: refresh with `labmind init --upgrade-agents` (local edits are overwritten) -->

Analyze: $ARGUMENTS (default: everything that finished since `memory/agenda.md` "In flight" was written)

1. `labmind status`; identify the runs and their experiment records.
2. Delegate to the experiment-analyst subagent with the runs, the experiment ids and the benchmark entry if any.
3. Review its conclusions. Before stating that anything beats a baseline or a published result, get a verdict
   from the rigor-reviewer subagent and report its caveats.
4. Check that memory is updated (experiment records, lessons, agenda) and `labmind memory lint` is clean.
5. Report to the user: results with uncertainty, decisions, anomalies, and the recommended next batch
   (offer `/next`).
