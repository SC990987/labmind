---
name: reproduce
description: Set up a faithful reproduction of a paper's published results in this project. Writes the paper card, a machine-readable benchmark, protocol-matched configs, a smoke test and a queue for the human to run.
argument-hint: "<arxiv id> [which result]"
disable-model-invocation: true
---
<!-- labmind:generated {{version}}: refresh with `labmind init --upgrade-agents` (local edits are overwritten) -->

Reproduce: $ARGUMENTS

1. `labmind lit get <arxiv id>`; read the abstract, methods, experiments and tables
   (`labmind lit sections`, `labmind lit read`, `labmind lit tables`). If the paper links released code,
   read it: split rows, layer counts, stopping rules and regularization conventions often differ from the text.
2. Complete the paper card: protocol items marked stated / inferred / unknown, ambiguities and how each was
   resolved. Write `benchmarks/<id>.yaml` with every published number on this task (headline and
   supplementary), its uncertainty, number of runs, location, and the protocol.
3. Write configs that implement the protocol exactly, each pointing at its entry with
   `benchmark: {id: <id>, key: <entry>}`. Evaluating the final model on test is legitimate for a fixed,
   pre-registered reproduction; record the reason.
4. Smoke-test each config. Queue one seed of the main result first (it measures cost), then the remaining
   seeds and settings as separate queues.
5. Open an experiment record (hypothesis: "reproduces within the published uncertainty"), update the agenda,
   and give the user the exact command and the expected duration.
