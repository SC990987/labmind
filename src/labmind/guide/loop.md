# The research loop
Seven steps from "where are we" to "what did we learn", and what each one leaves on disk.

## 1. Orient (every session, cheap)
- `labmind status`, then read `memory/agenda.md` and the task file (TASK.md).
- If runs finished since the agenda's "In flight" was written, go to step 6 first.
- Before proposing anything: `labmind memory search "<topic>"` (lessons and past
  experiments may already answer it, including from other projects).

## 2. Research (when a decision needs evidence)
- Delegate to the literature scout when available. Search, triage by abstract, read
  sections selectively, write paper cards. See `labmind guide literature`.
- Forward citations of the key paper (`labmind lit citations <id> --query "<task words>"`)
  are the fastest way to learn whether someone already beat it, and how.

## 3. Hypothesize
- Each hypothesis is an experiment record: `labmind memory new experiment --title ...`
  with the hypothesis, the evidence behind it, the expected effect, the cost, and a
  **decision rule fixed before seeing results**.
- Rank by expected gain per unit of compute. Cheap and decisive first.

## 4. Implement
- Minimal changes to training code and configs; new behaviour behind a config key with
  the old behaviour as default, so earlier configs keep their meaning (and hashes).
- Add or update tests for anything that affects correctness (resume, splits, metrics).

## 5. Smoke-test
- Run every new config for a minute on a data subset (`data.train_limit=...`,
  `train.max_epochs=1`) before queueing it. A queue that fails at 2 a.m. wastes a night.
- Run the project's tests.

## 6. Hand off
- Write `queue/<NNN>-<name>.yaml` (screening runs before full runs; seeds; estimated hours
  from `memory/experiments/runs.jsonl` throughput). Check `labmind queue status <file>`.
- Update the agenda "In flight": what the queue tests, what to look at afterwards.
- Tell the human the exact command and the expected duration. Then stop spending tokens.

## 7. Analyze, then consolidate
- `labmind report`, `labmind compare`, `labmind leaderboard`. See `labmind guide analysis`.
- Close the loop in memory: experiment record (status, result, runs, effect with
  uncertainty), lessons created or moved along hypothesis → supported → validated (or
  deprecated), technique status, agenda (current best, decision log, next up).
- `labmind memory lint` must be clean of errors before the session ends.
