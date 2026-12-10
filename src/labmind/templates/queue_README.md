# Queues

Each file here is a batch of training runs written by the agent for you to run when the machine is free:

```bash
labmind queue status queue/<file>.yaml     # what will run, what is done, time left
labmind queue run queue/<file>.yaml        # run it (add --notify for a desktop notification at the end)
```

Runs checkpoint as they go. Press Ctrl-C once to stop cleanly (the current run saves a checkpoint);
run the same command again to resume. Finished runs are skipped. Afterwards, ask the agent to analyze
(`/analyze` in Claude Code). If the queue tests fixes for an issue, or trains an issue's final model,
the analysis continues that study where it stopped and the agent tells you what it found.

An entry's `record: <experiment id>` names the experiment its runs belong to; the reports in
`reports/` group runs by it.

On a Slurm cluster (a queue with `executor: <name>`, or `--executor <name>`), the same `queue run`
submits one job per pending run and returns; `queue status` shows the Slurm job states, and runs
near their time limit checkpoint and resubmit themselves. See `labmind guide hpc`.

To start a queue over from scratch: `labmind queue reset queue/<file>.yaml` shows what would be
archived, and `--yes` moves its run directories to `runs/_archive/`.
