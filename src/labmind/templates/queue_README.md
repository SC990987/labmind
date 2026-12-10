# Queues

Each file here is a batch of training runs written by the agent for you to run when the machine is free:

```bash
labmind queue status queue/<file>.yaml     # what will run, what is done, time left
labmind queue run queue/<file>.yaml        # run it (add --notify for a desktop notification at the end)
```

Runs checkpoint as they go. Press Ctrl-C once to stop cleanly (the current run saves a checkpoint);
run the same command again to resume. Finished runs are skipped. Afterwards, ask the agent to analyze
(`/analyze` in Claude Code).
