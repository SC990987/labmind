"""labmind: the agentic machine-learning research loop.

A coding agent (Claude Code, Codex, OpenCode, ...) uses labmind to
run ML projects as a sequence of hypotheses tested by experiments:

* ``labmind.config``      YAML configs with ``extends``, dotted overrides, hashes
* ``labmind.tracking``    the run-directory contract training code writes
* ``labmind.checkpoint``  atomic checkpoints with RNG state, for exact resume
* ``labmind.report``      compact, token-cheap run reports and comparisons
* ``labmind.stats``       seed statistics, DeLong AUC tests, published-result tests
* ``labmind.queue``       idempotent, resumable batches the human runs offline
* ``labmind.executors``   where batches run: locally or as Slurm jobs (``labmind.slurm``)
* ``labmind.memory``      literature, experimental and procedural memory
* ``labmind.literature``  arXiv, Semantic Scholar and INSPIRE access

The training code itself belongs to each project; labmind only asks that it
writes runs in the documented contract (``labmind guide training-contract``).
"""

__version__ = "0.2.0"
