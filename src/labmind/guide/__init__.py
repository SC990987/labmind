"""Operating guides for agents, shipped with the package (``labmind guide``).

Static, versioned procedure: how to run the loop, start from a dataset, read
papers, design and analyze experiments, diagnose and fix problems, keep memory,
write study reports and their prose, write training code that fits the run
contract, and run on a Slurm cluster. Project-specific and learned procedure
lives in procedural memory.
"""

from __future__ import annotations

from importlib import resources

TOPICS = ["overview", "loop", "kickoff", "literature", "experiments", "analysis", "diagnosis", "rigor", "memory",
          "reporting", "writing", "training-contract", "hpc"]


def _read(name: str) -> str:
    return resources.files("labmind.guide").joinpath(f"{name}.md").read_text(encoding="utf-8")


def list_topics() -> list[dict[str, str]]:
    out = []
    for name in TOPICS:
        text = _read(name)
        summary = next((ln.strip() for ln in text.splitlines()[1:] if ln.strip()), "")
        out.append({"topic": name, "summary": summary})
    return out


def get_topic(name: str) -> str:
    if name not in TOPICS:
        raise LookupError(f"no guide topic {name!r}; topics: {', '.join(TOPICS)}")
    return _read(name)
