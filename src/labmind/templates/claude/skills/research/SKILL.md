---
name: research
description: Research a question in the literature for this ML project and turn it into ranked, cited hypotheses (arXiv search, citation graph, paper cards). Use when asked to find ways to improve a model or what the literature says about a method, dataset or result.
argument-hint: "<question or topic>"
---
<!-- labmind:generated {{version}}: refresh with `labmind init --upgrade-agents` (local edits are overwritten) -->

Research question: $ARGUMENTS

1. Run `labmind status` and `labmind memory search "<keywords>"` to see what project and global memory
   already hold on this question.
2. Delegate the search and reading to the literature-scout subagent. Give it the question, the task summary
   (TASK.md) and what memory already holds, and ask for ranked hypotheses with evidence.
3. Check that the cards it wrote exist and cite locations for their numbers.
4. For each hypothesis worth testing, open an experiment record:
   `labmind memory new experiment --title "<change>" --set hypothesis="<prediction>"` and write its decision
   rule and sources.
5. Update `memory/agenda.md` "Next up", ranked by expected gain per unit of compute, and summarize for the
   user: hypotheses, evidence, estimated cost.
