---
name: research
description: Research a question in the literature for this ML project and turn it into ranked, cited hypotheses (arXiv search, citation graph, paper cards). Use when asked to find ways to improve a model, what the literature says about a method, dataset or result, or how to fix a problem seen in the runs (an issue id).
argument-hint: "<question, topic or issue id>"
---
<!-- labmind:generated {{version}}: refresh with `labmind init --upgrade-agents` (local edits are overwritten) -->

Research question: $ARGUMENTS

1. Run `labmind status` and `labmind memory search "<keywords>"` to see what project and global memory
   already hold on this question. If the argument is an issue id (I...), use the fix-issue skill instead: its
   step 2 runs this search and its later steps test the fixes and document them.
2. Delegate the search and reading to the literature-scout subagent. Give it the question, the task summary
   (TASK.md), what memory already holds, and for an issue: the symptom with its numbers, what the diagnosis
   ruled out, and the setting (data type, model, scale). Ask for ranked hypotheses with evidence; for a
   problem, ask it to search under the names other fields give the same mechanism, since papers describe their
   fix in their own terms.
3. Check that the cards it wrote exist, were made by `labmind lit get`, and cite locations for their numbers;
   `labmind lit verify <paper ids>` must pass. Never cite a paper without a card.
4. For each hypothesis worth testing, open an experiment record:
   `labmind memory new experiment --title "<change>" --set hypothesis="<prediction>"` with its decision rule
   and sources (paper ids, and the issue id it addresses). For an issue, state the rule on the metric that
   showed the problem and on the primary metric, then link it:
   `labmind memory set <issue id> experiments+=<experiment id> status=investigating`, and fill the issue's
   Literature and Candidate fixes sections.
5. Update `memory/agenda.md` "Next up", ranked by expected gain per unit of compute, and summarize for the
   user: hypotheses, evidence, estimated cost.
