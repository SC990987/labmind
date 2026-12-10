# Literature work
Searching, triaging, reading selectively, and writing paper cards that an experiment can rely on.

## Search
- `labmind lit search "<2-5 keywords>"`; arXiv field syntax works: `ti:transformer AND cat:cs.LG`,
  `au:Gorishniy`, `abs:"tabular data"`. `--cat` restricts categories, `--sort submitted` finds recent work.
- Previous searches are in `memory/literature/queries.jsonl`; do not repeat them.
- Forward citations: `labmind lit citations <arxiv id> --query "<task words>" [--source inspire]`
  (INSPIRE for high-energy physics). Backward: `labmind lit references <id>`.
- Check `labmind memory search` first: the paper may already have a card (here or global).

## Searching for a fix to a problem
When the question is an issue (a measured problem in the runs), the symptom is not what papers
call it. Search several phrasings: the symptom, the suspected mechanism, and the terms other
fields use for that mechanism; then follow forward citations of the first relevant hit and read
related-work sections, which list the competing fixes. Record the phrasings and the papers in
the issue's Literature section (`labmind guide diagnosis`).

## Triage
Read abstracts only, then fetch at most a handful per question. Prefer: same task or dataset,
reported numbers on a comparable protocol, released code, recent and well-cited.

## Read selectively
- `labmind lit get <id>` fetches the LaTeX source, indexes it and opens a card pre-filled
  with metadata, abstract and BibTeX.
- `labmind lit sections <id>`, then `labmind lit read <id> <section>`; `labmind lit tables <id>`
  for published results. Never read a whole paper when two sections answer the question.
- No LaTeX source (PDF only): read the PDF directly with your file-reading tool, page ranges only.

## Write the card (memory/literature/papers/arxiv-<id>.md)
- **Claims**: one bullet per claim with a verbatim quote and its location
  (`Sec. Methods`, `Table 1`, `Eq. 3`). Distinguish what is shown from what is suggested.
- **Training protocol**: everything needed to re-run, each item marked *stated*,
  *inferred (from what)* or *unknown*. Splits and the stopping rule are the usual gaps.
- **Published results**: exact numbers, uncertainty, number of runs, split, location. Copy them
  into `benchmarks/<id>.yaml` (`labmind guide rigor` explains what a fair comparison needs).
  Look beyond the headline table: supplementary tables often hold a better number.
- **Ambiguities**: anything unspecified or contradictory (e.g. layer counts that do not match
  stated parameter counts), and how it was resolved: released code beats inference.
- **Ideas to test**: hypotheses for this task with expected effect and cost.
- Set `status: read` (lint then requires the protocol, results and ambiguities sections).

## Techniques
When several papers describe one idea (a schedule, a normalization, an embedding), write a
technique note that aggregates their reported effects; its status records what it did here.

## Citing papers
No card, no citation. A paper is cited (in a report, a technique note, an update to the human)
only once it has a card made by `labmind lit get`, which builds the card from arXiv's record, so
title, authors and year come from the source and not from recollection.
- `labmind lit verify <ids>` checks cards against arXiv and the DOI registry; a verdict of
  FABRICATED OR WRONG or NO CARD means the paper must not be cited until the card is fixed.
  `labmind lit verify --report <id>` checks every paper a report cites or relies on, and
  lists citations in its text that match no card.
- `labmind lit bibtex <id> --source inspire --write` (high-energy physics; `--source s2`
  otherwise) replaces the card's BibTeX with the entry from the authoritative database. Copy
  BibTeX from nowhere else.
- In a report, cite as `[@BibTeXKey]` (the key in the card's Citation section) or `arxiv:<id>`.
  Every claim, number or quotation attributed to a paper must be on its card with a location,
  or in the paper's text (`labmind lit read`, `labmind lit tables`).
- A paper known only from memory, with no arXiv record or DOI that can be fetched, is not
  cited; say what is missing instead.
