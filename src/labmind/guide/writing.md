# Writing
How to write reports, captions and updates to the user: specific, sourced prose for experts that does not read as machine-written.

These rules govern the prose of `reports/` (everything outside the generated blocks), figure captions, and the
updates you give the user. Memory records keep their terse formats, but the rules on numbers and sources apply
there too. If the user has a writing skill or writing guidelines of their own (named in CLAUDE.md, or available
as a skill), follow them where they differ from this guide; facts that belong to one project, such as its
audience, venue or notation, go in that project's CLAUDE.md.

## Before writing
- The reader of a report is a researcher in the field who did not take part in the project and may turn the
  report into a paper or a thesis chapter. Write for that reader.
- Follow the report's template: its sections and their order, and the length budget in each section's comment.
- Build on the records: run reports, the generated tables, experiment records, the issue, the paper cards and the
  papers' own text. Use nothing the user has not approved, and nothing from outside the project.

## Length
- Keep each section within its budget, and plan the content to it. Detailed does not mean long: cover the result
  and its evidence in depth and leave out tangents.
- When shortening, keep the substance and every citation, and cut repetition and tangents first.

## Style
- Write scholarly prose for experts. Give the real numbers, the mathematics of a method where it matters (define
  every symbol, give units) and the mechanism behind an effect.
- Prefer the specific fact to the general description. Say what was measured, with its numbers: "border-region
  AUC rose from 0.800 ± 0.005 to 0.846 ± 0.002 over three seeds (Welch p < 0.001)", not "a significant
  improvement". Generic praise could describe any topic and says nothing.
- Use plain words: use (not utilize), try (not attempt), show (not showcase).
- Make definite statements where the evidence supports them, and give uncertainty as numbers instead of
  blurring every claim into a hedge.
- Vary sentence length and structure. Mix short and long sentences, and use semicolons, colons and parentheses
  where they fit. A run of short sentences joined only by commas and full stops reads as machine-written.
- Keep notation, terms, abbreviations and units the same throughout, and use the names the records use (metric
  names, config keys, experiment ids). Use the same term for the same thing every time; in technical writing a
  new word suggests a new meaning.
- Describe the work itself in neutral terms ("The control arm keeps zero padding", "Three fixes were screened at
  20 epochs"). The report does not say that the agent or the user did the work.

## Patterns that read as machine-written
This section follows Wikipedia's guide "Signs of AI writing" and its Style and Markup subpages, as read in
December 2026. Most of these patterns point to a deeper problem, usually a sentence with no specific content or a
claim the evidence does not support. Fix that problem: state the specific fact, cite the source that makes the
claim, or delete the sentence. Swapping in a synonym fixes nothing. Do not overcorrect either: correct grammar,
formal vocabulary and an occasional transition word are fine, and a technical term with a precise meaning is
always allowed, even when a word in it appears below ("robust loss", "key-value cache"). The lists do not replace
reading: review whole passages for the patterns. `labmind writeup` flags the mechanical ones.

### Claims and emphasis
- Do not inflate significance ("stands as a testament", "plays a crucial role", "marks a shift", "sets the stage
  for", "the evolving landscape", "underscores its importance"). When significance needs stating, state it as a
  specific claim with its evidence: what the result enables, and by how much.
- Do not concede that a detail is minor and then argue for its importance.
- Do not end a sentence with an "-ing" phrase that comments on it ("..., highlighting the importance of ...",
  "..., underscoring ...", "..., ensuring ..."). Make the point in its own sentence with its evidence, or delete it.
- State relations exactly ("increases", "is computed from", "replaces"), not "is associated with" or "is
  connected to".
- Keep the tone neutral, without promotional words ("profound", "renowned", "rich", "vibrant").
- Do not write about the state of the sources ("specific details are limited", "based on available
  information"). When a fact cannot be verified, leave it out and tell the user. Express scientific uncertainty
  with numbers.

### Words and phrases
- Avoid these outside a precise technical sense: additionally (especially opening a sentence), align with
  (meaning agree with), bolster, boast, comprehensive, crucial, cutting-edge, deep dive, delve, dependable,
  echo, enduring, enhance, foster, garner, groundbreaking, highlight (the verb), interplay, intricate, key (as in
  "a key role"), landscape (abstract), leverage, matters (as in "this matters because"), meticulous,
  multifaceted, pivotal, quietly, robust, seamless, showcase, tapestry, testament, underscore, valuable, vibrant.
- Use sparingly, never several in one passage: challenge, clearer, emphasize, practical, prioritize, steady,
  universally, and "Consequently" opening a sentence. Use causal, correlate and empirical only in their technical
  senses.
- Avoid the stock phrases "it is important to note", "it is worth noting", "valuable insights" and "resonates
  with", and do not open sentences with "Importantly" or "Notably".

### Sentence patterns
- Use "is", "are" and "has" for plain statements, not "serves as", "stands as", "represents", "features" or
  "offers" when nothing more is meant.
- Avoid contrast frames that correct a claim nobody made ("not only ... but also", "not just X, but Y", "it is not
  X, it is Y"). State the positive claim. Use a contrast only between two real alternatives, such as two methods
  or two measurements.
- Do not default to groups of three. List as many items as there are, and choose one precise adjective over three
  loose ones.
- Most sentences need no transition word; do not open consecutive sentences with one.

### Punctuation and formatting
- Never use em dashes. Rewrite the sentence, or use a comma, colon, semicolon or parentheses, and vary the fix.
  En dashes for ranges (epochs 10–20) are fine.
- No bold for emphasis in running text, and no paragraph or list item that starts with a bold or italic run-in
  label (`**Result:** ...`). Use a heading or plain prose.
- Prefer paragraphs to bullet lists; use a list only for items that are truly parallel.
- No emoji, and no horizontal rules between sections.
- Straight quotation marks in Markdown, the source's own convention in LaTeX, never pasted curly quotes.
- No Markdown syntax in LaTeX or other non-Markdown files.

### Chat residue, placeholders and tool artifacts
- The report holds only report text: no remarks to the user ("Here is the revised section", "Let me know if"),
  no apologies, no statements about being an AI.
- Delete each template comment once its section is written; do not leave notes or instructions in comments. The
  generated-block markers stay: they are how the report refreshes.
- No placeholders ("[citation needed]", "TODO", "TBD", "XX" in numbers). If a value or source is missing, ask the
  user, or leave the sentence out.
- No tool artifacts: citation markers from chat or search tools, tracking parameters in URLs.
- The text never describes its own quality ("this rigorous analysis").

## Numbers and sources
- Never invent a reference, citation, quotation, number or technical detail. Every number comes from a generated
  table, a run report, an experiment record, or a paper card that gives its location, and matches it exactly.
- Cite papers by their cards (`[@BibTeXKey]` or `arxiv:<id>`), and only for what you have read in the paper
  itself. A paper without a card made by `labmind lit get` is not cited. The BibTeX entries come from the cards;
  for fields with an authoritative database, take the entry from it (`labmind lit bibtex <id> --source inspire`
  for high-energy physics, `--source s2` otherwise), never from memory.
- Before citing a paper for a claim, check that it supports that specific claim in the setting you state, and
  check every quoted number against its text. Do not credit a paper with an interpretation or emphasis it does
  not make.
- Attribute claims to the specific papers cited, never to vague authorities ("experts argue", "the literature
  shows"). Write "several studies" only when several are cited, and do not present one paper's view as widely
  held.
- State facts directly and cite their source; do not narrate what a database or record "lists".
- Do not pile up citations to suggest importance; cite the papers that support the claim and say what they found.
- Every paper in the References is cited in the text, and every citation resolves (`labmind writeup` checks
  both). The reference-checker confirms that the papers exist and say what the report attributes to them.
- Raise doubts, possible errors and conflicting results with the user in an update, not in the report.

## Structure
- Open each section with its content, not with a definition of its title. Give every heading some text of its own
  before its first subheading.
- Make the report one story: the Summary states the problem, the fix and the result, and later sections refer to
  each other where their topics meet.
- Discuss limitations concretely: name the largest threat to validity and the experiment that would remove it. Do
  not close with a generic "challenges" paragraph.
- Do not end sections by restating them ("In summary", "Overall"); the Summary section is the one summary.
- Headings in sentence case, named for their content, with levels in order.

## Figures and tables
- Include a figure wherever it shows something the text needs: the problem, the effect of each fix, the final
  model. Describe what each figure shows, and do not read more into it than it supports.
- Credit any figure reproduced or adapted from a paper in its caption, with the source and its license.
- Use a table only when the data has rows and columns worth comparing; two or three numbers read better in a
  sentence.
- Check every figure for overlapping labels and text that runs past its edges.

## Updates to the user
- Answer directly and specifically, in plain words; define a technical term the first time it appears.
- No customer-service phrasing ("I have carefully reviewed"), and no headings or bold labels in a short update.
- Give the numbers behind each statement and the path of the figure, table or report section that shows them.
- Say what you need from the user, if anything, and what happens next.

## Privacy
- Work only inside the project folder. If a document is needed, ask the user to copy it into the project.
- Never commit private or confidential documents.

## Before handing over
Run `labmind writeup <id>` and resolve every finding: sections still to write, citation problems, style findings,
missing or unshown figures. Then read the report once as a referee would, and cut any sentence that says nothing
specific. Tell the user briefly what changed and what they should check or decide.
