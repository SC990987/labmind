# Reports
Paper-ready write-ups of studies: what `labmind writeup` generates, what you write, figures, tables, citations and the checks a report must pass.

Every study (an issue taken through the fix workflow, or a single experiment such as a reproduction) gets a
folder in `reports/`. A reader who never saw the project should be able to understand the problem, the
evidence, the methods tried, the results and the final model from the report alone, and someone writing a
paper should be able to lift its text, figures, tables and bibliography directly.

## What a report holds

```
reports/<id>/README.md          the report
reports/<id>/figures/*.png|pdf  generated figures, and yours (PNG for Markdown, PDF for LaTeX)
reports/<id>/tables/*.csv|md|tex results per stage (booktabs LaTeX: \input{tables/final.tex})
reports/<id>/references.bib     BibTeX of the papers the text cites, from their paper cards
reports/README.md               index: every report, the best configurations, the final models
```

`labmind writeup <id>` creates the report from a template and refreshes it afterwards. Text between
`<!-- labmind:begin NAME -->` and `<!-- labmind:end NAME -->` is generated from the run records and memory and
is rewritten on every call: the facts at the top, the issue's evidence, the experiments table, the results of
each stage (tables, the config keys that differ, learning curves, comparison charts), the reproducibility record
(runs, configurations, commits, software, hardware, commands, test-set evaluations) and the references. Leave
the markers in place; they are invisible when the Markdown is rendered. Everything else is yours, and a refresh
never touches it.

Refresh the report whenever its records change: after a step of the fix workflow, after runs finish, after a
memory update. Numbers in your text must agree with the generated tables; quote them from there.

## What you write
Each section of the template carries a comment saying what belongs in it and how long it should be. Replace the
comment with the section's text; `labmind writeup` reports a section as still to write while it holds only the
comment, and flags a written section that still carries one. Write by `labmind guide writing`. In an issue's
report:

1. Problem and evidence: the measurement and its numbers over seeds, the analysis script, the figures that show
   the problem, and what the diagnosis ruled out.
2. Fixes from the literature: how the search was run, a table of candidates (fix, source with section or table,
   mechanism, reported effect and setting, cost, decision) and why each was tested or set aside.
3. Experiments: the setting a reader needs (data and splits, the model and its training protocol, with the
   config file), then the design: the control, what each arm changes, fidelity, seeds, and the decision rules as
   written before the runs.
4. Results: what the numbers show, rule by rule, and the rigor review's verdict with its caveats.
5. Best fix and final model: the choice and its reason, the final configuration, the final runs, the
   pre-registered test evaluation and where the checkpoints are.
6. Discussion and limitations: the mechanism, when the fix should not be expected to work, the largest threat to
   validity and what would remove it.
7. What changed in memory: the issue, the experiments, lessons, techniques and agenda decisions, by id.

The Summary comes last: three to six sentences that can serve as the abstract.

## Figures
The generated figures follow one style: a light surface, hairline grid, one hue per configuration in a fixed
order with the baseline in grey, the seed spread as a band (curves) or each seed as a dot (comparisons), and a
separate panel for each measure. Make your own figures (error maps, error by input region, per-class or
per-subgroup error, calibration) in the same style with `labmind.plots`:

```python
from labmind import plots

with plots.style() as Figure:
    fig = Figure(figsize=(6.4, 3.6), layout="constrained")
    ax = fig.subplots()
    ax.plot(distance, error_control, color=plots.BASELINE_COLOR, lw=1.5, label="control")
    ax.plot(distance, error_fix, color=plots.PALETTE[0], lw=1.5, label="reflect padding")
    ax.set_xlabel("distance from the border (pixels)")
    ax.set_ylabel("validation error (lower is better)")
    ax.legend()
    plots.save(fig, "reports/<id>/figures/error-by-border-distance")
```

Keep the script that made a figure under `analysis/`, show the figure in the text with
`![what it shows](figures/<name>.png)`, and write a caption that says what is plotted, over which runs and
seeds, and what the bands or bars mean. `labmind writeup` flags figures in `figures/` that the text never shows,
and images the text shows that do not exist. Never put two measures on one axis.

## Citations
Cite a paper in the text as `[@BibTeXKey]` (Pandoc's syntax; the key is in the paper card's Citation section) or
as `arxiv:<id>`. Every citation must resolve to a paper card made by `labmind lit get`, which builds the card from
arXiv's record; `labmind writeup` lists citations that match no card (they may be fabricated and must go) and
papers the study's records rely on that the text does not cite yet (cite them where their content is used, or
say why they were set aside). The References section and `references.bib` list exactly the papers the text cites,
in order of first citation.

Checking that the citations are real and say what the report claims is a separate step, done by the
reference-checker subagent before the user sees new citations and before a report is final:

- `labmind lit verify --report <id>` compares each cited card's title, authors, year, DOI and BibTeX entry with
  arXiv, and checks that the DOI resolves to the same paper;
- `labmind lit bibtex <id> --source inspire --write` (high-energy physics) or `--source s2` (other fields)
  replaces a card's BibTeX with the record of the authoritative database;
- every claim, number and quotation attributed to a paper is checked against the paper's own text
  (`labmind lit read`, `labmind lit tables`), not only against its card.

## From report to paper
The Markdown converts with Pandoc, citations included:
`pandoc README.md --citeproc --bibliography references.bib -o report.docx` (or `-o report.pdf` with a LaTeX
engine). For a LaTeX paper, use the PDF figures, `\input` the `.tex` tables (they need `\usepackage{booktabs}`)
and add `references.bib` to the bibliography.

## When a report is finished
`labmind writeup <id>` lists no section to write, no citation problem, no style finding and no warning; the
reference-checker returns PASS; the rigor reviewer accepted the claims; and one reading as a referee would
leaves no sentence without a specific fact.
