# Editable PushT report

`main.tex` is the report source. `main.pdf` is the compiled preview. `PushT_Report_Overleaf.zip` contains the source, BibTeX, figures, numerical tables, data snapshots, and this guide. It can be uploaded directly to Overleaf as a new project; select `main.tex` as the main document and **pdfLaTeX** as the compiler. All figures/tables are included: no Python, dataset download or model training is required to compile the report.

The main document follows the rubric's exact numbered sections 1–7. The references follow the body, and the title page is separate. Figure pages remain inside section 4 and its page budget. Check the compiled page count again after substantial edits.

The checked preview has **nine PDF pages: one title page, seven body pages (including two figure pages), and one reference page**. Section 4 occupies four pages including its two figure pages. This fits the supplied rubric's total and section limits.

## Edit before submission

- Enter the group number on the title page. The source proposal lists Maryam Sharifzadeh first and Navraj Kambo second; the draft follows that order. Verify names/order against the signup sheet.
- Read and revise the prose into your own final explanation. Review the AI-assistance disclosure for your course's requirements.
- Check the conclusions and missing-work statements. The draft now includes the completed compounding-error diagnostic. The k=2/8, horizon and dropout models are trained, but their ongoing matched task evaluations are not presented as finished results. Videos are omitted by scope choice.
- Retain distinctions between the 46% single-checkpoint pilot, the small execution development ablation, and the 4,500-rollout main history study.
- If additional experiments are completed, update the methods and limitations as well as the result tables. Further tuning makes the currently inspected evaluation starts unsuitable as an untouched final test.

## Files

| File | Purpose |
|---|---|
| `main.tex` | Editable report text, equations, layout and native TikZ block diagram. |
| `references.bib` | Editable bibliographic entries. |
| `results_table.tex`, `offline_table.tex`, `compounding_table.tex` | Numeric tables generated from saved experiment summaries; the first is used in the report, the second is an optional additional table. |
| `figures/*.pdf` | Vector plots used by LaTeX. PNG copies allow quick viewing. |
| `data/` | Frozen source CSVs and protocols. `episodes.csv` has the 4,500 main evaluations; `compounding_steps.csv` has all 27,000 diagnostic rows. |
| `provenance.json` | Original repository paths and SHA-256 hashes for the copied data, plus completeness checks. |
| `build_report_assets.py` | Regenerates plots/tables from the repository experiments; requires Python with pandas, NumPy and Matplotlib. Does not train or simulate. |
| `Compounding_Findings.md` | Detailed diagnostic results and interpretation; excluded from the report body. |
| `Proposal_Progress.md` | Separate proposal/rubric checklist; excluded from the submitted report body. |

For a local refresh from the repository root, run `python doc/report/build_report_assets.py`, then compile `main.tex` with a LaTeX engine and BibTeX (or Tectonic). The builder expects the completed study to remain in its recorded repository location; it is unnecessary for ordinary text editing on Overleaf.

The current report is a data-backed draft, not a claim that every item in the original proposal has been completed. It uses no invented videos, no unrun goal-loss experiment, and no assumed significance test.

The updated figures retain the original task/outcome and offline-error evidence on one page, and combine the architecture with diagnostic curves and the step-100 table on the second figure page. `compounding_verified_summary.csv` independently reproduces the saved seed aggregation.
