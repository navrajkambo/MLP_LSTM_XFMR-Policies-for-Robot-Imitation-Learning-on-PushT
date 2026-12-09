# Editable PushT report

`main.tex` is the report source. `main.pdf` is the compiled preview. `PushT_Report_Overleaf.zip` contains the source, BibTeX, figures, numerical tables, data snapshots, and this guide. It can be uploaded directly to Overleaf as a new project; select `main.tex` as the main document and **pdfLaTeX** as the compiler. All figures/tables are included: no Python, dataset download or model training is required to compile the report.

The main document follows the rubric's exact numbered sections 1â€“7. The references follow the body, and the title page is separate. Figure pages remain within the methods and limitations sections and count toward their page budgets. Check the compiled page count again after substantial edits.

The checked preview has **nine PDF pages: one title page, seven body pages (including two figure pages), and one reference page**. Section 4 occupies approximately 3.6 pages including one figure page. Section 5 occupies approximately 1.4 pages including one figure page. The conclusion and AI disclosure occupy less than half a page. This fits the supplied rubric's total and section limits.

## Edit before submission

- Verify the author names on the title page. Both names are labelled Author; the group number is omitted.
- Read and revise the prose into your own final explanation. Review the AI-assistance disclosure for your course's requirements.
- Check the conclusions and missing-work statements. The draft includes all 270 models, 13,500 matched simulator evaluations and the completed compounding-error diagnostic. The design varies one factor at a time, not the full factorial of all factor combinations. Due to time constraints, simulation videos were not included in the final submission.
- Retain distinctions between the 46% single-checkpoint pilot, the small execution development ablation, and the 4,500-rollout main history study.
- If additional experiments are completed, update the methods and limitations as well as the result tables. Further tuning makes the currently inspected evaluation starts unsuitable as an untouched final test.

## Files

| File | Purpose |
|---|---|
| `main.tex` | Editable report text, equations, layout and native TikZ block diagram. |
| `references.bib` | Editable bibliographic entries. |
| `results_table.tex`, `offline_table.tex`, `compounding_table.tex` | Numeric tables generated from saved experiment summaries; the first is used in the report, the second is an optional additional table. |
| `figures/*.pdf` | Vector plots used by LaTeX. PNG copies allow quick viewing. |
| `data/` | Frozen source CSVs and protocols. `proposal_episodes.csv` has all 13,500 final evaluations; `episodes.csv` retains the original 4,500-row history subset; `compounding_steps.csv` has all 27,000 diagnostic rows. |
| `provenance.json` | Original repository paths and SHA-256 hashes for the copied data, plus completeness checks. |
| `build_report_assets.py` | Regenerates plots/tables from the repository experiments; requires Python with pandas, NumPy and Matplotlib. Does not train or simulate. |
| `Final_Findings.md` | Full evaluation results and interpretation, excluded from the report body. |
| `Git_Long_Paths.md` | Windows Git path-limit fix; no raw results are renamed or deleted. |
| `Compounding_Findings.md` | Detailed diagnostic results and interpretation; excluded from the report body. |
| `Proposal_Progress.md` | Separate proposal/rubric checklist; excluded from the submitted report body. |

For a local refresh from the repository root, run `python doc/report/build_report_assets.py`, then compile `main.tex` with a LaTeX engine and BibTeX (or Tectonic). The builder expects the completed study to remain in its recorded repository location; it is unnecessary for ordinary text editing on Overleaf.

The current report is a data-backed draft, not a claim that every item in the original proposal has been completed. It uses no invented videos, no unrun goal-loss experiment, and no assumed significance test.

The first figure page shows real saved PushT states, the architecture and compact history/diagnostic comparisons. The second shows a stalled policy and a demonstration whose final command crosses the success threshold. These are illustrative cases; their source trajectories, selection rules and numerical checks are saved in `data/simulation_examples.json`. `compounding_verified_summary.csv` independently reproduces the saved seed aggregation.

The final report uses `figures/report_comparison_curves.pdf` for history and diagnostic curves; all controls remain in the main numerical table. Older detailed plots remain available as supplementary assets. All 270 checkpoint hashes and all 13,500 expected evaluation keys were verified; simulator/offline means, sample SDs and paired seed differences were independently reproduced. All report/package paths are below the usual Windows 260-character limit. Deep raw trajectory caches remain in their original locations; see `Git_Long_Paths.md` for enabling Git support on your computer.

## Figures and title-page crest

`build_simulation_figures.py` reconstructs saved simulator states and replays the selected expert demonstration; it does not retrain policies. It requires the repository, Gym-PushT and the pinned dataset. Overleaf compilation needs only the included assets.

The original, unmodified RGB UBC crest JPEG comes from the [official UBC asset page](https://brand.ubc.ca/guidelines/downloads/logos-signatures-and-visual-identity-assets/) and [RGB download](https://assets.brand.ubc.ca/downloads/ubc_crest_rgb.zip). The source archive, included usage-rules PDF and asset hashes are in `data/`; `data/ubc_crest_source.json` records provenance.

The revised explanation distinguishes behavioral cloning from the considered (unimplemented) TD-learning alternative, defines every representation variable, explains the four-component NLL step by step, and uses plain language for simulation errors. Final checkpoints are selected by validation NLL, not by the original regression MSE.
