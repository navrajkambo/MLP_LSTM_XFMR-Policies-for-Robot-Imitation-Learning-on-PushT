# PushT project report

`main.tex` is the report source and `main.pdf` the compiled report. To compile on Overleaf, upload `PushT_Report_Overleaf.zip` as a new project, select `main.tex` as the main document and **pdfLaTeX** as the compiler. All figures and tables are included; no Python, dataset or training is needed to compile.

The report follows the rubric's numbered sections 1–7, with a separate title page and the references after the body. The compiled PDF has a title page, eight body pages and two reference pages. Approximate section lengths, including figures and tables: Section 2 about 0.7 page, Section 3 about 0.45 page, Section 4 about 3.7 pages, Section 5 about 1.4 pages, Section 6 with the AI disclosure about 0.5 page. Check the page count again after substantial edits.

## Files

| File | Purpose |
|---|---|
| `main.tex` | Report text, equations, pseudo-code (`algorithm`/`algpseudocode`) and TikZ architecture diagram. |
| `references.bib` | Bibliography. |
| `results_table.tex` | Table 1a: simulator success, mean ± SD across three seed averages. |
| `offline_mse_table.tex` | Table 1b: held-out first-action MSE. Written by `compute_statistics.py`. |
| `statistics_table.tex` | Table 2: paired contrasts with 95% intervals. Written by `compute_statistics.py`. |
| `offline_table.tex`, `compounding_table.tex` | Older supplementary tables, not used in the report. |
| `figures/` | Vector PDFs used by LaTeX, with PNG copies for quick viewing. |
| `data/` | Frozen source CSVs and protocols. `proposal_episodes.csv` holds all 13,500 simulator tests; `compounding_steps.csv` all 27,000 compounding-error rows; `statistics_*.csv/json` the computed intervals. |
| `provenance.json`, `validation.json` | Source paths, hashes and completeness checks for the copied data. |

## Scripts

Run from the repository root (see the top-level README for setup).

| Script | Produces | Needs |
|---|---|---|
| `compute_statistics.py` | `statistics_table.tex`, `offline_mse_table.tex`, `data/statistics_*` | saved CSVs |
| `build_result_curves.py` | `figures/report_comparison_curves.*` (Figure 3) | saved CSVs |
| `build_videos.py` | `../videos/*.mp4`, `*.gif`, `videos.json` | saved trajectories (read from git if not checked out) |
| `build_simulation_figures.py` | Figures 1, 4 and 5 | gym-pusht and the dataset |
| `build_report_assets.py` | Older tables and plots from the full experiment folders | full repository checkout |

## Statistics

Success is averaged over the 50 starts per checkpoint, then over the five folds within each seed; tables report mean ± sample SD across the three seed averages. Table 2 adds a 95% *t*-interval over the three seeds and a 95% bootstrap interval over the 50 shared starts (10,000 resamples, seed 0). The contrasts are exploratory, with no multiple-comparison correction.

## Videos

`build_videos.py` draws each frame from the saved pusher position and the eight block landmarks (the corners of the T's two rectangles). The goal outline uses gym-pusht's goal pose. To check that the drawing is faithful, the block–goal overlap is recomputed from the drawn shapes at every step and must match the simulator's recorded coverage to within 0.001; the observed maximum difference is below 1e-6. The examples use fold 0, seed 0 and start 60004, the same start as Figures 1 and 4. They are illustrative only.

## Title-page crest

The original, unmodified RGB UBC crest JPEG comes from the [official UBC asset page](https://brand.ubc.ca/guidelines/downloads/logos-signatures-and-visual-identity-assets/) and [RGB download](https://assets.brand.ubc.ca/downloads/ubc_crest_rgb.zip). The source archive, the included usage-rules PDF and the asset hashes are in `data/`; `data/ubc_crest_source.json` records provenance.
