# Historical run archive

`legacy_runs.zip` preserves superseded files using their original repository-relative paths. Every member was checked against its SHA-256 hash before removing its working copy. `cleanup_manifest.json` lists members, hashes, sizes and exported tables. This also preserves versions that may not yet have been committed to Git.

Archived material:

- Original 45-run cross-validation folders, including their checkpoints and histories. Their report tables/configuration are now in `doc/baselines`.
- Duplicate original simulator evaluations and the earlier ten-start GMM development cache.
- Earlier pilot diagnostics/confirmation traces. Both pilot `.pt` files remain active because notebook examples reference them.
- The historical executed repair notebook, log and duplicate comparison outputs. GIFs and numerical tables are retained with the documentation.
- Per-episode expert replay cache files. Aggregate audit CSVs, figures, conclusions and protocol remain in their original folder.

Kept active:

- The main notebook, audit notebook and local/comparison runners.
- Original MLP/LSTM/Transformer checkpoints, their single-run histories, normalization and split metadata.
- The completed GMM training checkpoint/configuration/history.
- Original and repaired LSTM simulator evaluations on starts 40000..40049, used by the frozen evaluation and comparison scripts.
- Report CSVs, images, papers, presentations and source references.

Historical models remain recoverable from Git and this ZIP. Inspect/extract only the entries you need; member names indicate the original locations. Rerunning the full original CV or expert audit without restoring its archived cache will regenerate those runs. The normal frozen-model evaluation needs no restoration and continues to reuse the active 50-start cache.

The cleanup does not stage or commit changes. Compiled Python caches were discarded because Python recreates them automatically.
