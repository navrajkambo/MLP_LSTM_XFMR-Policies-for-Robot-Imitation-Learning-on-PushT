# Preserved baseline results

These are the original deterministic BC results and earlier diagnostic experiments, exported before cleaning superseded working folders. Coverage/rates use fractions, so 0.46 means 46%. Different seed sets are separate protocols and must not be pooled as a matched comparison.

| Files | Contents |
|---|---|
| `cv_all_runs.csv` | All 45 original runs: three architectures, five folds, training seeds 0/1/2, K=4, H=1 |
| `cv_model_summary.csv` | Model-level baseline means and standard deviations; the original procedure averages folds within each seed before computing variability across seeds |
| `cv_seed_means.csv` | Fold-averaged results for each model/training seed |
| `cv_experiment.json` | Original CV configuration, versions, architecture and split provenance |
| `single_run_test.csv` | Single-run offline test errors, including the train-mean predictor |
| `simulator_original_50_episodes.csv` | 150 episodes: original MLP/LSTM/Transformer on starts 10000..10049; includes stall diagnostics |
| `simulator_original_50_summary.csv`, `simulator_original_50_checkpoints.csv`, `simulator_original_50_protocol.json` | Original simulator summaries and protocol |
| `relative_h8_development_comparison.csv` | Earlier action-horizon/coordinate experiments on development starts |
| `relative_h8_confirmation_*` | Earlier deterministic relative-H=8 confirmation on starts 30000..30049 |
| `relative_h8_*training_history.csv` | Training/validation curves for those two H=8 pilots |
| `expert_final_coverage.csv` | Diagnostic coverage at recorded demonstration endpoints |
| `gmm_development_10_*` | GMM pilot scores/protocol on development starts 20000..20009 |
| `gmm_development_live_verification.json` | Two subsequent live checks; their GIFs are in `doc/assets` |

The more recent, matched 50-start original-versus-repaired LSTM comparison is kept separately in the `PushT_LSTM_*.csv` files in [the parent doc folder](../PushT_Original_vs_Repaired_LSTM.md). It uses starts 40000..40049 and should be the source for the 0/50 versus 23/50 result.

Raw historical traces, per-fold checkpoints, histories and detailed run files are retained in [the verified legacy archive](../archive/legacy_runs.zip). See [the cleanup record](../archive/README.md) for what remains active and how historical caches are handled.
