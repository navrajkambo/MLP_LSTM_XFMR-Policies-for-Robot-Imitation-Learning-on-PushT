# Observation-history experiment

**Research question:** does observation history, together with a model that can use it, improve the policy over an MLP that sees only the current state?

The repaired BC pipeline is the common foundation. **MLP k=1 is the primary baseline.** This is a history/architecture comparison, not another original-versus-repaired comparison.

## Default conditions

| Model | k | Purpose |
|---|---:|---|
| MLP | 1 | Primary current-state baseline |
| MLP | 4 | Flattened-history control |
| LSTM | 1 | Recurrent-architecture control without past observations |
| LSTM | 4 | Recurrent history processing |
| Transformer | 1 | Attention-architecture control without past observations |
| Transformer | 4 | Attention-based history processing |

All conditions use the same five episode folds and training seeds 0/1/2: **90 checkpoints**. The existing compatible k=4 sweep supplies 45, leaving **45 new k=1 training runs**. The [verified plan](PushT_History_Study_Plan.csv) records actual reusable counts. Changed settings/architectures produce a new fingerprint and may require retraining.

Adding `8` to `HISTORY_K_VALUES` optionally extends the study to nine conditions and 135 checkpoints.

## Fixed settings

Keep H=8, execution length 1, four GMM components, relative coordinates, training-only 3-unit jitter, dropout 0.1, optimizer, splits, training seeds, normalization procedure and training budget fixed. Maximum epochs remain 100, patience 10; validation NLL selects checkpoints.

At k=1, the model receives only the current observation; predicting eight future actions does not provide past observations. LSTM state resets per window. Four frames at 10 Hz span 0.3 seconds between first and last observations. Initial history repeats the first frame; windows never cross episodes.

Parameter counts are reported: MLP input size and Transformer positional embeddings grow with k; LSTM's parameter count is independent of k. These are not all exactly parameter-matched comparisons.

## Run the study

1. Reload the notebook from disk.
2. Run only **Train history experiment - reuse completed k=4**.
3. After training completes, run **Evaluate history experiment - matched simulator starts**.

The evaluation uses the same new starts 60000..60049 for every checkpoint: **4,500 episodes** by default, without training. Completed models/episodes are reused on rerun. Unfinished model training restarts; an unfinished episode is rerun. Save edited HISTORY settings before using shortcuts because they read the saved notebook.

Colab users run Setup A, shared definitions/INIT, CV settings/helper definitions and the HISTORY section; load SIM settings/helper definitions before the simulation stage.

## Saved data

Outputs are grouped under `src/pusht_keypoints_run/repaired_policies/history_study/<study fingerprint>`:

| File | Contents |
|---|---|
| `study.json`, `training_plan.csv` | Fixed settings and reuse plan |
| `training_complete.json` | Finished grid and checkpoint hashes |
| `offline_runs.csv`, `offline_seed_means.csv`, `offline_summary.csv` | Point-action test errors, including immediate-action MSE and parameter counts |
| `offline_paired_differences.csv` | Error reductions versus MLP k=1 and each model's own k=1 |
| `simulator/<protocol fingerprint>/history_simulator_protocol.json` | Frozen weights, starts, execution settings and environment versions |
| `model_history_summary.csv`, `fold_means_by_seed.csv` | Model/k simulator outcomes, averaged over starts and folds within seed |
| `paired_episode_differences.csv`, `paired_seed_differences.csv`, `paired_difference_summary.csv` | Matched gains/losses versus MLP k=1 and within architecture |

Existing checkpoints and earlier reports remain available; previous results are not relabeled as history-study outcomes.

## Interpretation

The primary contrast is **each longer-history policy minus MLP k=1**, matched by fold, training seed and simulator start. Also compare **k=4 minus the same architecture's k=1**. LSTM k=4 beating MLP k=1 alone cannot separate architectural benefit from history benefit; LSTM k=1 provides that control.

Use success as the primary metric and final/peak overlap as supporting metrics; offline MSE is additional evidence. Positive simulator success/coverage differences favor the candidate; negative stall differences favor it. Offline error reductions are positive when the candidate has lower MSE.

Average starts per checkpoint, folds within seed, then report mean and sample SD across three seed averages. There are 50 unique initial states repeatedly tested, not 4,500 independent initial states. SDs are descriptive; fold training sets overlap.

Keep execution and checkpoint selection fixed. Do not select histories/hyperparameters using final outcomes and then call those same outcomes an unseen final test. A finding that history does not help is also a valid research result.

## Checks performed

Small real-data checks covered k=1 history isolation, k=1/4/8 policy shapes, cached k=4 reuse without rewriting models, state/RNG restoration, k=1 training for all three architectures, live matched simulator loading, and both paired contrasts. A full-data preflight confirmed reuse of all 45 existing k=4 models. Installing these cells did not launch full missing-condition training or evaluation.
