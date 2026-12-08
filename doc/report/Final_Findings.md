# Completed proposal evaluation

Step 3 is complete: **270 checkpoints and 13,500 matched simulator evaluations**, covering 18 model/setting conditions. The full grid contains no missing or duplicate condition/model/fold/training-seed/start pairs. Each model/setting uses 750 rollouts: five folds, three training seeds, and 50 starts. The same 50 unique starts (60000–60049) are reused throughout; 13,500 is not the number of independent initial states.

## History results

All rows below use H=8, dropout=0.1 and one action executed before replanning. Success requires greater than 95% raw block-goal coverage.

| Model | k | Successes / 750 | Success mean ± seed SD | Mean final coverage |
|---|---:|---:|---:|---:|
| MLP | 1 | 7 | 0.93% ± 0.83 pp | 19.08% |
| MLP | 2 | 26 | 3.47% ± 1.22 pp | 27.60% |
| MLP | 4 | 4 | 0.53% ± 0.23 pp | 27.59% |
| MLP | 8 | 15 | 2.00% ± 2.12 pp | 26.01% |
| LSTM | 1 | 9 | 1.20% ± 0.40 pp | 17.64% |
| LSTM | 2 | 65 | 8.67% ± 1.62 pp | 37.73% |
| LSTM | 4 | 77 | 10.27% ± 3.21 pp | 55.54% |
| LSTM | 8 | 89 | 11.87% ± 3.21 pp | 61.96% |
| Transformer | 1 | 21 | 2.80% ± 3.02 pp | 27.63% |
| Transformer | 2 | 27 | 3.60% ± 1.74 pp | 35.36% |
| Transformer | 4 | 47 | 6.27% ± 3.63 pp | 41.96% |
| Transformer | 8 | 42 | 5.60% ± 1.44 pp | 49.85% |

The strongest consistent history benefit is for LSTM. At k=8, its paired success gain is **10.93 ± 3.06 percentage points versus MLP k=1**, and **10.67 ± 3.61 points versus its own k=1**. Both contrasts are positive in all three seed averages. However, k=8 versus k=4 gains only **1.60 ± 5.56 points** and is lower in two of three seed averages. The highest observed mean does not establish consistent superiority over k=4.

MLP benefits at k=2, but its performance is non-monotonic with history. Transformer success peaks at k=4, while its final coverage is higher at k=8. The result is not that every model improves whenever more history is supplied.

## Controlled horizon and dropout ablations

The common reference is k=4/H=8/dropout=0.1. Each alternative changes one factor; all still execute one action before replanning.

| Model | Setting | Successes / 750 | Success mean ± seed SD | Mean final coverage |
|---|---|---:|---:|---:|
| MLP | H=1 | 1 | 0.13% ± 0.23 pp | 11.78% |
| MLP | Reference | 4 | 0.53% ± 0.23 pp | 27.59% |
| MLP | Dropout=0 | 11 | 1.47% ± 0.83 pp | 26.49% |
| LSTM | H=1 | 0 | 0.00% ± 0.00 pp | 13.18% |
| LSTM | Reference | 77 | 10.27% ± 3.21 pp | 55.54% |
| LSTM | Dropout=0 | 13 | 1.73% ± 1.97 pp | 35.69% |
| Transformer | H=1 | 1 | 0.13% ± 0.23 pp | 13.06% |
| Transformer | Reference | 47 | 6.27% ± 3.63 pp | 41.96% |
| Transformer | Dropout=0 | 13 | 1.73% ± 0.61 pp | 30.71% |

The H=1 control rarely succeeds. This measures a change in the training prediction task and output head (20 outputs at H=1 versus 132 at H=8), not a change in execution length. Although only one action is applied in both conditions, the H=8 models learn to describe a whole future action sequence. These results do not isolate a unique mechanism behind the benefit.

Removing dropout reduces LSTM and Transformer success in every training-seed average. Relative to the reference, the paired changes are **−8.53 ± 3.72 points for LSTM** and **−4.53 ± 3.03 points for Transformer**. MLP instead gains **0.93 ± 0.61 points**, while final coverage slightly decreases. Regularization has an architecture-dependent effect under this configuration.

## Offline error is not a task-success proxy

Use first-action raw MSE to compare H=1 with H=8; their full-chunk averages concern different prediction dimensions. For LSTM at k=4, H=1 gives first-action MSE **60.28**, lower than **141.88** for H=8, yet task success is **0/750 versus 77/750**. Likewise, LSTM k=8 has first-action MSE **155.12**, worse than k=4, while its mean success and final overlap are higher. The offline and closed-loop metrics answer different questions.

## What can be concluded

The project's central question has a qualified positive answer: longer observation history, particularly with an LSTM, improves over the current-state MLP in this shared repaired BC pipeline. Absolute performance remains limited: even the highest mean, 11.87%, corresponds to failure on 88.13% of rollouts. LSTM k=8 has mean peak/final coverage of 76.86%/61.96% and a 24.4% stalled-ending rate.

The design varies factors individually at a reference setting rather than running the full 720-checkpoint factorial. Model sizes are below one million parameters but not exactly matched. Three seed SDs are descriptive, fold training sets overlap, and the starts have been inspected. No formal significance claim, universal history-length optimum, or causal attribution to one repair component is made. Further tuning would need development starts and a new reserved final set.

The separate completed [compounding-error analysis](PushT_Compounding_Error_Findings.md) covers k=1/4, not k=8 or the H/dropout controls. Its 270 diagnostic cases support a gap between teacher-forced action accuracy and autonomous expert-path reproduction; they are not added to the standard success-rate denominator. Videos remain omitted by scope choice.

## Reproducibility and saved data

The final study is `2d3a372cb1906eac`, simulator protocol `003dcd80c0d8094a`. Original results remain under `src/pusht_keypoints_run/repaired_policies/proposal_experiments`. The editable report includes short-path copies named `data/proposal_*`, including all 13,500 episode rows, per-checkpoint/seed summaries, paired seed differences, all 270 offline runs, frozen protocols and checkpoint hashes.

The report builder independently reproduces the offline, simulator and paired seed summaries; checks the exact expected evaluation grid; and verifies all 270 checkpoint file hashes. Nothing is retrained or simulated when building the report.
