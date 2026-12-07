# Action execution comparison: 1, 2 and 4

Development ablation using fixed LSTM fold-0 checkpoints, training seeds 0/1/2, and the same starts 20000..20009. No retraining. H remains 8; only the number of actions executed before replanning changes.

| Actions per replan | Successes | Success rate | Mean peak overlap | Mean final overlap | Stalled endings |
|---|---:|---:|---:|---:|---:|
| 1 | 2/30 | 6.7% | 71.5% | 69.2% | 14/30 |
| 2 | 4/30 | 13.3% | 74.9% | 66.2% | 1/30 |
| 4 | 2/30 | 6.7% | 75.9% | 64.6% | 0/30 |

![Execution comparison](assets/pusht_execution_comparison.png)

Error bars are sample standard deviations across three training-seed averages. This small development set has been inspected before; results do not replace the frozen 2,250-episode architecture evaluation or establish a general improvement.

One component still predicts a whole eight-action chunk. Its relative outputs are decoded to absolute targets at planning time; executing 2/4 actions follows the first 2/4 absolute targets from that plan. Observations continue to enter the history every simulator step.

- [Frozen weights and protocol](PushT_Execution_Comparison_Protocol.json)
- [Summary CSV](PushT_Execution_Comparison_summary.csv)
- [Per-training-seed CSV](PushT_Execution_Comparison_per_seed.csv)
- [All 90 episodes](PushT_Execution_Comparison_episodes.csv)
- [Paired changes for each seed/start](PushT_Execution_Comparison_paired_changes.csv)
- [Reproduction script](../src/compare_execution_steps.py)
- [Method references](PushT_Original_vs_Repaired_LSTM.md#sources-and-citation-guidance)

## Interpretation

Two-action execution is the leading development candidate by the predeclared success-rate criterion: 4/30 versus 2/30 for the other settings. This is only two extra successes, with substantial variation across three training seeds, so it is not strong evidence of a general improvement.

Stalled endings fell from 14/30 at execution length 1 to 1/30 at length 2 and 0/30 at length 4. However, mean final overlap declined from 69.2% to 66.2% and 64.6%. Longer execution mitigates the measured stall behavior but does not consistently improve final placement. Higher peak overlap alone is not sufficient.

The main notebook's default remains one action per replan, and the frozen 2,250-episode evaluation is unchanged. Confirm the two-action candidate on a larger development set or another fold before changing the comparison protocol. No checkpoints were retrained or modified.

Paired inspection: execution length 2 gained four successes but lost both successes from length 1; length 4 gained two and lost two. The two-action setting therefore helps some starts while hurting others, rather than uniformly improving the same trajectories.
