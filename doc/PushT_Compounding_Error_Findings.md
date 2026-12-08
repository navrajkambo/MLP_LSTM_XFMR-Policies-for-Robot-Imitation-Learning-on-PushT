# Compounding-error analysis: completed findings

This analysis is complete and is now included in the editable report. The extended step 3 ablation evaluations are also complete; see the separate final evaluation findings for all 13,500 task outcomes. Simulation videos are omitted by scope choice.

## What was measured

Protocol `d7a2e56033a36b0f` evaluated the 90 completed k=1/4 checkpoints. Three fixed held-out demonstrations per fold supplied 15 distinct initial states, each repeated across three architectures, two histories and three training seeds: **270 diagnostic cases and 27,000 steps**. Each case lasts 100 steps (10 seconds), continuing after success to keep the diagnostic horizon fixed. These are separate from the early-terminating random-start task-success tests.

Expert replay and autonomous control start from identical reconstructed poses with zero initial velocities. The policy also predicts actions on the expert-replay observation history without controlling that replay: this is the teacher-forced (TF) comparison. Both command errors compare the clipped pusher command with the recorded human command at the same time. Block drift is per-coordinate RMSE over the eight ordered landmarks relative to the expert simulator replay, **not distance to the goal**.

## Results at 100 steps

| Model | History k | TF action MSE | Autonomous action MSE | Block-path RMSE, mean ± seed SD |
|---|---:|---:|---:|---:|
| MLP | 1 | 502.3 | 17,011.8 | 88.64 ± 11.92 |
| MLP | 4 | 37.0 | 20,065.2 | 87.06 ± 17.10 |
| LSTM | 1 | 455.4 | 16,712.5 | 84.84 ± 7.32 |
| LSTM | 4 | 92.8 | 15,248.3 | 59.63 ± 3.33 |
| Transformer | 1 | 573.5 | 15,296.5 | 78.95 ± 9.46 |
| Transformer | 4 | 57.5 | 14,573.8 | 70.93 ± 2.15 |

Action MSE has raw coordinate units squared; block RMSE has coordinate units. Aggregate the three episodes per checkpoint, then folds within training seed, then mean/sample SD across the three training-seed averages. The table reports one time point, not an average over all 100 steps.

Within-architecture paired k=1 minus k=4 block-RMSE differences are:

| Model | Mean reduction ± seed SD | Relative reduction in the mean | Seeds improving |
|---|---:|---:|---:|
| MLP | 1.58 ± 16.45 | 1.8% | 2/3 |
| LSTM | 25.21 ± 9.83 | 29.7% | 3/3 |
| Transformer | 8.02 ± 7.49 | 10.2% | 2/3 |

The LSTM has the most consistent history benefit for this path-reproduction diagnostic. The MLP's much lower TF action error at k=4 does not translate into substantially lower path drift or lower autonomous command error. This is additional evidence that fitting actions on expert states is insufficient for reliable autonomous imitation.

At one second, mean block-path RMSE is only about 1.2–3.9 across the six conditions. By ten seconds it reaches about 59.6–88.6. The autonomous-minus-TF action-error gap is exactly zero at the first step, as expected from identical initial observation histories, and large by the end. Growth is not monotonic in every condition; no quadratic growth law has been established.

## Replay calibration and limits

The maximum expert-replay-to-recording observation RMSE across all selected steps is **0.00020424**, and the step-100 mean is about **0.0000540**. Calibration is identical across repeated model/seed cases because expert replay is shared deterministically. Simulator replay mismatch therefore appears too small to explain the much larger measured path differences on this selected subset.

This does not show that every divergent path fails the task. Valid alternative strategies and different speeds can produce clock-aligned action/state error. Only 15 sufficiently long demonstrations are selected, initial velocities are unrecorded, and fold training sets overlap. Seed SDs are descriptive rather than confidence intervals. The results support rollout drift consistent with compounding error, not a unique causal mechanism or a universal error-growth bound.

## Saved evidence and checks

The report's `data/compounding_*` files copy the protocol, completion marker, all 27,000 step rows, original seed curves, original selected-horizon rows and independently verified summaries. The report builder checks the exact expected condition/model/fold/seed/episode/step grid, rejects duplicate or missing rows, verifies identical first-step TF/free action errors, and independently reproduces the stored seed curves. Source paths and SHA-256 hashes are recorded in `doc/report/provenance.json`.

The original analysis remains under `src/pusht_keypoints_run/repaired_policies/proposal_experiments/compounding/d7a2e56033a36b0f`. The [implementation guide](PushT_Remaining_Proposal_Experiments.md) describes the diagnostic definitions and limitations in more detail.
