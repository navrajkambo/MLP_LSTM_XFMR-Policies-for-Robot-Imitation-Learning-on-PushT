# PushT Expert Replay Audit

## Main result

The audit replayed all **206 demonstrations / 25,650 recorded commands** independently of the trained networks. Most recorded state transitions can be reproduced accurately. However, the terminal rows have special behavior, and a strict 95% coverage criterion is rarely reached in the full-command replay.

This does not establish that reinforcement learning is required. It establishes that task completion, dataset termination and terminal-row padding must be distinguished before interpreting the policy success rate.

## What was run

- Dataset: `lerobot/pusht_keypoints`, pinned revision `ace8c161a68bc025c21a5f29f85b86a9a2c5e64b`.
- Simulator: gym-pusht 0.1.8, gymnasium 1.4.0, pymunk 6.11.1; exact versions and data SHA-256 are saved with results.
- Initial pusher/block positions reconstructed from the first observation. A rigid fit uses all eight ordered block keypoints and verifies initial geometry to within 0.001 coordinate units.
- Fresh physics space and zero initial velocities. Velocities are not part of the dataset's 18D observation, so this is an explicit assumption.
- Recorded actions applied without clipping, normalization, a learned policy or a recovery controller, at 10 Hz.
- Every comparable simulated next observation is checked against the next recorded observation.
- The last command is also executed as a separately interpreted **post-recording probe**. There is no following recorded observation to validate its outcome. The simulator is not stopped early, allowing full trajectory comparison and logging of the first success crossing.

## State agreement

| Measure | Result |
|---|---:|
| Episodes matching every comparable transition within 0.05 RMSE | 183 / 206 (88.8%) |
| Median episode maximum next-state RMSE | 0.0000295 coordinate units |
| Global mean next-state RMSE | 0.028715 coordinate units |
| Largest next-state RMSE | 10.614633 coordinate units |
| Episodes needing further initialization/dynamics investigation | 23 |

The median error is tiny. This supports compatible action timing, coordinates, keypoint order and dynamics for the majority of episodes. It does **not** justify claiming all trajectories match. The 23 outliers could involve unavailable initial velocity/contact state or sensitivity to reconstruction/physics precision; their cause has not been isolated.

All seven threshold crossings described below occurred in episodes whose recorded transitions matched the tolerance.

## Terminal conventions: the important finding

Every episode has these properties:

1. Its last **two** `next.done` entries are True.
2. Its final `next.reward` equals the preceding reward exactly.
3. It has no recorded observation following the last-row command.

There are 412 True done entries and zero True success entries in the full dataset. Only 19 of the 206 last actions equal the preceding action, so the action field itself is not uniformly a duplicate. The historical converter described below explains this pattern through shifting and repeating terminal fields. Its exact lineage to the pinned v3 dataset remains unverified.

```mermaid
flowchart TD
    A["Penultimate row: done = True"] --> B["Execute its action"]
    B --> C["Last recorded observation"]
    C --> D["Recorded reward is repeated in final row"]
    C --> E["Execute final-row command as a probe"]
    E --> F["Unrecorded next state: sometimes exceeds 95%"]
```

For ordinary rows, `next.reward` matches the simulator reward **after** the action much better than the reward before it. For the final row, that relationship reverses because the reward is repeated.

| Rows | Reward MAE versus after-action reward | Reward MAE versus before-action reward |
|---|---:|---:|
| Recorded next observation exists: 25,444 rows | 0.000256 | 0.008969 |
| Final row / no recorded next observation: 206 rows | 0.054983 | 0.000178 |

The reward labels are therefore not globally shifted incorrectly. The special issue is the terminal row. BC action training does not use rewards, but a TD/RL transition pipeline would need to handle these terminal rows explicitly rather than treating every row as an ordinary transition.

## Success and overlap

| Measure | Result |
|---|---:|
| Mean coverage at the final recorded observation | 84.71% |
| Mean final coverage after all recorded commands, including the probe | 89.95% |
| Full-command replay crossings above 95% | 7 / 206 |
| Crossings before the last-row probe, with a recorded next observation | 0 |
| Crossings occurring only after the last-row probe | 7 |

The **7/206 figure is a full-command replay measurement, not a certified expert demonstration success rate**. Every crossing occurs only after applying a command from the specially marked final row, whose next state is absent. Conversely, looking only at the final recorded observation would miss these possible continuations. Both facts matter.

For example, episode 20 contains 142 rows. Its recorded endpoint has 86.66% coverage. Replaying the final-row command reaches 96.61%, but the final recorded reward is the repeated earlier value. This last simulated transition has no recorded next observation against which to verify it.

![Final-row probe example](../src/pusht_expert_replay_audit/0dd21913eeb7b3bb/terminal_probe_example.png)

The simulator also distinguishes normalized reward from coverage:

$$r = \mathrm{clip}(c/0.95, 0, 1).$$

Here c is geometric coverage. A reward of 0.95 corresponds to 90.25% coverage; it is **not** the same as 95% coverage. The simulator's success condition in this installed version is c > 0.95. Keep the two metrics named explicitly.

## Source tracing: how recording and conversion handle the ending

This section records the source-level findings made after the numerical replay audit. It distinguishes code behavior from the still-unverified provenance of the pinned v3 dataset.

### The collector saves the observation/action pair before stepping

The original Diffusion Policy [PushT collection script](https://github.com/real-stanford/diffusion_policy/blob/main/demo_pusht.py) appends the current observation and human command to the episode, then calls the environment's step function. Its loop ends when the environment reports done. A successful final action can therefore lead to a new state that was never appended to the recording.

| Stored row | Observation before the action | Human command | Result after execution |
|---|---|---|---|
| 0 | s0 | a0 | s1, stored in the following row |
| 1 | s1 | a1 | s2, stored in the following row |
| Final | s2 | a2 | s3, possibly terminal and not stored |

**Correction to an earlier possible interpretation:** an absent final next observation or repeated final reward does not establish that the last action is fake, duplicated or unsuitable for behavior-cloning supervision. The collector records an actual human command. Its corresponding next-state transition still needs separate validation.

### The historical converter shifts and repeats terminal fields

A [historical copy of LeRobot's PushT converter](https://gitea.d-robotics.cc/chao.wu/Lerobot/src/commit/a4d77b99f0d731a5e82b0feab7eb8341de475fb3/lerobot/common/datasets/push_dataset_to_hub/pusht_zarr_format.py), commit `a4d77b99f0d731a5e82b0feab7eb8341de475fb3`, marks the final recorded frame done independently of the geometric success calculation. It shifts reward, done and success forward by one row, repeating each final value to preserve length. Actions are copied separately from the original recording. This is historical source code available in a mirror; it is not a verified provenance record for our pinned v3 files.

For an illustrative three-row episode:

| Field | Before conversion | Saved next-field values |
|---|---|---|
| Reward | [0.2, 0.6, 0.9] | [0.6, 0.9, 0.9] |
| Done | [False, False, True] | [False, True, True] |

This algorithm produces exactly the repeated-reward/two-done-flags pattern measured in all 206 episodes. It also explains why a recording boundary is not, by itself, a successful placement.

### Established versus still unresolved

| Question | Current evidence |
|---|---|
| Can a final action be genuine while its next observation is missing? | Yes; the original collector saves before stepping. |
| Can conversion alone create two final done flags and a repeated reward? | Yes; the historical shift-and-repeat rule does so. |
| Does done=True necessarily certify more than 95% coverage? | No; that converter marks the recording boundary independently of success. |
| Was this exact converter revision used for our pinned v3 dataset? | Not yet verified. Matching patterns support the explanation but do not prove lineage. |
| Why did each original recording stop at that point? | Still requires the original collector/environment version and raw episode boundaries. |
| Does the repeated final reward validate the final action's outcome? | No; a copied reward is not a measurement of the missing next state. |

To close the remaining questions, compare original raw archive episode boundaries, states and actions with the pinned converted rows; identify the converter/version migration history; and inspect the collection environment's exact stopping condition. Then repeat relevant terminal transitions under that original environment configuration. Do not silently discard final BC action labels, invent missing next states for TD learning, or change the success threshold based only on repeated metadata.

## What this means for the project

- The low success count cannot be attributed solely to the neural networks: the recorded demonstration/terminal contract is itself not a straightforward set of verified transitions ending above 95%.
- The learned policies still underperform the demonstration-level overlap and exhibit directly measured stalling. The endpoint convention does not explain away those policy failures.
- Preserve the 95% simulator criterion as a clearly reported metric. Also report continuous maximum coverage and normalized reward; do not silently change the success threshold to make results look better.
- Before further policy training, verify the pinned dataset's converter and collection-environment lineage and inspect the 23 replay outliers. Use only well-defined transitions if adding TD learning. Obtain precise successful terminal/recovery demonstrations if reliable 95% task completion is required.
- For the existing proposal, a fair BC architecture comparison remains meaningful even if success is low, provided offline error, continuous control scores, strict success and data limitations are all reported separately.

## Files and reproduction

Open [PushT_Expert_Replay_Audit.ipynb](../src/PushT_Expert_Replay_Audit.ipynb), run its cells top to bottom, and keep `AUDIT_EPISODE_IDS = None` for the full audit. It works locally or in Colab and requires no CUDA. Completed episode replays are cached by dataset/protocol/version and can be reused.

- [Protocol and dataset hash](../src/pusht_expert_replay_audit/0dd21913eeb7b3bb/protocol.json)
- [Per-episode summary](../src/pusht_expert_replay_audit/0dd21913eeb7b3bb/episode_summary.csv)
- [Per-step measurements](../src/pusht_expert_replay_audit/0dd21913eeb7b3bb/step_metrics.csv)
- [Terminal-row audit](../src/pusht_expert_replay_audit/0dd21913eeb7b3bb/terminal_row_audit.csv)
- [Conclusions](../src/pusht_expert_replay_audit/0dd21913eeb7b3bb/conclusions.json)

![Replay audit overview](../src/pusht_expert_replay_audit/0dd21913eeb7b3bb/audit_overview.png)

![Largest state-replay discrepancy](../src/pusht_expert_replay_audit/0dd21913eeb7b3bb/example_episode.png)

## Historical-cache cleanup

Aggregate audit CSVs, figures, protocol and conclusions remain directly available. Per-episode step/summary caches were consolidated into the [verified legacy archive](archive/README.md). Restore those entries to reuse the old per-episode cache; otherwise rerunning the audit replays the episodes and regenerates it.
