# Why the PushT policies stall in simulation

## Finding

**Repair outcome:** the tested change reduced stalling and improved overlap on 50 new starts, but success remained 0/50. The failure is partially mitigated, not fully solved. See the confirmation results below.

The original simulator evaluation completed 150 episodes: 50 starts each for MLP, LSTM and Transformer. All three policies scored 0/50 successes; all episodes reached the 300-action limit. The simulator requires more than 95% coverage to report success.

The main observed symptom is a stationary fixed point: the policy eventually predicts a pusher target almost identical to the current pusher position, although the T block is not on its goal. There is no evidence so far of a checkpoint-normalization or simulator-coordinate bug. A learned-policy problem is the leading hypothesis, rather than a proven single root cause.

## Measured baseline

Configuration: fold 0, training seed 42, history K=4, action horizon H=1, dropout 0.1. Simulator starts: 10000 through 10049, at 10 Hz, for at most 300 actions.

| Policy | Successes | Mean maximum coverage | Best coverage in any episode | Mean final coverage | Stalled endings |
|---|---:|---:|---:|---:|---:|
| MLP | 0/50 | 9.42% | 85.82% | 6.78% | 50/50 |
| LSTM | 0/50 | 7.67% | 64.20% | 3.82% | 50/50 |
| Transformer | 0/50 | 11.11% | 88.46% | 7.08% | 42/50 |

A stalled ending means that, over the final 50 actions, both mean pusher displacement and mean distance from pusher to commanded target were below 0.1 simulator coordinate units. Coverage can already be nonzero at reset; maximum coverage alone is not a measure of improvement from the initial state.

The LSTM also clipped 2,076/15,000 actions to simulator bounds (13.84%), versus 294/15,000 for MLP (1.96%) and none for Transformer. This is consistent with some unreliable extrapolation, but clipping alone does not explain the failures of all three models.

Sources: [model summary](baselines/simulator_original_50_summary.csv), [per-checkpoint summary](baselines/simulator_original_50_checkpoints.csv), and the per-episode JSON traces beside them.

## One actual example: LSTM, start 10000

The policy initially moves, then stops at an ineffective target. The following values come directly from its saved trace; pusher position is measured after executing the listed command.

| Action step | Pusher position | Commanded target | Coverage |
|---:|---|---|---:|
| 1 | (117.08, 255.75) | (119.66, 255.16) | 63.39% |
| 25 | (188.68, 204.98) | (190.55, 200.69) | 39.25% |
| 50 | (234.13, 175.58) | (236.12, 175.81) | 42.71% |
| 100 | (244.49, 178.53) | (244.45, 178.53) | 42.71% |
| 200 | (244.25, 178.47) | (244.25, 178.47) | 42.71% |
| 300 | (244.25, 178.47) | (244.25, 178.47) | 42.71% |

At the end, the model has not completed the task, but its command gives the pusher no reason to move. Simply increasing the timeout would not resolve an exactly stationary fixed point.

## Why low offline MSE can coexist with failure

Training evaluates predictions on observations from human demonstrations. During deployment, a small action error changes contact, block rotation and later observations. The next model input can therefore differ from anything that occurred along an expert trajectory. An LSTM that resets its hidden state for each K-frame window still has only that finite observation history; it does not retain a separate task plan across an episode.

```mermaid
flowchart TD
    E["Expert observation windows"] --> T["Train policy with action MSE"]
    T --> P["Policy predicts target"]
    S["Current simulator observations"] --> P
    P --> A["Execute action and change contact"]
    A --> S
    S --> U["State outside demonstrated trajectories"]
    U --> F["Target approaches current pusher position"]
    F --> S
```

MSE also favors an average prediction when the demonstrated action is ambiguous. For example, suppose a pusher at (200, 300) could reasonably go left toward (180, 300) or right toward (220, 300). Their average is (200, 300), which produces no movement. This is an illustrative mechanism, not a claim that these two actions were measured in this dataset.

A stationary history can satisfy approximately

$$\pi(o_{t-K+1:t}) \approx p_t,$$

where the policy outputs an absolute target position and the pusher is already at that position. The simulator controller then has essentially zero position error to act on. The recorded endings directly demonstrate this symptom; conditional averaging and distribution shift are plausible explanations for how it arose.

## Checks already performed

1. Saved normalization means exactly matched statistics computed from the original training episodes.
2. Reloaded single-run checkpoints reproduced their recorded raw-coordinate test MSE: MLP 159.195, LSTM 83.716, Transformer 132.975. A current-position action baseline had MSE 438.513 on those same held-out frames. The models learned useful offline predictions, but their error metric does not establish closed-loop control quality.
3. Simulator and dataset use compatible 18D observations: pusher x/y followed by eight ordered block keypoints. Ordered pairwise landmark distances, orientation and the 10 Hz control rate were checked.
4. Five expert trajectories were replayed after reconstructing their exact initial pusher and block geometry. Recorded next-state trajectories matched to rounding precision. One replay reached simulator success. This is strong evidence against a gross action-scale, control-rate, shape or dynamics mismatch for those examples.
5. Evaluation uses model.eval(), checkpoint-specific normalization, unnormalized absolute targets, fresh episode history and action-space clipping.

These checks do not prove that the policies recover from unseen states, that model capacity is sufficient, or that the deployment distribution is adequately covered by demonstrations.

## Repair experiment and interpretation

Pilots were evaluated separately from the preserved baseline. It trains an LSTM at K=4, H=8 on the same fold and training seed, with validation patience increased from 3 to 10. Validation MSE selects the training checkpoint; simulator development starts 20000 through 20009 are separate from the original final-evaluation starts 10000 through 10049.

Two execution protocols are compared: predict eight actions but execute only the first before replanning (the proposal protocol), and execute four consecutive predicted actions before replanning (an explicitly different control-protocol ablation). A longer prediction horizon can encourage the representation to contain future motion, and short action chunks can reduce repeated regression to an ineffective first target. Neither change guarantees success or solves arbitrary distribution shift.

The original checkpoints and 150 failing simulator episodes are retained. Measured pilot outcomes and limitations are recorded below. No hand-coded recovery move, expert action or success-threshold change is used to make a learned policy appear successful.


## Implemented repair path

The notebook now includes an optional **REPAIR - Relative Coordinates and Action-Horizon Pilot** section. It does not change the original MLP/LSTM/Transformer checkpoints or their interpretation.

- **Longer action horizon:** train H=8 instead of H=1, while keeping K=4 in the pilot.
- **Relative geometry:** keep absolute pusher x/y, but subtract the pusher position from each block keypoint at every observation frame. This exposes the geometry of the pusher relative to the block directly.
- **Relative action targets:** predict future target offsets from the current pusher position. Convert these back to absolute targets before calling the simulator. Zero output still means no movement; this is an inductive-bias change, not a guaranteed anti-stall controller.
- **Training-only position perturbations:** perturb the pusher position by Gaussian noise with standard deviation 3 units, using one shared perturbation across a history window. Block positions and expert absolute target positions stay fixed; relative targets are recomputed consistently. This preserves temporal differences while teaching a small neighborhood of corrections.
- **Checkpoint-specific decoding:** observation/action representation is recorded in checkpoint config. Old checkpoints default to absolute inputs/targets and produce exactly their previous predictions.
- **Explicit execution ablation:** `SIM_EXECUTION_STEPS = 1` retains the proposal's replan-every-step protocol. Setting it to 4 executes four predicted actions before replanning. Simulator histories still observe every step. It must not exceed the predicted horizon, and a different protocol gets a separate results directory.

Illustrative coordinate example (not a measured trajectory):

| Quantity | Original sample | After a (+3, -2) pusher perturbation |
|---|---|---|
| Pusher position | (200, 300) | (203, 298) |
| One block keypoint | (240, 340) | (240, 340) |
| Relative block keypoint | (40, 40) | (37, 42) |
| Expert absolute action target | (220, 310) | (220, 310) |
| Relative action target | (20, 10) | (17, 12) |

Decoding the perturbed label gives (203, 298) + (17, 12) = (220, 310), so the same expert target is retained. This approximation can help nearby pusher-state errors; it does not provide correct expert labels for a displaced/rotated block far from demonstrations.

### How to run the saved pilots

Run the new `policy_features` definition and updated `predict_chunk` cell, the model definitions, SIM settings and SIM helper definitions. Then use the following settings and run SIM evaluation/summary:

```python
RUN_SIMULATION = True
SIM_CHECKPOINT_SOURCE = "custom"
SIM_CUSTOM_CHECKPOINTS = [OUT / "repair_pilot" / "LSTM_relative_h8.pt"]
SIM_EXECUTION_STEPS = 1  # chosen confirmation protocol
SIM_EPISODE_SEEDS = list(range(20000, 20010))  # development starts
SIM_VIDEO_SEEDS = SIM_EPISODE_SEEDS[:2]
```

For the plain H=8 checkpoint, use `LSTM_h8.pt`. For the original proposal protocol, use `SIM_EXECUTION_STEPS = 1`. To train another repair pilot, set `RUN_REPAIR_TRAINING = True` in the REPAIR section; it uses separate fingerprinted output folders and stores the resulting path in `repair_checkpoint_path`. Assign that path in `SIM_CUSTOM_CHECKPOINTS` to evaluate it.

### Validation of code changes

Checks passed for unchanged legacy predictions, relative-coordinate encoding and action decoding, two-epoch miniature training, RNG restoration, completed-training reuse, custom checkpoint loading, live four-action chunk execution, protocol separation and the plain absolute-coordinate ablation. These checks verify implementation behavior, not task success.


## Measured repair outcomes

### Development comparison

All five rows use the same 10 development starts, 20000..20009. This is a small model-development comparison, not a final generalization claim. Both H=8 trainings used validation patience 10 and the best validation checkpoint; the plain H=8 run selected epoch 61 and the relative/jitter run selected epoch 62.

| Variant | Successes | Mean maximum overlap | Mean final overlap |
|---|---:|---:|---:|
| Original LSTM H=1, execute 1 | 0/10 | 10.07% | 8.87% |
| Plain H=8, execute 1 | 0/10 | 13.91% | 12.04% |
| Plain H=8, execute 4 | 0/10 | 31.87% | 19.56% |
| Relative H=8 + jitter, execute 1 | 0/10 | 44.17% | 38.53% |
| Relative H=8 + jitter, execute 4 | 0/10 | 45.04% | 38.09% |

Data: [development comparison](baselines/relative_h8_development_comparison.csv). The four-action protocol substantially helped the plain H=8 model. After relative encoding/jitter, replanning every step and executing four actions had similar average maximum overlap. Therefore the confirmation test retained **one action per replan**, matching the proposal and reducing protocol changes.

### Frozen 50-start confirmation

The chosen relative H=8 checkpoint was frozen before evaluating 50 new starts, 30000..30049. The original LSTM was evaluated on the identical starts and time limit. No expert actions, threshold relaxation or recovery heuristics were used.

| Policy | Successes | Mean maximum overlap | Mean final overlap | Stalled endings |
|---|---:|---:|---:|---:|
| Original H=1 | 0/50 | 10.25% | 6.93% | 49/50 |
| Relative H=8 | 0/50 | 35.58% | 26.56% | 21/50 |

![Original and repaired policy on the same 50 fresh simulator starts](assets/pusht_repair_confirmation.png)

Sources: [confirmation summary](baselines/relative_h8_confirmation_summary.csv), [per-start results](baselines/relative_h8_confirmation_episodes.csv), [frozen checkpoint hashes and protocol](baselines/relative_h8_confirmation_protocol.json).

### What this establishes

The change mitigates the stationary-target symptom and improves task progress beyond the development starts. It **does not fix task completion**: both policies still achieved 0/50 successes. The remaining failure involves unreliable pushing/rotation and reaching the strict final goal region. Continuing to move is necessary in these failed cases but is not sufficient for successful manipulation.

Only one training fold/seed and one repaired architecture have been tested. Relative inputs, relative targets, longer horizon, longer patience and augmentation were changed together, so the gain cannot be attributed to one factor. The new 50 starts were not used to select the checkpoint or execution protocol; they have now been inspected and should not be repeatedly reused for further tuning without disclosing that.

Keep these results as an honest negative/partial-improvement result. Next experiments should separate these factors and train all three architectures under the same representation. If robust recovery remains absent, genuinely corrective expert-labeled states or a richer action-distribution model may be needed. Arbitrary movement injected at inference would change the controller and should not be presented as learned-policy success.


## Additional dataset endpoint audit

Using the installed simulator's T geometry and fixed goal pose, the final **recorded observation** of each of the 206 demonstrations was reconstructed geometrically. Their mean coverage was 84.71%, ranging from 77.22% to 90.14%; none of those recorded endpoints exceeded 95%. The fitted mean terminal block pose was approximately (255.38, 255.85, 0.7843 rad), close to the simulator goal (256, 256, 0.7854 rad), so this does not indicate a systematic goal-position offset. Terminal pose spread was about 5 coordinate units per axis and 0.057 rad in angle; thin block arms make small pose errors consequential for overlap.

Data: [expert final-observation coverage audit](baselines/expert_final_coverage.csv).

This is a dataset/terminal-convention limitation to investigate, not a reason to silently relax the simulator threshold. A recorded endpoint is not necessarily the state after applying the last recorded action; final unrecorded transitions can matter. The earlier expert replay did cross the success threshold in one checked trajectory. Consequently, these observations do **not** prove that all demonstrations fail when replayed. They do show that low action MSE and matching the recorded terminal-pose distribution are insufficient guarantees of the more precise simulator goal condition.

The remaining 0/50 completion result should therefore be reported honestly. More precise successful terminal behavior and corrective states may be needed, in addition to addressing the observed early stalling. An expert-replay audit over full episodes, including velocity and terminal-action conventions, is the next data-quality check before attributing every failure to network architecture.


## Follow-up: full expert replay audit

The full 206-episode audit is now complete. See [PushT_Expert_Replay_Audit.md](PushT_Expert_Replay_Audit.md) and the separate replay notebook. 183/206 episodes match every comparable next state within 0.05 RMSE. Seven full-command replays cross 95%, all only after executing the final-row command; that row has no recorded next observation, repeats its reward, and belongs to an episode whose last two done flags are True. These crossings are post-recording probes, not a certified expert success rate. The terminal convention and 23 state-replay outliers remain to be resolved. This qualifies the earlier five-episode and endpoint-only observations above.


## Follow-up: collector and converter source behavior

Source tracing is recorded in [the expert replay audit report](PushT_Expert_Replay_Audit.md#source-tracing-how-recording-and-conversion-handle-the-ending). The original collector saves each observation/human-action pair before executing the action, so the final outcome may be absent. Historical conversion code independently marks the recording boundary and shifts/repeats the reward, done and success fields. This explains the observed terminal-field pattern without implying that the final action is fake. The precise converter lineage and original environment stop condition for our pinned dataset remain unverified.


## Next notebook experiment: a mixture action head

The original notebook now includes an optional four-component Gaussian-mixture head for each of the existing MLP, LSTM and Transformer feature extractors. This tests the hypothesis that squared-error regression averages incompatible expert action modes. That hypothesis remains unproven for these failed rollouts.

Each component predicts one entire H-action chunk. Training minimizes masked negative log likelihood per valid action coordinate; inference selects the highest-weight component's mean chunk rather than averaging components. Final recorded actions remain valid BC targets; only future targets beyond the episode boundary are masked. Existing checkpoints default to their original deterministic decoding.

The REPAIR section defaults to LSTM, K=4, H=8, relative geometry/actions and 3-unit pusher jitter, matching the preceding relative pilot except for the action head. Set `REPAIR_DISTRIBUTION = "deterministic"` for the matching MSE control. Training remains opt-in through `RUN_REPAIR_TRAINING = True` and writes a separate experiment directory. Its printed validation loss is NLL, so do not compare its numeric magnitude directly with the previous MSE losses.

An optional `goal_error` observation representation saves simulator-derived target keypoints with the checkpoint and exposes target-minus-current errors. With a fixed target and independent feature normalization this is a sign-flipped version of normalized absolute landmarks, so it adds no new state information. Leave it unchanged while testing the mixture-head hypothesis.

Simulator summaries now distinguish policy variants and include peak normalized reward and stalled endings alongside raw overlap and strict success. Keep development seeds 20000..20009 for tuning; previously inspected seed sets are not unseen final evaluations.

Validation performed on this implementation: two-epoch training on a small real-data subset, saved-checkpoint reload/reuse, RNG restoration, a five-step live simulator rollout, summary generation, and likelihood/gradient/masking checks for all three backbones. Whole-chunk likelihood agrees with PyTorch's mixture-distribution reference; original checkpoint actions remain exactly unchanged. These are implementation checks, not evidence of improved task completion. At the time of those implementation checks, no full GMM training or success-rate evaluation had been performed. The subsequent local execution reused a completed 83-epoch GMM run and found 3/10 development successes; see [the completed run and limitations](PushT_Local_Repair_Run.md).

## Preserved historical results

Baseline tables and earlier pilot measurements are consolidated in [doc/baselines](baselines/README.md). Superseded raw traces and run caches are preserved in [the verified archive](archive/README.md); current model checkpoints and the matched 50-start evaluations remain active. The repair rationale, source mapping and BibTeX are in [the original-versus-repaired comparison](PushT_Original_vs_Repaired_LSTM.md#sources-and-citation-guidance).
