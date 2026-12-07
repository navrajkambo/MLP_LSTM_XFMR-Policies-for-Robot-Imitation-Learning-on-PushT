# Original versus repaired LSTM

Both models learn from recorded human actions using **behavioral cloning**. Neither uses reinforcement learning or TD updates.

## What changed

Both retain the same recurrent backbone: two LSTM layers with 64 hidden units, dropout 0.1, and a four-observation history (K=4).

| Part | Original LSTM | Repaired LSTM |
|---|---|---|
| Block inputs | Absolute landmark coordinates | Each landmark relative to that frame's pusher position; absolute pusher position is retained |
| Action coordinates | Absolute pusher target position | Offset from the current pusher position, converted back before execution |
| Prediction horizon | One action (H=1) | Eight-action chunk (H=8) |
| Output head | One deterministic prediction | Four Gaussian mixture components, each describing a whole action chunk |
| Training loss | Mean squared error (MSE) | Masked mixture negative log likelihood (NLL) |
| Training augmentation | None | 3-unit pusher-position jitter, constant across each input window; action offsets adjusted consistently |
| Early stopping patience | 3 epochs | 10 epochs; both allow at most 100 epochs |

Relative coordinates expose where the pusher is in relation to the block. Retaining its absolute position preserves information about the fixed target. These are coordinate changes, not additional observations.

The mixture head can represent multiple plausible expert action patterns. Squared-error training can average conflicting actions; the repaired policy instead selects the highest-weight component's entire mean chunk. This was a repair hypothesis, not an established diagnosis of every original failure.

Although it predicts eight actions, **the simulator executes only the first and replans** after the next observation. Jitter teaches limited tolerance to nearby pusher positions; it does not provide expert recovery demonstrations for arbitrary errors. Both models preserve real final-row action labels and mask only unavailable future targets.

## Comparison on identical starts

Both fixed checkpoints were evaluated on starts **40000..40049**, using the same simulator/package versions, 300-step limit and one action per replan. Success requires raw overlap greater than 95%. The original model was evaluated for this comparison; the repaired model's matching saved evaluation was reused. Checkpoint hashes and protocol checks are recorded below.

| Measure | Original | Repaired |
|---|---:|---:|
| Successful starts | 0/50 | 23/50 |
| Success rate | 0% | 46% |
| Mean peak overlap | 10.97% | 79.37% |
| Mean final overlap | 5.84% | 76.47% |
| Stalled endings | 48/50 | 4/50 |

The repaired policy achieved higher peak overlap on **44/50 starts**, tied on 6, and was worse on 0. It succeeded on 23 starts where the original failed.

![Matched LSTM comparison](assets/pusht_lstm_paired_comparison.png)

This establishes improvement for these two checkpoints on this fixed start set. Because coordinates, horizon, head, augmentation and patience changed together, it does **not** isolate the mixture head's contribution or establish performance across training seeds/folds. Further tuning would make these inspected starts development data; reserve a new set for any later final evaluation.

- [Comparison summary](PushT_LSTM_Comparison_Summary.csv)
- [Paired per-start measurements](PushT_LSTM_Comparison_Per_Start.csv)
- [Frozen checkpoint hashes and evaluation references](PushT_LSTM_Comparison_Provenance.json)
- [Reproduction script](../src/compare_pusht_lstm.py)


## Sources and citation guidance

These verified primary papers and official implementation references support the repair. This mapping was checked during the documentation update; it does not imply that every source was consulted before the first pilot or that our exact configuration reproduces a paper. ACT [R3] is additional related reading.

| Repair idea | Reading / location | Relationship to our implementation |
|---|---|---|
| GMM action distributions and likelihood training | [R1], Section 4.4; [R4], GMM policy classes | Motivation for a distributional BC head. Our whole-chunk mixture, masking and deterministic component selection are custom. |
| Action-sequence prediction and replanning | [R2], Sections II-C and IV-C | Motivation for separate prediction/execution horizons. H=8 prediction with one-step execution is a project setting. |
| Action chunks in imitation learning | [R3], Sections IV-A and VI-A | Related background; we did not implement ACT's CVAE or temporal ensembling. |
| Rollout evaluation alongside supervised loss | [R1], Section 4.5 | Supports measuring simulator outcomes separately from validation loss. Our 23/50 result is project evidence. |
| Relative landmarks and action offsets | Project-specific engineering choice | Features: `[pusher, block_landmarks - pusher]`; targets: `expert_action[t+j] - pusher[t]`. No source is claimed to prescribe this exact transform. |
| Jitter, four components, scale floor, decoder and patience | Project-specific engineering choices | The 3-unit jitter, four components, minimum normalized standard deviation 0.02, highest-weight-component decoder and patience 10 were experimental settings. Jitter does not supply expert recovery labels. |

Multimodal averaging remains a possible failure mechanism, not a proven explanation for every original failure. Multiple factors changed together. The resulting policy remains BC; it implements neither diffusion nor ACT.

### References to read and cite

**[R1]** A. Mandlekar et al., “What Matters in Learning from Offline Human Demonstrations for Robot Manipulation,” *Proceedings of the 5th Conference on Robot Learning*, PMLR 164, pp. 1678–1690, 2022. [Publication and publisher BibTeX](https://proceedings.mlr.press/v164/mandlekar22a.html) · [PDF](https://proceedings.mlr.press/v164/mandlekar22a/mandlekar22a.pdf). Start with Sections 4.4–4.5: GMM versus deterministic policies, and policy-selection limitations. The conference was CoRL 2021; proceedings publication year is 2022.

**[R2]** C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel, and S. Song, “Diffusion Policy: Visuomotor Policy Learning via Action Diffusion,” 2023, arXiv:2303.04137v4. [Versioned paper](https://arxiv.org/abs/2303.04137v4) · [Full text](https://arxiv.org/html/2303.04137v4). Sections II-C and IV-C cover prediction/execution horizons, temporal consistency and idle-action concerns. This citation identifies the 2023 version; the expanded 2024 version has a different author list.

**[R3]** T. Z. Zhao, V. Kumar, S. Levine, and C. Finn, “Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware,” 2023, arXiv:2304.13705v1. [Paper](https://arxiv.org/abs/2304.13705v1) · [Full text](https://arxiv.org/html/2304.13705v1). Sections IV-A and VI-A cover action chunking and temporal ensembling. This is related literature; our repair is not ACT.

**[R4]** ARISE Initiative, *robomimic official documentation and source code*. [Implemented algorithms](https://robomimic.github.io/docs/introduction/implemented_algorithms.html) · [Models](https://robomimic.github.io/docs/modules/models.html) · [`robomimic/algo/bc.py`](https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/algo/bc.py). These document GMM variants for feedforward, recurrent and Transformer BC; the code implements negative-log-likelihood training. Documentation labels itself version 0.5; the code link follows mutable `master`. Cite [R1] for the research and [R4] for implementation details. Our notebook is a custom implementation, not a robomimic run or a line-for-line port.

### Suggested report wording

> We evaluated a behavioral-cloning policy with a Gaussian-mixture head, following established GMM BC practice [R1, R4]. Action-chunk prediction with receding-horizon execution was motivated by sequence-policy literature [R2]; ACT provides related background [R3]. We additionally introduced project-specific relative coordinates and small pusher-position perturbations. On 50 identical simulator starts, the original and modified LSTM checkpoints achieved 0/50 and 23/50 successes. This measures the combined modification, rather than the isolated contribution of the mixture head.

Use the local CSVs and checkpoint provenance for the numerical result. Collector/terminal-field references are documented in [the expert replay audit](PushT_Expert_Replay_Audit.md#source-tracing-how-recording-and-conversion-handle-the-ending).

Ready-to-import entries are in [PushT_Repair_References.bib](PushT_Repair_References.bib), using keys `mandlekar2022whatmatters`, `chi2023diffusionpolicy`, `zhao2023act`, `robomimicAlgorithms`, and `robomimicBCSource`.

## Data kept with this document

The CSVs in this folder are exact copies of the saved comparison inputs/results. Coverage and success rates are stored as fractions (0.46 means 46%). The per-start file has one row per matched seed; positive coverage differences favor the repaired model. Both full simulator CSVs retain per-episode metrics, including action clipping and stalled endings. The provenance JSON records file hashes, checkpoint hashes and source evaluation references.

- [Original simulator results, 50 starts](PushT_LSTM_Original_Simulator_Results.csv)
- [Repaired simulator results, 50 starts](PushT_LSTM_Repaired_Simulator_Results.csv)

## Applying the repair to all three architectures

Yes: use the same relative observations/actions, K=4, H=8, four-component mixture head, pusher jitter, masking and training budget for MLP, LSTM and Transformer, while retaining their distinct backbones. The main notebook now applies this repaired pipeline to all three architectures in P1/P2/P3 and cross-validation. Shared settings precede INIT and the training loops; a separate repair-training section is no longer needed.

There is one repaired training configuration and no original/repaired switch. Legacy loading remains available internally for the frozen comparison only. Keep the original checkpoints/results as baselines and store new runs separately. Use matching episode splits, training seeds, validation selection and simulator starts across architectures. Compare common point-action error and simulator metrics; NLL values cannot be compared numerically with MSE. A larger evaluation should repeat across the proposal's five folds and three seeds. A deterministic relative H=8 control is also needed to isolate the mixture head from the other repair changes.


## Current notebook training workflow

Use **Train repaired MLP, LSTM and Transformer - one cell** for a local run. The shared settings default to K=4, H=8, four GMM components, 3-unit training jitter, 100 maximum epochs and patience 10. Enable `RUN_CROSS_VALIDATION` there for the 45-run sweep. Save setting edits before running the shortcut. Colab users run Setup A and the shared sections in order.

New checkpoints/results are isolated under `pusht_keypoints_run/repaired_policies/<configuration fingerprint>`. Training and validation use GMM NLL; test tables retain normalized/raw-coordinate point-action MSE. The stay-current-pusher predictor is the simple relative-action baseline. The existing 23/50 frozen-checkpoint result remains a historical measurement, not a new result for all three architectures.

Integration checks used a small real-data subset: two training epochs for all three policies, two folds of CV, checkpoint save/reload, fold-specific normalization with held-out-data leakage checks, consistent jitter/target decoding, terminal masks, cached CV reuse, RNG restoration and five-step simulator rollouts for all three architectures. These checks validate the wiring; full new MLP/Transformer training and the 45-run sweep have not yet been performed.

Detailed model equations, the exact masked likelihood loss and block diagrams are in [PushT_Repaired_Policy_Equations.md](PushT_Repaired_Policy_Equations.md).
