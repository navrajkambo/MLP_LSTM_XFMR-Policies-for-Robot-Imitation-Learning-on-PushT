# Proposal experiments: completed controlled study

**Completion update (8 December 2026):** all 270 models and 13,500 matched task evaluations are complete, along with the 270-case compounding diagnostic. See [the final findings](PushT_Final_Evaluation_Findings.md). The instructions below describe the reproducible workflows; reruns reuse completed outputs.

Simulation videos are omitted by your scope decision on 7 December 2026. The new **PROPOSAL** section in `src/PushT_Imitation_Learning.ipynb` implements the remaining ablations and a replay-referenced compounding-error diagnostic. The existing six-condition history study and its results remain available.

## Run from the notebook

Reload the notebook from disk. Save any setting changes before using a shortcut: shortcuts read the saved notebook.

1. **Preview remaining proposal experiments - one cell** shows the scheduled models and reusable caches, without training or simulation.
2. **Train remaining proposal ablations - one cell** trains only missing conditions and writes held-out offline metrics.
3. **Evaluate proposal ablations - one cell** runs the matched simulator comparison after training is complete.
4. **Analyze compounding error - one cell** is independent of steps 2–3 and can run now using the already completed k=1/4 models.

Run one shortcut at a time. Completed training runs and complete simulator/diagnostic episodes are reused on rerun. An interrupted training run restarts that model; an interrupted rollout restarts that rollout. The local shortcuts skip Colab. Colab users run the shared setup/INIT, CV/SIM/history definitions, and the PROPOSAL section with `pusht_proposal_experiments.py` beside the notebook, enabling only the desired stage flag.

## Controlled design and budget

| Condition | k | Predicted actions H | Dropout | Comparison |
|---|---:|---:|---:|---|
| `history_k1` | 1 | 8 | 0.1 | Current-state control and primary MLP baseline |
| `history_k2` | 2 | 8 | 0.1 | Add one past observation |
| `history_k4` | 4 | 8 | 0.1 | Common reference condition |
| `history_k8` | 8 | 8 | 0.1 | Extend available past observations |
| `horizon_H1` | 4 | 1 | 0.1 | Isolate prediction horizon at fixed history/dropout |
| `dropout_off` | 4 | 8 | 0 | Isolate dropout at fixed history/horizon |

Each condition includes MLP, LSTM and Transformer, five episode folds and three training seeds. This is **270 checkpoints**, with **90 compatible existing models and 180 new models** under the current settings. Fifty matched starts per checkpoint gives **13,500 simulator episodes**, of which the existing **4,500** can be reused, leaving **9,000 new episodes**. A full factorial would require 720 checkpoints; the implemented design tests each proposed factor separately and does not estimate all interactions. Missing conditions are implemented, not already completed.

Relative coordinates, four GMM components, training jitter, optimizer, maximum epochs, early stopping, train-only normalization and checkpoint selection stay fixed. Horizon and dropout changes update both the model configuration and the globals used to construct training windows; they receive distinct experiment fingerprints. Compatible k=1/4 fingerprints match the completed CV runs exactly. Each policy still executes **one** action before replanning, including H=8 models. Training an H=1 model is different from executing one action from an H=8 model.

For the H comparison, use **first-action raw MSE**. Averaging an H=1 error against an H=8 chunk average compares different prediction tasks. Full chunk errors remain available as supplementary measurements. Training NLL is a different objective from either error metric, and likelihood values across different chunk dimensions are not the main outcome.

The simulator uses the same starts 60000–60049, frozen weight hashes, package versions, raw-coverage success criterion and 300-step limit as the completed history study. Existing complete, exactly matching evaluation protocols are read in place: trajectory caches are not duplicated. New results go into a separate proposal-study folder. Coverage/success differences are paired by fold, training seed and start against (a) the same architecture at k=4/H=8/dropout=0.1, (b) its k=1 control, and (c) MLP k=1. A positive difference favours the candidate, except stalled-ending rate, where lower is better.

These starts have been inspected. Treat the expanded ablations as descriptive matched experiments, not a newly untouched final test. Further tuning should use development starts, followed by a new reserved evaluation set.

## Compounding-error diagnostic

The defaults select the two completed history conditions (k=1/4), all three architectures, five folds and three seeds. For each test fold, choose three held-out demonstration episodes long enough to supply 100 transitions, with a fixed selection RNG (42000 + fold). The same episodes are used across architectures, histories and training seeds. This produces **270 diagnostic rollout cases**, each lasting 100 control steps (10 seconds), from **15 distinct demonstration starts** repeated across conditions/seeds.

For each case:

1. Reconstruct the initial pusher and block pose by rigidly fitting the eight ordered landmarks, using the same SVD method as the expert-replay audit. Create fresh physics spaces and zero initial velocities for both expert and learner.
2. Replay the recorded expert commands in the simulator, saving the reference observation before and after every command. This gives a dynamically consistent expert reference in the same installed simulator.
3. Run the learned policy autonomously from the identical initial state. Its inputs contain its own observed state history; it executes the first predicted target before observing again.
4. At each time, also query the same policy on the expert-replay observation history. This is **teacher forcing of observations**, not teacher forcing of previous actions. It measures action error without feeding the policy its autonomously altered observations.
5. Compare both predicted/applied commands with the recorded expert command at the same time index. Compare the autonomous block/pusher with the expert simulator reference. Also measure expert-replay observations against the original recorded next observations as a calibration check.

The plotted quantities are:

\[
E_{\mathrm{TF}}(t)=\tfrac12\|\operatorname{clip}(\pi(o^{\mathrm{expert}}_{t-k+1:t}))-a_t^*\|^2,
\quad
E_{\mathrm{free}}(t)=\tfrac12\|\operatorname{clip}(\pi(o^{\mathrm{free}}_{t-k+1:t}))-a_t^*\|^2.
\]

\[
D_{\mathrm{block}}(t)=\sqrt{\frac1{16}\sum_{i=1}^{8}\|b^{\mathrm{free}}_{i,t}-b^{\mathrm{expert\ replay}}_{i,t}\|^2}.
\]

This RMSE is per coordinate, using all eight ordered landmarks; it reflects translation and orientation differences. The second plot shows `E_free - E_TF`, and the third shows replay-to-recording observation RMSE. Time steps are aligned with the observation *after* each action for state errors. At the first step, teacher-forced and autonomous action errors must agree because their input histories are identical.

Diagnostic rollouts deliberately continue after the usual success termination to provide a common fixed horizon; these are **not** additional standard success-rate evaluations. The chosen episodes must contain at least 101 recorded observations; the final command without a recorded next observation is excluded from this diagnostic's calibration only. The behavioral-cloning training targets still retain final recorded actions.

Interpretation has limits: an alternative successful path can diverge from the human's path, and clock alignment does not allow for different execution speeds. Replay mismatch, unrecorded initial velocities and the long-episode selection can also affect the measurements. A widening autonomous/teacher-forced gap and increasing path drift are operational evidence consistent with compounding error, not proof of a universal quadratic law or a unique causal explanation. Report replay calibration alongside drift and retain per-episode data rather than excluding inconvenient results.

## Outputs

Under `src/pusht_keypoints_run/repaired_policies/proposal_experiments/<study id>`:

| File | Contents |
|---|---|
| `study.json`, `training_plan.csv` | Frozen condition design, CV identities and reuse counts |
| `training_complete.json` | Checkpoint locations and hashes, written after the full selected grid finishes |
| `offline_runs.csv`, `offline_seed_means.csv`, `offline_summary.csv` | Point-action errors; first-action error is the comparable H=1/H=8 outcome |
| `offline_prediction_index.csv` | Offline chunk error by prediction index; not autonomous rollout error |
| `simulator/<id>/proposal_simulator_protocol.json` | Frozen evaluation protocol |
| `episodes.csv`, `per_checkpoint_summary.csv`, `seed_means.csv`, `condition_summary.csv` | Simulator outcomes and descriptive seed variability |
| `paired_*differences.csv` | Matched contrasts to the three references described above |
| `evaluation_sources.json` | Exact reused/new result directories and source CSV hashes |
| `proposal_ablations.png` | Success and final-overlap comparisons |

Compounding results are separate under `proposal_experiments/compounding/<protocol id>`: `protocol.json`, one cached JSON per case, `steps.csv`, `seed_curves.csv`, `error_by_rollout_step.csv`, `selected_horizons.csv`, `compounding_error.png`, and `analysis_complete.json`.

Both simulator and drift summaries first average episodes/starts per checkpoint, then folds within seed, then report mean and sample SD across training seeds. The seed SD is descriptive, not a confidence interval. Folds have overlapping training sets; repeated starts are not independent new initial states.

## Verification

`src/test_proposal_experiments.py` exercises one-epoch real-data training for all six conditions and all three architectures, preservation of compatible checkpoint timestamps, isolated shortcut dispatch, protocol-matched simulator reuse and rejection of a changed protocol, paired contrasts, held-out-only drift cases, first-step teacher/free equivalence, cached resume, RNG restoration and an expert-command oracle with zero measured path drift. The full training/evaluation budgets are not launched by those checks.

See [the actual full-data plan](PushT_Remaining_Proposal_Plan.csv) and [preflight receipt](PushT_Remaining_Proposal_Preflight.json) for verified reusable counts. The existing report remains a snapshot of the completed k=1/4 study; incorporate the new measurements only after their corresponding stages finish.
