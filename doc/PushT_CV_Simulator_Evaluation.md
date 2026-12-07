# Evaluate the completed CV policies

1. Reload `src/PushT_Imitation_Learning.ipynb` from disk.
2. Run only the cell under **Evaluate all cross-validation models - one cell** near the top.
3. Wait for **Local run completed**, then save the notebook outputs.

No training or manual SIM settings are needed. The run loads all 45 checkpoints from experiment `2e61aa056721e236` and evaluates each on the same 50 starts, 50000..50049: **2,250 episodes**, 750 per architecture. Each episode has a 300-step limit; the policy executes one action before replanning. Success uses the simulator's existing greater-than-95% raw coverage criterion. Videos are disabled.

The checkpoints and their SHA-256 hashes are fixed in [the evaluation protocol](PushT_CV_Simulator_Protocol.json). The shortcut checks them before running. Reusing the same starts/checkpoints gives a matched architecture comparison. Do not tune against these outcomes and continue calling them unseen final results.

Completed episodes are cached as they finish. Interrupting and rerunning the same cell resumes the evaluation; an unfinished episode is rerun. Results are placed in an automatically fingerprinted subfolder of `src/pusht_keypoints_run/repaired_policies/cv_simulator_evaluation`.

| Output | Interpretation |
|---|---|
| `episodes.csv` | One row per completed checkpoint/start pair |
| `per_checkpoint_summary.csv` | Average the 50 starts for each of 45 checkpoints |
| `fold_means_by_seed.csv` | Average five fold results within each model/training seed: nine rows |
| `model_summary.csv` | Mean and sample standard deviation across each model's three seed averages |

Coverage and success rates are fractions; 0.46 means 46%. The standard deviation describes variation between training-seed averages, not a confidence interval or 750 independent trained models. Training sets overlap across folds, and starts are deliberately shared between checkpoints.

The shortcut's dependency/checkpoint selection and seed-level aggregation were tested, with short live rollouts using real MLP/LSTM/Transformer CV checkpoints on development seed 20000. The full 2,250-episode evaluation is not started by installing the shortcut.
