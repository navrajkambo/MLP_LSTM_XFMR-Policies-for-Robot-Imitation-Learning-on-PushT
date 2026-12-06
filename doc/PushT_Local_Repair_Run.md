# Local repair workflow: completed run

The local repair shortcut completed all 34 selected cells on the RTX 4060 Laptop GPU. The original MLP/LSTM/Transformer training and 45-run CV sweep were not rerun.

## Execution fixes

The dataset loader now uses the complete cached snapshot of the pinned commit before making network requests. It verifies parquet row totals against dataset metadata, and the existing episode/schema checks still run. This avoids an unnecessary online metadata lookup when all data are already present. Imports execute before model definitions and decorators.

## Model and checkpoint

The run reused the matching completed LSTM GMM experiment `c697a9f8ab7d0fe5`; it did not retrain from scratch. Training had completed 83 epochs, selecting epoch 73 with validation NLL per coordinate -0.774139. Negative continuous-density NLL values are possible; this is not the original MSE metric.

Configuration: K=4, H=8, four mixture components, relative block observations and pusher-relative actions, 3-unit training pusher jitter, fold 0, training seed 42. The simulator executes one action before replanning.

## Development results

| Metric | Value |
|---|---:|
| Strict successes | 3 / 10 |
| Mean peak coverage | 67.12% |
| Mean final coverage | 64.57% |
| Stalled endings | 2 / 10 |

Seeds 20000..20009 are development starts, not an unseen final evaluation. Success requires raw coverage greater than 95%; continuous coverage and normalized reward are reported separately. The aggregate reused the matching cached ten-start evaluation. Two starts were then freshly simulated; their peak coverages reproduced the cached values within 1e-6.

| Start | Strict success | Peak coverage | Steps |
|---|---|---:|---:|
| 20000 | False | 91.80% | 300 |
| 20001 | False | 94.00% | 300 |
| 20002 | True | 98.91% | 264 |
| 20003 | True | 95.65% | 209 |
| 20004 | True | 95.37% | 96 |
| 20005 | False | 92.32% | 300 |
| 20006 | False | 3.79% | 300 |
| 20007 | False | 4.62% | 300 |
| 20008 | False | 94.72% | 300 |
| 20009 | False | 0.00% | 300 |

The three successful starts were 20002, 20003 and 20004. This is promising partial progress, not evidence of reliable completion across seeds or architectures. The next evaluation should use a frozen new seed set and matching controls; do not choose checkpoints using those final outcomes.

## Saved outputs

- [Historical executed notebook record (ZIP)](archive/legacy_runs.zip)
- [Historical execution log, including live checks (ZIP)](archive/legacy_runs.zip)
- [Episode scores](baselines/gmm_development_10_episodes.csv)
- [Checkpoint summary](baselines/gmm_development_10_summary.csv)
- [Live verification](baselines/gmm_development_live_verification.json)
- [Training history](../src/pusht_keypoints_run/repair_training/c697a9f8ab7d0fe5/history.csv)

The executed notebook is a record of selected cells; use the original notebook and its local shortcut for future runs. Runner overrides enable repair training and select the repair checkpoint, development starts and one action per replan, even though the saved SIM settings cell displays its defaults.

## Fresh simulator examples

GIFs were recorded at two frames per second from the fresh checks, using Pillow because optional MP4 packages are absent. Neither selected example is a success; both approach the target. They were chosen before examining outcomes.

![Start 20000, peak coverage 91.80%](assets/pusht_development_20000.gif)

![Start 20001, peak coverage 94.00%](assets/pusht_development_20001.gif)

Historical execution/cache files are now in the [verified archive](archive/README.md). CSVs and GIFs remain directly available through the links above.
