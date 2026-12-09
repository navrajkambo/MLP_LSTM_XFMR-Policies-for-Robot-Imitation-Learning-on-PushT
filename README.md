# MLP_LSTM_XFMR-Policies-for-Robot-Imitation-Learning-on-PushT
We study how the choice of neural network and the length of observation history change the quality of a robot policy learned from human demonstrations (imitation learning). Using the public PushT dataset (a pusher moves a T-shaped block onto a target), we train three policies that map recent observations to actions: MLP, LSTM and a small Transformer. UBC EECE 568.

- **Report:** [doc/report/main.pdf](doc/report/main.pdf) (source: [doc/report/main.tex](doc/report/main.tex))
- **Videos:** [doc/videos](doc/videos) (a success, a stall, and all twelve history settings from one start)
- **Results summary:** [doc/PushT_Final_Evaluation_Findings.md](doc/PushT_Final_Evaluation_Findings.md)

## Setup

Python 3.10 with a CUDA GPU was used for training (CPU works for the report scripts).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Download the dataset once at the revision used in the study. The scripts read it from the local Hugging Face cache (the notebook downloads it automatically if missing):

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('lerobot/pusht_keypoints', repo_type='dataset', revision='ace8c161a68bc025c21a5f29f85b86a9a2c5e64b')"
```

The repository tracks about 16,000 saved per-episode trajectories (about 3.4 GB). To clone without them, see [doc/Git_Long_Paths.md](doc/Git_Long_Paths.md) for long paths on Windows, or use a sparse checkout that excludes `src/pusht_keypoints_run/repaired_policies/**/episode_*.json`. The report scripts below read individual trajectories from git when they are not checked out.

## Reproducing the report

Run from the repository root. None of these steps trains a model or runs the simulator unless stated.

| Output | Command | Needs |
|---|---|---|
| Statistics (Table 2, offline table, CIs) | `python doc/report/compute_statistics.py` | saved CSVs only |
| Figure 3 (result curves) | `python doc/report/build_result_curves.py` | saved CSVs only |
| Videos in `doc/videos` | `python doc/report/build_videos.py` | saved trajectories (read from git if absent) |
| Figures 1, 4, 5 (simulator frames) | `python doc/report/build_simulation_figures.py` | gym-pusht and the dataset |
| PDF | compile `doc/report/main.tex` with pdfLaTeX + BibTeX (e.g. Overleaf), or `tectonic doc/report/main.tex` | LaTeX |

Training and simulator evaluation of all 270 checkpoints are run from the notebook, as described below.

## Running the policies

Open `src/PushT_Imitation_Learning.ipynb`. Locally, run the cell under **Train repaired MLP, LSTM and Transformer - one cell**; it sets up CUDA and runs the shared pipeline. Edit and save the shared training settings first if needed. Colab users run Setup A and then the notebook sections in order.

All three policies use relative coordinates, eight-action predictions, a four-component Gaussian-mixture head and training-only pusher jitter. Cross-validation is optional through `RUN_CROSS_VALIDATION` in shared settings. New outputs are fingerprinted under `src/pusht_keypoints_run/repaired_policies`.

See [the comparison and source references](doc/PushT_Original_vs_Repaired_LSTM.md), [historical baseline CSVs](doc/baselines/README.md), and [archive notes](doc/archive/README.md). The separate fixed-checkpoint evaluation shortcut reproduces the existing saved LSTM result without retraining.


## Main research experiment: observation history

Use the notebook's **Train history experiment - reuse completed k=4** shortcut, then **Evaluate history experiment - matched simulator starts**. The primary baseline is MLP k=1; the default comparison includes all three architectures at k=1 and k=4, holding the repaired pipeline and H=8 fixed. Compatible completed k=4 runs are reused. k=8 is an optional extension in HISTORY settings.

See [the history-study guide](doc/PushT_History_Study.md) for controls, matched evaluation and paired difference tables. The k=1/4 study is complete: 90 checkpoints and 4,500 matched simulator episodes.

## Remaining proposal experiments

The notebook now has **Preview remaining proposal experiments**, **Train remaining proposal ablations**, **Evaluate proposal ablations**, and **Analyze compounding error** shortcuts. They add k=2/8, controlled H=1 and dropout-off comparisons, and a held-out expert-replay versus autonomous-rollout diagnostic. Videos are rendered afterwards from the saved trajectories (see above). Compatible completed checkpoints and simulator results are reused.

The default controlled grid needs 180 new models and 9,000 new simulator episodes beyond the completed k=1/4 study. Compounding diagnostics can run independently now. See [the protocol and run order](doc/PushT_Remaining_Proposal_Experiments.md) and [verified preflight counts](doc/PushT_Remaining_Proposal_Preflight.json). The full controlled study is now complete: 270 checkpoints and 13,500 matched simulator evaluations. See [the final findings](doc/PushT_Final_Evaluation_Findings.md) and the editable report under `doc/report`.
