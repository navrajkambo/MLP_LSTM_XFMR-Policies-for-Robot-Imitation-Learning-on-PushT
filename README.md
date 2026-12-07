# MLP_LSTM_XFMR-Policies-for-Robot-Imitation-Learning-on-PushT
We propose to study how the choice of neural network changes the quality of a robot policy learned from human demonstrations (imitation learning). Using the public PushT dataset (a pusher moves a T-shaped block onto a target), we will train three policies that map recent observations to actions: MLP, LSTM RNN, and a small Transformer. UBC EECE 568


## Running the policies

Open `src/PushT_Imitation_Learning.ipynb`. Locally, run the cell under **Train repaired MLP, LSTM and Transformer - one cell**; it sets up CUDA and runs the shared pipeline. Edit and save the shared training settings first if needed. Colab users run Setup A and then the notebook sections in order.

All three policies use relative coordinates, eight-action predictions, a four-component Gaussian-mixture head and training-only pusher jitter. Cross-validation is optional through `RUN_CROSS_VALIDATION` in shared settings. New outputs are fingerprinted under `src/pusht_keypoints_run/repaired_policies`.

See [the comparison and source references](doc/PushT_Original_vs_Repaired_LSTM.md), [historical baseline CSVs](doc/baselines/README.md), and [archive notes](doc/archive/README.md). The separate fixed-checkpoint evaluation shortcut reproduces the existing saved LSTM result without retraining.


## Main research experiment: observation history

Use the notebook's **Train history experiment - reuse completed k=4** shortcut, then **Evaluate history experiment - matched simulator starts**. The primary baseline is MLP k=1; the default comparison includes all three architectures at k=1 and k=4, holding the repaired pipeline and H=8 fixed. Compatible completed k=4 runs are reused. k=8 is an optional extension in HISTORY settings.

See [the history-study guide](doc/PushT_History_Study.md) for controls, matched evaluation and paired difference tables. This workflow trains only missing conditions; the full new training/evaluation has not been run as part of implementation.
