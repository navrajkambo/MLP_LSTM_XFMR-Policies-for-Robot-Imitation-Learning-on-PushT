# Repaired policies: equations, loss and block diagram

This describes `ChunkGMMPolicy` and the shared data pipeline in `src/PushT_Imitation_Learning.ipynb`. All three models are conditional Gaussian-mixture policies trained by behavioral cloning. They differ in their history encoder; the coordinate representation, distributional head, training loss and action decoder are shared.

## 1. Input and target coordinates

Let $p_t\in\mathbb{R}^2$ be the pusher position and $b_t\in\mathbb{R}^{16}$ the eight ordered block landmarks. Broadcast the pusher position over those landmarks:

$$
r_t=\begin{bmatrix}p_t\\b_t-(\mathbf{1}_8\otimes p_t)\end{bmatrix}\in\mathbb{R}^{18},
\qquad x_t=(r_t-\mu_o)\oslash s_o.
$$

$\mu_o$ and $s_o$ are feature means and standard deviations fitted on the training episodes only. The first two features retain the absolute pusher position. Four observations form the history:

$$X_t=[x_{t-3},x_{t-2},x_{t-1},x_t]\in\mathbb{R}^{4\times18}.$$

At the beginning of an episode, repeat its first observation for unavailable history entries. For recorded absolute expert action $a_{t+j}\in\mathbb{R}^2$, the normalized target is

$$y_{t,j}=(a_{t+j}-p_t)\oslash s_a,\qquad j=0,\ldots,7.$$

$s_a$ is the coordinate-wise standard deviation of absolute expert actions in training episodes. No action-mean subtraction is used for these relative targets. **All eight offsets use the current pusher $p_t$ as their origin**, not each future pusher position. Targets beyond an episode's last recorded action are masked.

During training only, one $\delta\sim\mathcal{N}(0,3^2I_2)$ is added to the pusher position in every frame of a history window. Features are recomputed and target offsets use $p_t+\delta$. Block landmarks and absolute expert commands are unchanged. Validation, test and simulator observations are unperturbed.

## 2. Three alternative encoders

Write $h_t=f_\theta(X_t)$. The exact backbone configurations are:

| Encoder | Computation before the mixture head | Feature dimension |
|---|---|---:|
| MLP | Flatten $4\times18$ to 72; Linear 72→128, ReLU, Dropout 0.1; Linear 128→128, ReLU, Dropout 0.1 | 128 |
| LSTM | Two LSTM layers, input dimension 18, hidden size 64; dropout 0.1 between layers; take the final time step of the second layer and apply Dropout 0.1 | 64 |
| Transformer | Linear 18→64 plus learned positions; two causal encoder layers, four attention heads, feedforward width 128, ReLU and dropout 0.1; take the final token | 64 |

For the MLP, with $D$ denoting dropout and $\rho$ ReLU:

$$h_t^{\mathrm{MLP}}=D\!\left(\rho\!\left(W_2D\!\left(\rho(W_1\operatorname{vec}(X_t)+c_1)\right)+c_2\right)\right).$$

For the LSTM:

$$h_t^{\mathrm{LSTM}}=D\!\left(\operatorname{LSTM}_{2\text{ layers},64}(X_t)_{\mathrm{last}}\right).$$

Hidden/cell state starts from zero for each observation window; it is not carried between simulator calls. For the Transformer:

$$z_j=W_ex_j+c_e+e_j,\qquad
h_t^{\mathrm{TF}}=\operatorname{CausalEncoder}_{2\text{ layers},4\text{ heads}}([z_{t-3},\ldots,z_t])_{\mathrm{last}}.$$

$e_j$ is a learned window-position embedding. The causal mask prevents a token from attending to later tokens within the observed window.

## 3. Shared Gaussian-mixture head

With $M=4$ components and $H=8$ actions per component, one linear layer produces

$$u_t=W_gh_t+c_g\in\mathbb{R}^{M(1+4H)}=\mathbb{R}^{132}.$$

The output partitions into **4 logits**, **64 means**, and **64 raw scale values**. The latter two arrays reshape to $4\times8\times2$:

$$\pi_m=\operatorname{softmax}(\alpha)_m,\qquad
\sigma_{mjd}=\min\!\left(2,\;0.02+\operatorname{softplus}(s_{mjd})\right).$$

Here $s$ denotes raw head outputs, distinct from normalization standard deviations. Means $\mu_{mjd}$ are unconstrained. The conditional density over a complete normalized action chunk $Y$ is

$$
p_\theta(Y\mid X)=\sum_{m=1}^{4}\pi_m(X)
\prod_{j=0}^{7}\prod_{d=1}^{2}
\mathcal{N}\!\left(y_{jd};\mu_{mjd}(X),\sigma_{mjd}^2(X)\right).
$$

Each component describes a whole chunk. Coordinates are conditionally independent within a component; the shared mixture component couples the choice across the chunk. This is not eight independently selected mixtures.

## 4. Exact masked training loss

For batch item $i$, let $v_{ij}$ equal one for a recorded target action and zero for padding. Define the masked component log-density

$$
\ell_{im}=\log\pi_{im}+\sum_{j=0}^{7}v_{ij}\sum_{d=1}^{2}
\log\mathcal{N}\!\left(y_{ijd};\mu_{imjd},\sigma_{imjd}^{2}\right).
$$

The notebook minimizes **negative log likelihood per valid action coordinate**:

$$
\boxed{\mathcal{L}_{\mathrm{NLL}}=
-\frac{\displaystyle\sum_i\operatorname{logsumexp}_{m=1}^{4}(\ell_{im})}
{\displaystyle2\sum_i\sum_{j=0}^{7}v_{ij}}.}
$$

For clarity, each Gaussian term is

$$\log\mathcal{N}(y;\mu,\sigma^2)=-\tfrac12\log(2\pi)-\log\sigma-\frac{(y-\mu)^2}{2\sigma^2}.$$

The denominator matches `masked_loss_parts`: valid future steps times two coordinates. Padding contributes neither target log-density nor denominator. Training and validation logs show this data loss; lower is better, and values may be negative because continuous densities may exceed one. Adam uses learning rate $10^{-3}$ and `weight_decay=1e-4`; gradients are clipped to norm 1. Validation NLL selects the saved checkpoint, with patience 10 and at most 100 epochs.

The separate test MSE uses the selected component's mean, not the whole probability distribution:

$$\operatorname{MSE}_{\mathrm{raw}}=
\frac{\sum_{i,j}v_{ij}\|s_a\odot(\hat y_{ij}-y_{ij})\|_2^2}{2\sum_{i,j}v_{ij}}.$$

Thus NLL, point-action MSE and simulator success are distinct measurements.

## 5. Simulator action selection

The notebook deterministically selects the highest-weight component:

$$m^*=\arg\max_m\pi_m,\qquad
\hat a_{t+j}=p_t+s_a\odot\mu_{m^*,j},\quad j=0,\ldots,7.$$

Only $\hat a_t$ is clipped to simulator bounds and executed by the default protocol. The environment advances once, a new observation arrives, and the policy predicts another chunk. It does not average the four component means or sample a random action. Component selection can change on the next replan.

## 6. Block diagram

The three encoder branches below are alternatives: a particular trained policy uses one branch.

```mermaid
flowchart TD
    O["Pusher position and 8 block landmarks"] --> P["Relative coordinates and normalization"]
    P --> X["Four-frame history: 4 × 18"]
    X --> M["MLP: 72 → 128 → 128"]
    X --> L["LSTM: 2 layers, hidden size 64"]
    X --> T["Transformer: 2 layers, 4 heads, width 64"]
    M --> G["Shared GMM head: 132 raw outputs"]
    L --> G
    T --> G
    G --> Q["4 weights and four 8-action Gaussian components"]
    Q --> C["Select highest-weight component mean"]
    C --> A["Convert first offset to absolute target; clip"]
    A --> E["Execute one simulator step"]
    E --> O
```

Training uses every valid future expert target rather than executing the chosen actions:

```mermaid
flowchart TD
    H["Observation history; training-only jitter"] --> F["Chosen encoder and shared GMM head"]
    F --> N["Masked mixture negative log likelihood"]
    Y["Recorded expert action chunk"] --> R["Offsets from current pusher; normalize"]
    R --> N
    V["Valid-target mask"] --> N
    N --> B["Backpropagation and Adam update"]
    B --> F
```

The deterministic backbone-only heads retained inside the notebook's class definitions are bypassed by `ChunkGMMPolicy` during current training; the 132-output mixture head is the actual trained output layer. Legacy checkpoint loading remains separate from this repaired training configuration.

See [the comparison and primary-source references](PushT_Original_vs_Repaired_LSTM.md#sources-and-citation-guidance) for research context and BibTeX. The specific coordinate transform, four-component count, jitter magnitude and component-selection rule are project choices.

The four-frame dimensions above describe the existing k=4 policies. The [history study](PushT_History_Study.md) varies k while retaining H=8, the mixture head and the remaining training settings.
