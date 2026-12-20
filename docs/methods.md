# Methods & Microstructure Models

## Overview of the Two Optimization Strategies

Both pipelines take an initial candidate multi-shell, multi-diffusion-time PGSE protocol $\mathcal{P} = \{(b_k, \Delta_k, \delta_k, N_{\text{dir},k})\}_{k=1}^{K}$ and rank its $K$ shells from most informative (`rank = 1`) to least informative (`rank = K`) via greedy backward elimination.

### 1. XAI / SHAP-RFE (Data-Driven)

1. **Synthetic dataset generation**: draw $N$ ground-truth microstructure parameter vectors $\theta^{(n)}$ uniformly inside physiologically focused gray-matter bounds (enforcing $D_i \ge D_e$), compute exact powder-averaged signals $S(\theta^{(n)}, \mathcal{P})$ via `graymatter_swissknife >= 2.1.0`, and corrupt each shell according to the chosen noise model (`"gaussian"` complex-valued averaging with $\sigma / \sqrt{N_{\text{dir},k}}$, `"rician"` magnitude-valued averaging over $N_{\text{dir},k}$ directions, or `"none"`).
2. **Train / Validation / Test split**: split the noisy dataset into training (80%), validation (10%), and held-out test (10%) splits.
3. **Iterative SHAP-guided pruning**: at each step with $m$ remaining shells:
   - Train a multi-output `XGBRegressor(tree_method="hist", multi_strategy="one_output_per_tree")` predicting normalized parameters $\tilde{\theta} \in [0, 1]^P$.
   - Evaluate unbiased overall normalized RMSE and per-parameter physical RMSE on the held-out test set.
   - Compute exact `shap.TreeExplainer` attributions on the validation split (optionally subsampled with `shap_samples`), aggregate mean $|\text{SHAP}|$ across samples and parameters (with optional `parameter_weights`), and drop the shell with the smallest mean $|\text{SHAP}|$.

### 2. FIM / D-Optimality (Theory-Driven)

Under independent zero-mean Gaussian shell noise with standard deviation $\sigma_{n,k} = \sigma_n / \sqrt{N_{\text{dir},k}}$, the expected Fisher Information Matrix decomposes additively across shells:

$$
\mathrm{FIM}(\mathcal{S}) = \sum_{k \in \mathcal{S}} \mathrm{FIM}_k, \qquad
\mathrm{FIM}_k = \frac{1}{N} \sum_{n=1}^{N} \frac{1}{\sigma_{n,k}^2} J_{n,k}^{\top} J_{n,k},
$$

where $J_{n,k} = \left.\frac{\partial S_k(\theta)}{\partial \theta}\right|_{\theta^{(n)}} \in \mathbb{R}^{1 \times P}$ is the exact analytical Jacobian from `graymatter_swissknife`.

Because each shell matrix $\mathrm{FIM}_k \in \mathbb{R}^{P \times P}$ is accumulated in chunks, peak memory stays $O(K P^2)$ regardless of $N$ (even for $N = 10^6$ samples). At each backward elimination step, the shell whose removal leaves the largest $\det \mathrm{FIM}(\mathcal{S} \setminus \{k\})$ (D-optimality) is dropped.

!!! note "Scale invariance of D-optimality"
    Rescaling parameters by a diagonal matrix $D$ transforms the FIM as $\tilde{F} = D F D$, so $\det(\tilde{F}) = (\det D)^2 \det(F)$. Because $(\det D)^2 > 0$ is constant across candidate subsets, D-optimal shell rankings are **strictly invariant** to parameter units or `[0, 1]` normalization.

## Supported Microstructure Models

Thanks to `graymatter_swissknife >= 2.1.0`, every model with batched signal evaluation and analytical Jacobians works out of the box:

| Model name | Physics | Parameters | Default gray-matter prior bounds |
| :--- | :--- | :--- | :--- |
| `Nexi` | Narrow-pulse exchange | `t_ex`, `Di`, `De`, `f` | `[1, 70]` ms, `[1.7, 3.5]`, `[0.5, 1.5]` $\mu\text{m}^2$/ms, `[0.15, 0.8]` |
| `Smex` | Finite-pulse exchange ($\delta > 0$, exact `CF4:2` + Fréchet Jacobian) | `t_ex`, `Di`, `De`, `f` | Same as `Nexi` |
| `NexiDot` | Narrow-pulse exchange + dot compartment | `t_ex`, `Di`, `De`, `f`, `f_dot` | `Nexi` + `f_dot` $\in [0, 0.2]$ |
| `Sandi` | Soma + neurite (no exchange) | `Di`, `De`, `f`, `rs`, `fs` | `[1.7, 3.5]`, `[0.5, 1.5]`, `[0.15, 0.85]`, `[3, 20]` $\mu$m, `[0.05, 0.45]` |
| `Sandix` | Soma + finite-pulse exchange | `t_ex`, `Di`, `De`, `f`, `rs`, `fs` | `Sandi` + `t_ex` $\in [1, 70]$ ms |

Set `paper_narrow=False` (or `--wide-limits` in the CLI) to sample over the wider `classic_limits` of each `graymatter_swissknife` model.

## Noise Models & Empirical $\sigma$

- **`gaussian`**: analytic complex-valued powder averaging ($\sigma_{\text{eff}, k} = \sigma / \sqrt{N_{\text{dir},k}}$). Used for complex-valued Connectome 2.0 data and for FIM analysis.
- **`rician`**: magnitude-valued powder averaging over $N_{\text{dir},k}$ independent Rician-corrupted directions per shell, computed in low-memory chunks. Recommended for clinical magnitude-reconstructed protocols (e.g. Siemens Prisma).
- **`none`**: noiseless signals (useful for sanity checks and upper-bound identifiability).

When `sigma=None`, `xai_dmri_opt` loads the bundled empirical Connectome 2.0 complex-valued noise distribution (`C2_complex_all_sigma.npz`, clipped to the 2.5th to 97.5th percentiles). For other scanners or sequences, pass your own `.npz`/`.npy`/`.csv` noise distribution or a scalar `sigma` (e.g. `sigma=0.02` for $\text{SNR} = 50$ at $b = 0$).
