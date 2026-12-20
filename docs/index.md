# XAI dMRI Protocol Optimization

<div class="hero-logos">
  <img src="assets/micmap_logo.png" alt="Microstructure Mapping Lab logo" class="lab-logo">
</div>

**XAI-dMRI-protocol-optimization** (`xai_dmri_opt`) provides a fast, reproducible framework for optimizing multi-shell, multi-diffusion-time gray matter diffusion MRI acquisition protocols using two complementary strategies:

- **SHAP-RFE optimization (data-driven)**: trains multi-output XGBoost regressors on noisy synthetic dMRI signals and iteratively prunes the least informative $(b, \Delta)$ shell using TreeSHAP importances.
- **FIM optimization (theory-driven)**: ranks shells by greedy backward elimination maximizing the determinant of the expected Fisher Information Matrix (D-optimality).

Built on [`graymatter_swissknife >= 2.1.0`](https://quentinuhl.github.io/graymatter_swissknife/), v2.0.0 supports **NEXI**, finite-pulse **SMEX**, **NEXI-Dot**, **SANDI**, and **SANDIX**, with built-in **Connectome 2.0** and **Siemens 3T Prisma** presets.

!!! highlight "What's new in v2.0.0"
    - **Installable Python package & `xai-dmri` CLI**: modular `xai_dmri_opt` API with JSON/CSV protocol import, built-in `connectome2` and `prisma` presets, and headless PNG/JSON exports.
    - **Powered by `graymatter_swissknife >= 2.1.0`**: batched Numba/NumPy signal simulation (100x+ faster than v1.0.0 `joblib` loops), O(1)-RAM chunked FIM accumulation, and support for `Nexi`, `Smex`, `NexiDot`, `Sandi`, and `Sandix`.
    - **Critical scientific bug fixes**: fixes the v1.0.0 FIM double-subtraction of $\delta/3$, fixes the MAE-instead-of-RMSE formula inside the SHAP-RFE loop, fixes hardcoded 15-shell FIM rank offsets, adds automatic CPU/CUDA device detection, and separates validation (SHAP ranking) from held-out test evaluation.
    - **Paper reproducibility preserved**: the exact code used in Uhl et al. (*Imaging Neuroscience*, 2026; [10.1162/IMAG.a.1380](https://doi.org/10.1162/IMAG.a.1380)) is preserved at git tag **`v1.0.0`** and in `legacy/`.

## Connectome 2.0 Protocol Reduction (15 to 8 shells)

From an initial 15-shell $(b, \Delta)$ Connectome 2.0 protocol, SHAP-RFE derives an 8-shell subset that cuts scan time by nearly **50%** while preserving estimation accuracy, cortical contrast, and test-retest reliability across all NEXI parameters ($t_{\text{ex}}$, $D_i$, $D_e$, $f$).

<div class="protocol-grid">
  <figure class="protocol-card">
    <img src="assets/C2_complex_xgb_optimization.png" alt="SHAP-RFE Connectome 2.0 protocol ranking">
    <figcaption><strong>XAI / SHAP-RFE</strong> (data-driven): green circles indicate the top 8 retained shells ranked by SHAP importance.</figcaption>
  </figure>
  <figure class="protocol-card">
    <img src="assets/C2_complex_fim_optimization.png" alt="FIM D-optimality Connectome 2.0 protocol ranking">
    <figcaption><strong>FIM / D-optimality</strong> (theory-driven): orange circles indicate the top 8 retained shells ranked by Fisher Information determinant.</figcaption>
  </figure>
</div>

## Installation

Requires **Python ≥ 3.11**.

=== "Recommended (with Numba JIT)"
    ```bash
    pip install "xai-dmri-protocol-optimization[fast]"
    ```
    Installs `numba` to unlock maximum throughput on `graymatter_swissknife` batched forward solvers (`Nexi`, `Smex`, `Sandi`, `Sandix`).

=== "Standard"
    ```bash
    pip install xai-dmri-protocol-optimization
    ```

=== "From source (with uv)"
    ```bash
    git clone https://github.com/QuentinUhl/XAI-dMRI-protocol-optimization.git
    cd XAI-dMRI-protocol-optimization
    uv sync --all-extras
    ```

## Quickstart

=== "Python"
    ```python
    from xai_dmri_opt import (
        FIMOptimizationConfig,
        XAIOptimizationConfig,
        connectome2_protocol,
        optimize_protocol_fim,
        optimize_protocol_xai,
        plot_protocol_ranking,
    )

    protocol = connectome2_protocol()

    # 1. Data-driven SHAP-RFE optimization (works for Nexi, Smex, Sandi, Sandix)
    xai_res = optimize_protocol_xai(
        protocol,
        model_name="Smex",
        config=XAIOptimizationConfig(num_samples=100_000, noise_model="gaussian", seed=12),
    )
    reduced_xai = xai_res.top_k_protocol(8)
    plot_protocol_ranking(xai_res, n_keep=8, save_path="results/c2_smex_xai.png")

    # 2. Theory-driven FIM D-optimality optimization
    fim_res = optimize_protocol_fim(
        protocol,
        model_name="Smex",
        config=FIMOptimizationConfig(num_samples=100_000, seed=301),
    )
    reduced_fim = fim_res.top_k_protocol(8)
    ```

=== "CLI"
    ```bash
    # List built-in scanner presets
    xai-dmri presets

    # Run SHAP-RFE optimization on Connectome 2.0 with finite-pulse SMEX
    xai-dmri xai --preset connectome2 --model Smex --num-samples 100000 --n-keep 8 --output-dir results/xai

    # Run FIM D-optimality optimization on Siemens 3T Prisma
    xai-dmri fim --preset prisma --model Nexi --num-samples 100000 --n-keep 8 --output-dir results/fim
    ```

## Citation

If you use this package in your research, please cite:

> Quentin Uhl, Tommaso Pavan, Julianna Gerold, Kwok-Shing Chan, Yohan Jun, Shohei Fujita, Aneri Bhatt, Yixin Ma, Qiaochu Wang, Hong-Hsi Lee, Susie Y. Huang, Berkin Bilgic\*, and Ileana Jelescu\*,
> **Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner**,
> *Imaging Neuroscience* (2026), DOI: [10.1162/IMAG.a.1380](https://doi.org/10.1162/IMAG.a.1380) (preprint: [arXiv:2509.09513](https://arxiv.org/abs/2509.09513)).

> Quentin Uhl, Tommaso Pavan, Julianna Gerold, Kwok-Shing Chan, Yohan Jun, Shohei Fujita, Aneri Bhatt, Yixin Ma, Qiaochu Wang, Hong-Hsi Lee, Susie Y. Huang, Berkin Bilgic, and Ileana Jelescu,
> **Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner** (OpenNeuro Dataset `ds008771`),
> OpenNeuro (2026), DOI: [10.18112/openneuro.ds008771.v1.0.5](https://doi.org/10.18112/openneuro.ds008771.v1.0.5).

> Quentin Uhl, Tommaso Pavan, Thorsten Feiweier, Gian Franco Piredda, and Ileana Jelescu,
> **Human gray matter microstructure mapped using neurite exchange imaging (NEXI) on a clinical scanner**,
> [Imaging Neuroscience (2025)](https://direct.mit.edu/imag/article/doi/10.1162/IMAG.a.32/130941/Human-gray-matter-microstructure-mapped-using).
