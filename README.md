# XAI-dMRI-protocol-optimization

[![PyPI - Version](https://img.shields.io/pypi/v/xai-dmri-protocol-optimization.svg)](https://pypi.org/project/xai-dmri-protocol-optimization)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/xai-dmri-protocol-optimization)](https://pypi.org/project/xai-dmri-protocol-optimization)
[![Paper](https://img.shields.io/badge/Imaging%20Neuroscience-10.1162%2FIMAG.a.1380-4b5e8a.svg)](https://doi.org/10.1162/IMAG.a.1380)
[![OpenNeuro](https://img.shields.io/badge/OpenNeuro-ds008771-e08b26.svg)](https://doi.org/10.18112/openneuro.ds008771.v1.0.5)
[![License](https://img.shields.io/github/license/QuentinUhl/XAI-dMRI-protocol-optimization)](https://github.com/QuentinUhl/XAI-dMRI-protocol-optimization/blob/main/LICENSE)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/xai-dmri-protocol-optimization.svg)](https://pypi.org/project/xai-dmri-protocol-optimization)
[![CI](https://github.com/QuentinUhl/XAI-dMRI-protocol-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/QuentinUhl/XAI-dMRI-protocol-optimization/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-4b5e8a.svg)](https://quentinuhl.github.io/XAI-dMRI-protocol-optimization/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

-----

This repository implements **Explainable AI (SHAP-RFE)** and **Fisher Information Matrix (FIM)** optimization for accelerating gray matter diffusion MRI microstructure protocols, accompanying the paper:

> **"Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner"**
> Quentin Uhl, Tommaso Pavan, Julianna Gerold, Kwok-Shing Chan, Yohan Jun, Shohei Fujita, Aneri Bhatt, Yixin Ma, Qiaochu Wang, Hong-Hsi Lee, Susie Y. Huang, Berkin Bilgic\*, Ileana Jelescu\*
> _\*Joint last authorship_
>
> *Imaging Neuroscience* (2026) | DOI: [10.1162/IMAG.a.1380](https://doi.org/10.1162/IMAG.a.1380) | Preprint: [arXiv:2509.09513](https://arxiv.org/abs/2509.09513) | Dataset: [OpenNeuro ds008771](https://doi.org/10.18112/openneuro.ds008771.v1.0.5)

> [!IMPORTANT]
> 🔥 **What's new in v2.0.0: Installable package, `graymatter_swissknife >= 2.1.0` fast multi-model solvers & scientific bug fixes**
>
> - **Modular Python API (`xai_dmri_opt`) & `xai-dmri` CLI**: built-in `connectome2` and `prisma` presets, CSV/JSON custom protocol loading, automatic CPU/CUDA device detection, deterministic seeding, and clean train/val/test separation.
> - **Fast multi-model support via `graymatter_swissknife >= 2.1.0`**: batched Numba/NumPy signal simulation (100x+ faster than v1.0.0 `joblib` loops) and O(1)-RAM chunked FIM accumulation across **`Nexi`**, finite-pulse **`Smex`**, **`NexiDot`**, **`Sandi`**, and **`Sandix`**.
> - **Scientific bug fixes vs. v1.0.0**: fixes FIM double-subtraction of $\delta / 3$, fixes the MAE-instead-of-RMSE formula in the SHAP-RFE tracking loop, and fixes hardcoded 15-shell FIM rank offsets.
> - **Exact paper reproducibility (post-publication v2.0.0 update)**: v2.0.0 was developed after publication of Uhl et al. (2026) and reproduces the exact same Connectome 2.0 8-shell reduced protocols (15/15 identical FIM ranks and 8/8 identical XAI top-8 shells). The original publication scripts remain frozen at git tag **`v1.0.0`** and archived under [`legacy/`](legacy/README.md).

> [!TIP]
> 🔥 **Runs on a personal PC (no GPU cluster required!)**: with batched `graymatter_swissknife` Numba kernels, chunked FIM accumulation, and `device="auto"` CPU fallback, optimizing a protocol for `Nexi` or finite-pulse `Smex` now runs smoothly on a standard workstation or laptop.

---

## Overview

We provide two complementary strategies for pruning redundant $(b, \Delta)$ shells while preserving microstructure parameter accuracy:

- **SHAP-RFE optimization (data-driven)**: trains multi-output XGBoost regressors on noisy synthetic signals (Gaussian or Rician noise) and iteratively removes the shell with the lowest mean $|\text{SHAP}|$ importance.
- **FIM optimization (theory-driven)**: ranks shells by greedy backward elimination maximizing the determinant of the expected Fisher Information Matrix (D-optimality).

From an initial 15-shell $(b, \Delta)$ Connectome 2.0 protocol, SHAP-RFE derives an optimal 8-shell subset that cuts scan time by nearly **50%** while retaining estimation accuracy, cortical contrast, and test-retest reliability across all NEXI parameters ($t_{\text{ex}}$, $D_i$, $D_e$, $f$).

| XAI / SHAP-RFE (data-driven) | FIM / D-optimality (theory-driven) |
| :---: | :---: |
| `xai_dmri_opt.optimize_protocol_xai` | `xai_dmri_opt.optimize_protocol_fim` |
| ![SHAP](https://raw.githubusercontent.com/QuentinUhl/XAI-dMRI-protocol-optimization/main/docs/assets/C2_complex_xgb_optimization.png) | ![FIM](https://raw.githubusercontent.com/QuentinUhl/XAI-dMRI-protocol-optimization/main/docs/assets/C2_complex_fim_optimization.png) |

---

## Installation

Requires **Python ≥ 3.11**.

```console
pip install "xai-dmri-protocol-optimization[fast]"  # recommended (Numba JIT)
pip install "xai-dmri-protocol-optimization[all]"   # Numba JIT + ipywidgets notebook slider
```

Or from source with `uv`:

```console
git clone https://github.com/QuentinUhl/XAI-dMRI-protocol-optimization.git
cd XAI-dMRI-protocol-optimization
uv sync --extra fast
```

---

## Quickstart

### Python API

```python
from xai_dmri_opt import (
    FIMOptimizationConfig,
    XAIOptimizationConfig,
    connectome2_protocol,
    optimize_protocol_fim,
    optimize_protocol_xai,
    plot_optimization_curve,
    plot_protocol_ranking,
)

protocol = connectome2_protocol()  # or prisma_protocol() / Protocol.from_csv(...)

# Data-driven SHAP-RFE (supports Nexi, Smex, NexiDot, Sandi, Sandix)
xai_res = optimize_protocol_xai(
    protocol,
    model_name="Smex",
    config=XAIOptimizationConfig(num_samples=100_000, noise_model="gaussian", seed=12),
)
reduced_xai = xai_res.top_k_protocol(8)
plot_protocol_ranking(xai_res, n_keep=8, save_path="results/c2_smex_xai.png")
plot_optimization_curve(xai_res, save_path="results/c2_smex_xai_rmse.png")

# Theory-driven FIM D-optimality
fim_res = optimize_protocol_fim(
    protocol,
    model_name="Smex",
    config=FIMOptimizationConfig(num_samples=100_000, seed=301),
)
reduced_fim = fim_res.top_k_protocol(8)
```

### Command-Line Interface (`xai-dmri`)

```console
# Inspect built-in scanner presets (connectome2, prisma)
xai-dmri presets

# Run SHAP-RFE optimization on Connectome 2.0 with finite-pulse SMEX
xai-dmri xai --preset connectome2 --model Smex --num-samples 100000 --n-keep 8 --output-dir results/xai

# Run FIM D-optimality optimization on Siemens 3T Prisma
xai-dmri fim --preset prisma --model Nexi --num-samples 100000 --n-keep 8 --output-dir results/fim
```

Full documentation and API reference: **[quentinuhl.github.io/XAI-dMRI-protocol-optimization](https://quentinuhl.github.io/XAI-dMRI-protocol-optimization/)**.

---

## Repository structure

```text
XAI-dMRI-protocol-optimization/
├── src/xai_dmri_opt/
│   ├── protocols.py              # Protocol dataclass, Connectome 2.0 & Prisma presets, CSV/JSON I/O
│   ├── simulation.py             # Batched graymatter_swissknife simulation, Gaussian/Rician noise, sigma loader
│   ├── xai.py                    # XGBoost + SHAP-RFE optimization pipeline
│   ├── fim.py                    # Chunked O(1)-RAM FIM D-optimality optimization & elbow detection
│   ├── plotting.py               # Publication-ready (b, Delta) bubble plots, curves & optional notebook slider
│   ├── cli.py                    # `xai-dmri` command-line interface
│   └── data/
│       └── C2_complex_all_sigma.npz  # Empirical Connectome 2.0 noise-level distribution
├── tests/                        # Unit, regression, E2E & CLI pytest suite
├── docs/                         # MkDocs Material documentation site
├── legacy/                       # Archived v1.0.0 scripts from Uhl et al. (Imaging Neuroscience, 2026)
├── pyproject.toml                # Hatchling/uv package configuration, Ruff & mypy settings
└── LICENSE                       # Apache-2.0 License
```

---

## Citation

If you use this package in your research, please cite:

### Explainable AI protocol optimization (this repository)
Quentin Uhl, Tommaso Pavan, Julianna Gerold, Kwok-Shing Chan, Yohan Jun, Shohei Fujita, Aneri Bhatt, Yixin Ma, Qiaochu Wang, Hong-Hsi Lee, Susie Y. Huang, Berkin Bilgic\*, and Ileana Jelescu\*, [Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner](https://doi.org/10.1162/IMAG.a.1380), *Imaging Neuroscience*, 2026 (preprint: [arXiv:2509.09513](https://arxiv.org/abs/2509.09513)).

### Associated Connectome 2.0 dataset (OpenNeuro `ds008771`)
Quentin Uhl, Tommaso Pavan, Julianna Gerold, Kwok-Shing Chan, Yohan Jun, Shohei Fujita, Aneri Bhatt, Yixin Ma, Qiaochu Wang, Hong-Hsi Lee, Susie Y. Huang, Berkin Bilgic, and Ileana Jelescu, [Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner](https://openneuro.org/datasets/ds008771), OpenNeuro Dataset `ds008771` (v1.0.5), 2026, DOI: [10.18112/openneuro.ds008771.v1.0.5](https://doi.org/10.18112/openneuro.ds008771.v1.0.5).

### Microstructure modeling backbone (`graymatter_swissknife`)
Quentin Uhl, Tommaso Pavan, Thorsten Feiweier, Gian Franco Piredda, and Ileana Jelescu, [Human gray matter microstructure mapped using neurite exchange imaging (NEXI) on a clinical scanner](https://direct.mit.edu/imag/article/doi/10.1162/IMAG.a.32/130941/Human-gray-matter-microstructure-mapped-using), Imaging Neuroscience, 2025.

## License

This repository is distributed under the terms of the [Apache License 2.0](https://spdx.org/licenses/Apache-2.0.html).
