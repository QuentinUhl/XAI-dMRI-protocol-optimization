# Changelog & Migration

## v2.0.1

- Fixed scalar type narrowing in `Protocol` and `resolve_sigma_samples` for full `mypy` compatibility on Python 3.11 / NumPy `< 2.5`.
- Updated `README.md` with PyPI badges and `pip install` instructions.

## v2.0.0

!!! note "Post-publication release"
    v2.0.0 was developed **after publication** of Uhl et al. (*Imaging Neuroscience*, 2026; [10.1162/IMAG.a.1380](https://doi.org/10.1162/IMAG.a.1380)). Despite the bug fixes and refactoring below, running v2.0.0 on the Connectome 2.0 `Nexi` protocol ($N = 10^6$) reproduces the **exact same top-8 reduced protocol** for both **FIM** (15/15 identical ranks) and **XAI SHAP-RFE** (8/8 identical retained shells).

### Highlights

- **Modern Python package (`xai_dmri_opt`) & CLI (`xai-dmri`)**: refactored standalone scripts into a typed, tested, installable package with `pyproject.toml` (`hatchling`, `uv`, Python $\ge 3.11$), built-in `connectome2` and `prisma` presets, CSV/JSON protocol I/O, and CLI commands (`xai-dmri presets`, `xai-dmri xai`, `xai-dmri fim`).
- **Accelerated multi-model support via `graymatter_swissknife >= 2.1.0`**:
  - Replaced per-sample `joblib.Parallel` loops with fast batched `get_signal_batch` Numba/NumPy kernels.
  - Replaced full `(N, n_shells, n_params)` Jacobian arrays with chunked $O(1)$-RAM FIM accumulation.
  - Added out-of-the-box support for `Nexi`, finite-pulse `Smex`, `NexiDot`, `Sandi`, and `Sandix`.
- **Reproducibility & hardware portability**:
  - Automatic `device="auto"` detection (CUDA GPU when available, safe CPU fallback otherwise).
  - Full deterministic seeding (`np.random.default_rng` + `XGBRegressor(random_state=seed)`).
  - Clean train / validation / test separation (SHAP feature ranking on validation, unbiased RMSE reporting on held-out test).
  - Optional `parameter_weights` and `shap_samples` subsampling for fast iteration on personal PCs.

### Scientific Bug Fixes vs. v1.0.0

1. **FIM double-subtraction of $\delta / 3$**: v1.0.0 `fim_optimization.py` passed `td = big_delta - small_delta / 3` into `AcquisitionParameters(b, td, small_delta)`, subtracting `small_delta / 3` twice ($t_d = \Delta - \frac{2}{3}\delta$). Fixed by passing `big_delta` via `Protocol.to_acquisition_parameters()`.
2. **MAE computed instead of RMSE during SHAP-RFE**: v1.0.0 `xai_optimization.py` (lines 276 and 313) computed `np.sqrt(np.square(err)).mean(axis=0)` inside the RFE tracking loop. Fixed in `compute_rmse()` to `np.sqrt(np.mean(np.square(err), axis=0))`.
3. **Hardcoded 15-shell FIM rank offset**: v1.0.0 `fim_optimization.py` computed `ranks = 16 - successive_support.sum(axis=0)`, which produced rank `0` for 16-shell protocols such as Siemens Prisma. Fixed to work for arbitrary shell counts.
4. **Memory-bounded Rician noise**: v2.0.0 simulates multi-direction Rician powder-averaged noise in configurable chunks instead of allocating `(1_000_000, max_directions)` dense arrays.

## v1.0.0 (Paper Snapshot)

Exact codebase accompanying:

> Quentin Uhl et al., **Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner**, *Imaging Neuroscience* (2026), DOI: [10.1162/IMAG.a.1380](https://doi.org/10.1162/IMAG.a.1380) | Dataset: [OpenNeuro ds008771](https://doi.org/10.18112/openneuro.ds008771.v1.0.5).

Frozen at git tag **`v1.0.0`** and archived in `legacy/`.
