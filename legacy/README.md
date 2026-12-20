# Legacy v1.0.0 Paper Scripts

This directory preserves the original standalone scripts from:

> **Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner**
> Quentin Uhl et al., *Imaging Neuroscience* (2026), DOI: [10.1162/IMAG.a.1380](https://doi.org/10.1162/IMAG.a.1380) (preprint: [arXiv:2509.09513](https://arxiv.org/abs/2509.09513)) | Dataset: [OpenNeuro ds008771](https://doi.org/10.18112/openneuro.ds008771.v1.0.5)

To reproduce the exact repository state at the time of the paper (including file layout at the repository root), check out git tag `v1.0.0`:

```bash
git checkout v1.0.0
```

## Known issues fixed in `xai_dmri_opt` v2.0.0

The v2.0.0 package was developed **after publication** of Uhl et al. (*Imaging Neuroscience*, 2026). Even after fixing the issues below, running v2.0.0 on the Connectome 2.0 `Nexi` protocol ($N = 10^6$) reproduces the **exact same 8-shell reduced protocols** as the published figures for both FIM (15/15 identical shell ranks) and XAI SHAP-RFE (8/8 identical retained shells).

For all new analyses, use the v2.0.0 `xai_dmri_opt` package and `xai-dmri` CLI, which fix several issues present in these archived scripts:

1. **FIM diffusion time bug (`fim_optimization.py`, line 149)**: `AcquisitionParameters(b, td, small_delta)` passed `td = big_delta - small_delta / 3` as `delta`, causing `AcquisitionParameters` to subtract `small_delta / 3` a second time ($t_d = \Delta - \frac{2}{3}\delta$).
2. **SHAP-RFE parametric RMSE bug (`xai_optimization.py`, lines 276 & 313)**: `np.sqrt(np.square(...)).mean(axis=0)` computed the Mean Absolute Error (MAE) instead of RMSE during the RFE tracking loop.
3. **Hardcoded 15-shell FIM rank offset (`fim_optimization.py`, line 224)**: `ranks = 16 - successive_support.sum(axis=0)` only worked for 15-shell protocols and produced rank `0` for 16-shell protocols.
4. **Reproducibility & portability**: hardcoded `device='gpu'`, global `np.random.randn` noise draws, unseeded `XGBRegressor`, and no validation/test separation during SHAP feature selection.
5. **Performance & memory**: per-sample `joblib.Parallel` loops over 1,000,000 samples instead of batched `graymatter_swissknife >= 2.1.0` Numba/NumPy kernels and chunked $O(1)$-RAM FIM accumulation.
