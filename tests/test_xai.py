# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Unit, regression, and E2E tests for XAI (XGBoost + SHAP-RFE) protocol optimization."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

from xai_dmri_opt.plotting import plot_optimization_curve, plot_protocol_ranking
from xai_dmri_opt.protocols import connectome2_protocol
from xai_dmri_opt.xai import (
    XAIOptimizationConfig,
    compute_rmse,
    optimize_protocol_xai,
    resolve_xgb_device,
)


def test_compute_rmse_is_true_rmse_not_mae() -> None:
    """Regression test for v1.0.0 bug `np.sqrt(np.square(err)).mean(axis=0)` (MAE instead of RMSE)."""
    y_true = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    y_pred = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [4.0, 5.0]])
    rmse = compute_rmse(y_true, y_pred)
    mae = np.mean(np.abs(y_true - y_pred), axis=0)
    np.testing.assert_allclose(rmse, [2.0, 2.0])
    np.testing.assert_allclose(mae, [1.0, 1.0])
    assert np.all(rmse > mae)


def test_resolve_xgb_device() -> None:
    assert resolve_xgb_device("cpu") == "cpu"
    assert resolve_xgb_device("auto") in {"cpu", "cuda"}


def test_xai_optimization_e2e_reproducible_and_plotting(tmp_path: Path) -> None:
    c2 = connectome2_protocol()
    cfg = XAIOptimizationConfig(
        num_samples=400,
        noise_model="gaussian",
        seed=12,
        n_estimators=12,
        max_depth=3,
        device="cpu",
        n_jobs=2,
        min_features=2,
        shap_samples=40,
    )
    res1 = optimize_protocol_xai(c2, model_name="Nexi", sigma=0.02, config=cfg)
    res2 = optimize_protocol_xai(c2, model_name="Nexi", sigma=0.02, config=cfg)

    np.testing.assert_array_equal(res1.ranks, res2.ranks)
    np.testing.assert_allclose(res1.normalized_rmse, res2.normalized_rmse)
    np.testing.assert_allclose(res1.parametric_rmse, res2.parametric_rmse)

    assert res1.n_features[0] == 15
    assert res1.n_features[-1] == 2
    assert res1.parametric_rmse.shape == (14, 4)
    assert np.sum(res1.ranks == 2) == 2  # Top 2 tied when stopping at min_features=2
    assert res1.top_k_protocol(8).n_shells == 8

    # JSON export and headless plotting
    out_json = res1.to_json(tmp_path / "xai.json")
    assert out_json.exists()

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig1 = plot_protocol_ranking(res1, n_keep=8, save_path=tmp_path / "ranking.png")
    fig2 = plot_optimization_curve(res1, save_path=tmp_path / "curve.png")
    plt.close(fig1)
    plt.close(fig2)
    assert (tmp_path / "ranking.png").stat().st_size > 0
    assert (tmp_path / "curve.png").stat().st_size > 0


def test_xai_optimization_smex_rician() -> None:
    c2 = connectome2_protocol()
    cfg = XAIOptimizationConfig(
        num_samples=250,
        noise_model="rician",
        seed=5,
        n_estimators=8,
        max_depth=3,
        device="cpu",
        n_jobs=2,
        min_features=4,
        shap_samples=25,
    )
    res = optimize_protocol_xai(c2, model_name="Smex", sigma=0.02, config=cfg)
    assert res.model_name == "Smex"
    assert res.noise_model == "rician"
    assert res.n_features[-1] == 4
    assert np.all(np.isfinite(res.parametric_rmse))
