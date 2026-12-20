# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Explainable AI (XGBoost + SHAP-RFE) dMRI protocol optimization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import shap
import xgboost as xgb
from sklearn.model_selection import train_test_split

from .fim import detect_elbow
from .protocols import Protocol
from .simulation import (
    NoiseModel,
    denormalize_parameters,
    normalize_parameters,
    simulate_dataset,
)


@dataclass(frozen=True)
class XAIOptimizationConfig:
    """Configuration for XGBoost + SHAP Recursive Feature Elimination (SHAP-RFE).

    Parameters
    ----------
    num_samples : int, default=100_000
        Total number of synthetic training/validation/test samples.
        Use ``1_000_000`` to match Uhl et al. (Imaging Neuroscience, 2026).
    noise_model : {"gaussian", "rician", "none"}, default="gaussian"
        Noise model applied to simulated signals.
    seed : int, default=12
        Global random seed controlling parameter sampling, noise, splits, XGBoost,
        and SHAP subsampling.
    train_fraction : float, default=0.8
        Fraction of samples allocated to training.
    val_fraction : float, default=0.1
        Fraction of samples allocated to validation (used for SHAP ranking when
        ``split_selection_from_test=True``). The remainder forms the held-out test set.
    n_estimators : int, default=128
        Number of boosting trees per XGBoost model.
    max_depth : int, default=8
        Maximum tree depth.
    subsample : float, default=0.6
        Row subsampling ratio per boosting iteration.
    multi_strategy : str, default="one_output_per_tree"
        XGBoost multi-target strategy.
    device : str, default="auto"
        XGBoost compute device: ``"auto"`` (uses CUDA if available, otherwise CPU),
        ``"cpu"``, or ``"cuda"``.
    n_jobs : int, default=-1
        CPU thread count for XGBoost and batched signal simulation.
    min_features : int, default=2
        Stop backward elimination once this many shells remain.
    shap_samples : int | None, default=20_000
        Maximum number of samples passed to ``shap.TreeExplainer``. Set to ``None``
        to explain the entire selection split.
    parameter_weights : tuple[float, ...] | None, default=None
        Optional per-parameter importance weights applied when aggregating mean
        ``|SHAP|`` across model outputs.
    use_normalized_parameters : bool, default=True
        Train XGBoost on parameters normalized to ``[0, 1]``.
    split_selection_from_test : bool, default=True
        Compute SHAP importances on the validation split and report unbiased RMSE
        on the held-out test split.
    paper_narrow : bool, default=True
        Use the narrow gray-matter prior bounds from Uhl et al. when ``parameter_limits``
        is not explicitly provided.
    percentile_clip : tuple[float, float] | None, default=(2.5, 97.5)
        Percentile clipping applied when loading an empirical ``sigma`` distribution.
    chunk_size : int, default=50_000
        Chunk size for batched signal simulation and Rician noise generation.
    """

    num_samples: int = 100_000
    noise_model: NoiseModel = "gaussian"
    seed: int = 12
    train_fraction: float = 0.8
    val_fraction: float = 0.1
    n_estimators: int = 128
    max_depth: int = 8
    subsample: float = 0.6
    multi_strategy: str = "one_output_per_tree"
    device: str = "auto"
    n_jobs: int = -1
    min_features: int = 2
    shap_samples: int | None = 20_000
    parameter_weights: tuple[float, ...] | None = None
    use_normalized_parameters: bool = True
    split_selection_from_test: bool = True
    paper_narrow: bool = True
    percentile_clip: tuple[float, float] | None = (2.5, 97.5)
    chunk_size: int = 50_000


@dataclass(frozen=True)
class XAIOptimizationResult:
    """Structured output of :func:`optimize_protocol_xai`."""

    protocol: Protocol
    model_name: str
    noise_model: NoiseModel
    param_names: list[str]
    parameter_limits: np.ndarray
    n_features: np.ndarray
    normalized_rmse: np.ndarray
    parametric_rmse: np.ndarray
    successive_support: np.ndarray
    ranks: np.ndarray
    mean_abs_shap_history: list[np.ndarray]
    elbow_n_features: int
    device_used: str

    def top_k_mask(self, k: int) -> np.ndarray:
        """Boolean mask selecting the ``k`` highest-ranked shells."""
        if not (1 <= k <= self.protocol.n_shells):
            raise ValueError(f"`k` must be between 1 and {self.protocol.n_shells}, got {k}.")
        idx = np.where(self.n_features == k)[0]
        if idx.size > 0:
            return np.asarray(self.successive_support[idx[0]], dtype=bool)
        return np.asarray(self.ranks <= k, dtype=bool)

    def top_k_protocol(self, k: int, *, name: str | None = None) -> Protocol:
        """Return the reduced :class:`Protocol` keeping the top ``k`` shells."""
        return self.protocol.subset(self.top_k_mask(k), name=name)

    def summary_table(self) -> list[dict[str, Any]]:
        """Return per-shell ranking summary sorted from most to least important."""
        order = np.argsort(self.ranks, kind="stable")
        sd = self.protocol.small_delta_array
        return [
            {
                "shell_index": int(i),
                "rank": int(self.ranks[i]),
                "b": float(self.protocol.b[i]),
                "big_delta": float(self.protocol.big_delta[i]),
                "small_delta": float(sd[i]),
                "td": float(self.protocol.td[i]),
                "nb_directions": int(self.protocol.nb_directions[i]),
            }
            for i in order
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialize optimization results to a JSON-compatible dictionary."""
        return {
            "method": "xai_shap_rfe",
            "model_name": self.model_name,
            "noise_model": self.noise_model,
            "device_used": self.device_used,
            "param_names": list(self.param_names),
            "parameter_limits": self.parameter_limits.tolist(),
            "protocol": self.protocol.to_dict(),
            "n_features": [int(x) for x in self.n_features],
            "normalized_rmse": [float(x) for x in self.normalized_rmse],
            "parametric_rmse": self.parametric_rmse.tolist(),
            "ranks": [int(x) for x in self.ranks],
            "elbow_n_features": int(self.elbow_n_features),
            "summary": self.summary_table(),
        }

    def to_json(self, path: str | Path) -> Path:
        """Save optimization results to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path


def resolve_xgb_device(device: str = "auto") -> str:
    """Resolve XGBoost device string with safe CPU fallback when ``device='auto'``."""
    requested = device.strip().lower()
    if requested != "auto":
        return requested
    try:
        build_info = xgb.build_info()
        if not build_info.get("USE_CUDA", False):
            return "cpu"
        probe = xgb.XGBRegressor(
            tree_method="hist",
            device="cuda",
            n_estimators=1,
            max_depth=1,
            verbosity=0,
        )
        probe.fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
        return "cuda"
    except Exception:
        return "cpu"


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute exact per-parameter Root Mean Squared Error (RMSE).

    Computes ``sqrt(mean((y_true - y_pred)^2, axis=0))``, fixing the v1.0.0 bug where
    ``sqrt`` was applied before ``mean`` (yielding MAE instead of RMSE).
    """
    err = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return np.asarray(np.sqrt(np.mean(np.square(err), axis=0)), dtype=np.float64)


def _aggregate_mean_abs_shap(
    shap_values: Any,
    n_features: int,
    parameter_weights: tuple[float, ...] | None = None,
) -> np.ndarray:
    """Aggregate SHAP values into a 1D feature-importance vector of shape ``(n_features,)``."""
    if isinstance(shap_values, list):
        # Older SHAP versions return list[n_outputs] of (n_samples, n_features)
        stacked = np.stack([np.asarray(sv, dtype=np.float64) for sv in shap_values], axis=-1)
    else:
        stacked = np.asarray(shap_values, dtype=np.float64)

    if stacked.ndim == 2:
        # Single-output case: (n_samples, n_features)
        per_feat_param = np.mean(np.abs(stacked), axis=0)[:, None]
    elif stacked.ndim == 3:
        # Multi-output case: (n_samples, n_features, n_outputs)
        per_feat_param = np.mean(np.abs(stacked), axis=0)
    else:
        raise ValueError(f"Unexpected SHAP array shape {stacked.shape}.")

    if per_feat_param.shape[0] != n_features:
        raise ValueError(f"Expected {n_features} features in SHAP values, got {per_feat_param.shape[0]}.")

    if parameter_weights is None:
        return np.asarray(np.mean(per_feat_param, axis=1), dtype=np.float64)

    weights = np.asarray(parameter_weights, dtype=np.float64)
    if weights.shape != (per_feat_param.shape[1],):
        raise ValueError(f"`parameter_weights` length {weights.size} must match n_params ({per_feat_param.shape[1]}).")
    if np.any(weights < 0) or np.sum(weights) <= 0:
        raise ValueError("`parameter_weights` must be non-negative with a positive sum.")
    weights = weights / np.sum(weights)
    return np.asarray(per_feat_param @ weights, dtype=np.float64)


def optimize_protocol_xai(
    protocol: Protocol,
    *,
    model_name: str = "Nexi",
    sigma: float | np.ndarray | str | Path | None = None,
    parameter_limits: np.ndarray | None = None,
    config: XAIOptimizationConfig | None = None,
) -> XAIOptimizationResult:
    """Run SHAP-guided Recursive Feature Elimination (SHAP-RFE) with XGBoost.

    Parameters
    ----------
    protocol : Protocol
        Candidate acquisition protocol to reduce.
    model_name : str, default="Nexi"
        Microstructure model supported by ``graymatter_swissknife``
        (e.g. ``"Nexi"``, ``"Smex"``, ``"NexiDot"``, ``"Sandi"``, ``"Sandix"``).
    sigma : float | np.ndarray | str | Path | None, default=None
        Single-direction noise level(s) or path to an empirical distribution.
        If ``None``, uses the bundled Connectome 2.0 empirical ``sigma`` distribution.
    parameter_limits : np.ndarray | None, default=None
        Optional ``(n_params, 2)`` parameter bounds.
    config : XAIOptimizationConfig | None, default=None
        Optimization configuration.
    """
    cfg = config or XAIOptimizationConfig()
    if not (1 <= cfg.min_features < protocol.n_shells):
        raise ValueError(
            f"`min_features` must satisfy 1 <= min_features < n_shells ({protocol.n_shells}), got {cfg.min_features}."
        )
    if not (0.0 < cfg.train_fraction < 1.0) or not (0.0 < cfg.val_fraction < 1.0):
        raise ValueError("`train_fraction` and `val_fraction` must be strictly between 0 and 1.")
    if cfg.train_fraction + cfg.val_fraction >= 1.0:
        raise ValueError("`train_fraction + val_fraction` must be < 1.0 to leave samples for the test split.")

    dataset = simulate_dataset(
        protocol,
        model_name=model_name,
        num_samples=cfg.num_samples,
        sigma=sigma,
        noise_model=cfg.noise_model,
        parameter_limits=parameter_limits,
        paper_narrow=cfg.paper_narrow,
        percentile_clip=cfg.percentile_clip,
        seed=cfg.seed,
        chunk_size=cfg.chunk_size,
        n_jobs=1 if cfg.num_samples <= cfg.chunk_size else cfg.n_jobs,
    )

    y_all = (
        normalize_parameters(dataset.parameters, dataset.parameter_limits)
        if cfg.use_normalized_parameters
        else dataset.parameters
    )

    test_val_fraction = 1.0 - cfg.train_fraction
    X_train, X_temp, y_train, y_temp = train_test_split(
        dataset.signals_noisy,
        y_all,
        test_size=test_val_fraction,
        random_state=cfg.seed,
    )
    test_ratio_of_temp = 1.0 - (cfg.val_fraction / test_val_fraction)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=test_ratio_of_temp,
        random_state=cfg.seed,
    )

    device_used = resolve_xgb_device(cfg.device)
    rng_shap = np.random.default_rng(cfg.seed + 10)

    n_acq = protocol.n_shells
    support = np.ones(n_acq, dtype=bool)
    n_features_list: list[int] = []
    norm_rmse_list: list[float] = []
    param_rmse_list: list[np.ndarray] = []
    successive_support: list[np.ndarray] = []
    shap_history: list[np.ndarray] = []
    ranks = np.full(n_acq, cfg.min_features, dtype=np.int64)

    while True:
        active_indices = np.where(support)[0]
        n_curr = int(active_indices.size)
        X_tr_sub = X_train[:, active_indices]
        X_te_sub = X_test[:, active_indices]
        X_sel_sub = (X_val if cfg.split_selection_from_test else X_test)[:, active_indices]

        reg = xgb.XGBRegressor(
            tree_method="hist",
            n_estimators=cfg.n_estimators,
            n_jobs=cfg.n_jobs,
            max_depth=cfg.max_depth,
            multi_strategy=cfg.multi_strategy,
            subsample=cfg.subsample,
            device=device_used,
            random_state=cfg.seed,
            verbosity=0,
        )
        reg.fit(X_tr_sub, y_train)
        preds_test = np.asarray(reg.predict(X_te_sub), dtype=np.float64)
        if preds_test.ndim == 1:
            preds_test = preds_test[:, None]

        if cfg.use_normalized_parameters:
            y_test_norm = y_test
            preds_norm = preds_test
            y_test_phys = denormalize_parameters(y_test, dataset.parameter_limits)
            preds_phys = denormalize_parameters(preds_test, dataset.parameter_limits)
        else:
            y_test_phys = y_test
            preds_phys = preds_test
            y_test_norm = normalize_parameters(y_test, dataset.parameter_limits)
            preds_norm = normalize_parameters(preds_test, dataset.parameter_limits)

        overall_norm_rmse = float(np.sqrt(np.mean(np.square(y_test_norm - preds_norm))))
        per_param_rmse = compute_rmse(y_test_phys, preds_phys)

        n_features_list.append(n_curr)
        norm_rmse_list.append(overall_norm_rmse)
        param_rmse_list.append(per_param_rmse)
        successive_support.append(support.copy())

        if n_curr <= cfg.min_features:
            break

        if cfg.shap_samples is not None and X_sel_sub.shape[0] > cfg.shap_samples:
            sample_idx = rng_shap.choice(X_sel_sub.shape[0], size=cfg.shap_samples, replace=False)
            X_explain = X_sel_sub[sample_idx]
        else:
            X_explain = X_sel_sub

        explainer = shap.TreeExplainer(reg)
        shap_values = explainer.shap_values(X_explain)
        mean_abs_shap = _aggregate_mean_abs_shap(shap_values, n_curr, cfg.parameter_weights)
        shap_history.append(mean_abs_shap)

        drop_local = int(np.argmin(mean_abs_shap))
        drop_global = int(active_indices[drop_local])
        ranks[drop_global] = n_curr
        support[drop_global] = False

    n_feat_arr = np.asarray(n_features_list, dtype=np.int64)
    norm_rmse_arr = np.asarray(norm_rmse_list, dtype=np.float64)
    elbow_n = detect_elbow(n_feat_arr, norm_rmse_arr)

    return XAIOptimizationResult(
        protocol=protocol,
        model_name=model_name,
        noise_model=cfg.noise_model,
        param_names=dataset.param_names,
        parameter_limits=dataset.parameter_limits,
        n_features=n_feat_arr,
        normalized_rmse=norm_rmse_arr,
        parametric_rmse=np.vstack(param_rmse_list),
        successive_support=np.asarray(successive_support, dtype=bool),
        ranks=ranks,
        mean_abs_shap_history=shap_history,
        elbow_n_features=elbow_n,
        device_used=device_used,
    )
