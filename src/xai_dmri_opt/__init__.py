# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Explainable AI (SHAP-RFE) and FIM dMRI protocol optimization."""

from .__about__ import __version__
from .fim import (
    FIMOptimizationConfig,
    FIMOptimizationResult,
    compute_shell_fims,
    detect_elbow,
    optimize_protocol_fim,
)
from .plotting import (
    interactive_protocol_slider,
    plot_optimization_curve,
    plot_protocol_ranking,
)
from .protocols import (
    Protocol,
    connectome2_protocol,
    get_preset_protocol,
    list_presets,
    prisma_protocol,
)
from .simulation import (
    PAPER_PARAMETER_LIMITS,
    SimulatedDataset,
    add_noise,
    denormalize_parameters,
    get_default_parameter_limits,
    load_empirical_sigma,
    normalize_parameters,
    sample_parameters,
    simulate_dataset,
    simulate_signals,
)
from .xai import (
    XAIOptimizationConfig,
    XAIOptimizationResult,
    compute_rmse,
    optimize_protocol_xai,
    resolve_xgb_device,
)

__all__ = [
    "__version__",
    "FIMOptimizationConfig",
    "FIMOptimizationResult",
    "PAPER_PARAMETER_LIMITS",
    "Protocol",
    "SimulatedDataset",
    "XAIOptimizationConfig",
    "XAIOptimizationResult",
    "add_noise",
    "compute_rmse",
    "compute_shell_fims",
    "connectome2_protocol",
    "denormalize_parameters",
    "detect_elbow",
    "get_default_parameter_limits",
    "get_preset_protocol",
    "interactive_protocol_slider",
    "list_presets",
    "load_empirical_sigma",
    "normalize_parameters",
    "optimize_protocol_fim",
    "optimize_protocol_xai",
    "plot_optimization_curve",
    "plot_protocol_ranking",
    "prisma_protocol",
    "resolve_xgb_device",
    "sample_parameters",
    "simulate_dataset",
    "simulate_signals",
]
