# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Publication-ready visualizations for XAI and FIM protocol optimization results."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse

from .fim import FIMOptimizationResult
from .simulation import PARAMETER_UNITS
from .xai import XAIOptimizationResult

OptimizationResult = XAIOptimizationResult | FIMOptimizationResult


def _bubble_colors(result: OptimizationResult, style: Literal["auto", "xai", "fim"]) -> tuple[str, str, str]:
    resolved = style
    if resolved == "auto":
        resolved = "xai" if isinstance(result, XAIOptimizationResult) else "fim"
    if resolved == "xai":
        return "#b2df8a", "#33a02c", "#1f78b4"  # fill, edge (kept), edge (dropped)
    return "#fdbf6f", "#ff7f00", "#1f78b4"


def plot_protocol_ranking(
    result: OptimizationResult,
    *,
    n_keep: int | None = None,
    save_path: str | Path | None = None,
    title: str | None = None,
    style: Literal["auto", "xai", "fim"] = "auto",
    dpi: int = 300,
    show: bool = False,
) -> Figure:
    """Plot the ``(b, Delta)`` protocol grid annotated with shell importance ranks.

    Parameters
    ----------
    result : XAIOptimizationResult | FIMOptimizationResult
        Output from :func:`optimize_protocol_xai` or :func:`optimize_protocol_fim`.
    n_keep : int | None, default=None
        Number of top-ranked shells highlighted as retained. Defaults to
        ``result.elbow_n_features``.
    save_path : str | Path | None, default=None
        Optional output path (e.g. ``.png`` or ``.pdf``).
    title : str | None, default=None
        Optional figure title.
    style : {"auto", "xai", "fim"}, default="auto"
        Color palette matching the paper figures (green for XAI, orange for FIM).
    dpi : int, default=300
        Figure resolution in dots per inch.
    show : bool, default=False
        Call ``plt.show()`` before returning.
    """
    protocol = result.protocol
    keep_k = result.elbow_n_features if n_keep is None else int(n_keep)
    kept_mask = result.top_k_mask(keep_k)
    fill_kept, edge_kept, edge_drop = _bubble_colors(result, style)

    b_vals = protocol.b
    d_vals = protocol.big_delta
    b_span = max(float(b_vals.max() - b_vals.min()), 1.0)
    d_span = max(float(d_vals.max() - d_vals.min()), 1.0)
    x_lim_min = max(0.0, float(b_vals.min()) - 0.14 * b_span)
    x_lim_max = float(b_vals.max()) + 0.14 * b_span
    y_lim_min = max(0.0, float(d_vals.min()) - 0.14 * d_span)
    y_lim_max = float(d_vals.max()) + 0.14 * d_span

    x_range = x_lim_max - x_lim_min
    y_range = y_lim_max - y_lim_min
    min_rank = int(np.min(result.ranks))
    tied_min = int(np.sum(result.ranks == min_rank)) > 1

    fig, ax = plt.subplots(figsize=(7, 7), dpi=dpi)
    for x_val, y_val, rank_val, is_kept in zip(b_vals, d_vals, result.ranks, kept_mask, strict=True):
        radius_frac = 0.082 if is_kept else 0.074
        width = radius_frac * x_range
        height = radius_frac * y_range
        ellipse = Ellipse(
            (float(x_val), float(y_val)),
            width,
            height,
            edgecolor=edge_kept if is_kept else edge_drop,
            facecolor=fill_kept if is_kept else "none",
            linewidth=1.6,
        )
        ax.add_patch(ellipse)
        label = "1*" if (tied_min and int(rank_val) == min_rank) else str(int(rank_val))
        ax.text(
            float(x_val),
            float(y_val),
            label,
            color="black",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
        )

    ax.set_xticks(np.unique(np.round(b_vals, 2)))
    ax.set_yticks(np.unique(np.round(d_vals, 2)))
    ax.tick_params(axis="both", labelsize=12)
    ax.set_xlabel(r"$b$-value (ms/$\mu$m$^2$)", fontsize=14)
    ax.set_ylabel(r"$\Delta$ (ms)", fontsize=14)
    ax.set_xlim(x_lim_min, x_lim_max)
    ax.set_ylim(y_lim_min, y_lim_max)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    if title is None:
        method_label = "XAI (SHAP-RFE)" if isinstance(result, XAIOptimizationResult) else "FIM (D-optimality)"
        kept_frac = 100.0 * protocol.scan_time_fraction(kept_mask)
        title = (
            f"{protocol.name} | {result.model_name} | {method_label}\n"
            f"Top {keep_k}/{protocol.n_shells} shells ({kept_frac:.0f}% of directions)"
        )
    ax.set_title(title, fontsize=13)
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi)
    if show:
        plt.show()
    return fig


def plot_optimization_curve(
    result: OptimizationResult,
    *,
    save_path: str | Path | None = None,
    dpi: int = 300,
    show: bool = False,
) -> Figure:
    """Plot RMSE (for XAI) or ``log10(det(FIM))`` (for FIM) vs. number of retained shells."""
    if isinstance(result, FIMOptimizationResult):
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=dpi)
        finite_curve = np.isfinite(result.log10_det_fim)
        ax.plot(
            result.n_features[finite_curve],
            result.log10_det_fim[finite_curve],
            marker="o",
            color="#4b5e8a",
            linewidth=2.0,
            label="Selected subset",
        )
        if result.candidate_det_fim.size > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                cand_log = np.where(result.candidate_det_fim > 0.0, np.log10(result.candidate_det_fim), -np.inf)
            finite_cand = np.isfinite(cand_log)
            ax.scatter(
                result.candidate_n_features[finite_cand],
                cand_log[finite_cand],
                marker="+",
                color="#e08b26",
                alpha=0.75,
                label="Candidate subsets",
            )
        ax.axvline(
            x=result.elbow_n_features,
            color="#33a02c",
            linestyle="--",
            linewidth=1.5,
            label=f"Elbow ({result.elbow_n_features} shells)",
        )
        ax.set_xlabel("Number of retained shells")
        ax.set_ylabel(r"$\log_{10}(\det\,\mathrm{FIM})$")
        ax.set_title(f"{result.protocol.name} | {result.model_name} | FIM D-optimality")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
    else:
        n_params = len(result.param_names)
        n_panels = n_params + 1
        n_cols = min(3, n_panels)
        n_rows = int(np.ceil(n_panels / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 3.6 * n_rows), dpi=dpi)
        axes_flat = np.atleast_1d(axes).ravel()

        ax0 = axes_flat[0]
        ax0.plot(result.n_features, result.normalized_rmse, marker="o", color="#4b5e8a", linewidth=2.0)
        ax0.axvline(x=result.elbow_n_features, color="#e08b26", linestyle="--", linewidth=1.4)
        ax0.set_title("Normalized RMSE (overall)")
        ax0.set_xlabel("Number of shells")
        ax0.set_ylabel("Normalized RMSE")
        ax0.grid(True, linestyle="--", alpha=0.4)

        for p_idx, p_name in enumerate(result.param_names):
            ax = axes_flat[p_idx + 1]
            ax.plot(result.n_features, result.parametric_rmse[:, p_idx], marker="o", color="#33a02c", linewidth=1.8)
            ax.axvline(x=result.elbow_n_features, color="#e08b26", linestyle="--", linewidth=1.4)
            unit = PARAMETER_UNITS.get(p_name, "")
            unit_str = f" ({unit})" if unit else ""
            ax.set_title(f"{p_name} RMSE")
            ax.set_xlabel("Number of shells")
            ax.set_ylabel(f"RMSE{unit_str}")
            ax.grid(True, linestyle="--", alpha=0.4)

        for extra_ax in axes_flat[n_panels:]:
            extra_ax.set_visible(False)

        fig.suptitle(f"{result.protocol.name} | {result.model_name} | XAI SHAP-RFE", fontsize=13)
        fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi)
    if show:
        plt.show()
    return fig


def interactive_protocol_slider(result: OptimizationResult) -> None:
    """Display an interactive Jupyter slider inspecting each reduced shell subset.

    Requires the optional ``ipywidgets`` package (``pip install "xai-dmri-protocol-optimization[notebook]"``).
    """
    try:
        import ipywidgets as widgets
        from ipywidgets import interact
    except ImportError as exc:
        raise ImportError(
            "Interactive notebook sliders require `ipywidgets`. "
            'Install with: pip install "xai-dmri-protocol-optimization[notebook]"'
        ) from exc

    min_k = int(result.n_features.min())
    max_k = int(result.n_features.max())
    default_k = int(np.clip(result.elbow_n_features, min_k, max_k))

    def _render(n_shells: int) -> None:
        fig = plot_protocol_ranking(result, n_keep=n_shells, show=False)
        plt.show()
        plt.close(fig)

    interact(_render, n_shells=widgets.IntSlider(min=min_k, max=max_k, step=1, value=default_k))
