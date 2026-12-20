# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface for ``xai-dmri`` protocol optimization."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, cast

import matplotlib

from .__about__ import __version__
from .fim import FIMOptimizationConfig, optimize_protocol_fim
from .plotting import plot_optimization_curve, plot_protocol_ranking
from .protocols import Protocol, get_preset_protocol, list_presets
from .simulation import NoiseModel
from .xai import XAIOptimizationConfig, optimize_protocol_xai


def _load_protocol_from_args(args: argparse.Namespace) -> Protocol:
    if args.protocol_file is not None:
        return Protocol.from_file(args.protocol_file)
    return get_preset_protocol(args.preset)


def _parse_sigma_arg(raw: str | None) -> float | Path | None:
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return Path(raw)


def _add_shared_protocol_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--preset",
        choices=list_presets(),
        default="connectome2",
        help="Built-in scanner protocol preset (default: connectome2).",
    )
    group.add_argument(
        "--protocol-file",
        type=Path,
        default=None,
        help="Path to a custom protocol .json or .csv file.",
    )
    parser.add_argument(
        "--model",
        default="Nexi",
        help="Microstructure model from graymatter_swissknife (e.g. Nexi, Smex, NexiDot, Sandi, Sandix).",
    )
    parser.add_argument(
        "--sigma",
        default=None,
        help="Noise sigma: scalar float (e.g. 0.02) or path to .npz/.npy/.csv distribution. "
        "Defaults to the bundled Connectome 2.0 empirical distribution.",
    )
    parser.add_argument(
        "--wide-limits",
        action="store_true",
        help="Use wide graymatter_swissknife classic_limits instead of narrow gray-matter priors.",
    )
    parser.add_argument(
        "--n-keep",
        type=int,
        default=None,
        help="Number of top-ranked shells to highlight and export (defaults to elbow).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Output directory for JSON results, reduced protocol, and PNG plots (default: ./results).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip saving PNG figures.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``xai-dmri`` top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="xai-dmri",
        description="Explainable AI (SHAP-RFE) and Fisher Information Matrix (FIM) dMRI protocol optimization.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # presets
    subparsers.add_parser("presets", help="List built-in acquisition protocol presets.")

    # xai
    p_xai = subparsers.add_parser("xai", help="Run XGBoost + SHAP-RFE protocol optimization.")
    _add_shared_protocol_args(p_xai)
    p_xai.add_argument(
        "--num-samples", type=int, default=100_000, help="Number of synthetic samples (default: 100000)."
    )
    p_xai.add_argument(
        "--noise",
        choices=["gaussian", "rician", "none"],
        default="gaussian",
        help="Noise corruption model (default: gaussian).",
    )
    p_xai.add_argument("--seed", type=int, default=12, help="Random seed (default: 12).")
    p_xai.add_argument("--n-estimators", type=int, default=128, help="XGBoost trees (default: 128).")
    p_xai.add_argument("--max-depth", type=int, default=8, help="XGBoost max depth (default: 8).")
    p_xai.add_argument("--device", default="auto", help="XGBoost device: auto, cpu, or cuda (default: auto).")
    p_xai.add_argument("--n-jobs", type=int, default=-1, help="CPU threads for XGBoost (default: -1).")
    p_xai.add_argument("--min-features", type=int, default=2, help="Minimum shells to keep in RFE loop (default: 2).")
    p_xai.add_argument(
        "--shap-samples",
        type=int,
        default=20_000,
        help="Max samples passed to SHAP TreeExplainer (0 to use all validation samples; default: 20000).",
    )

    # fim
    p_fim = subparsers.add_parser("fim", help="Run FIM D-optimality protocol optimization.")
    _add_shared_protocol_args(p_fim)
    p_fim.add_argument(
        "--num-samples", type=int, default=100_000, help="Number of Monte Carlo samples (default: 100000)."
    )
    p_fim.add_argument("--seed", type=int, default=301, help="Random seed (default: 301).")
    p_fim.add_argument("--chunk-size", type=int, default=10_000, help="Chunk size for O(1)-RAM FIM accumulation.")
    p_fim.add_argument("--n-jobs", type=int, default=-1, help="Parallel worker processes (default: -1).")
    p_fim.add_argument("--min-features", type=int, default=1, help="Minimum shells to keep in FIM loop (default: 1).")
    p_fim.add_argument(
        "--normalize-parameters",
        action="store_true",
        help="Compute FIM in normalized [0, 1] parameter coordinates.",
    )

    return parser


def _cmd_presets() -> int:
    for name in list_presets():
        p = get_preset_protocol(name)
        print(
            f"{name:12s} | {p.name:18s} | {p.n_shells:2d} shells | "
            f"{p.total_directions:3d} dirs | b in [{p.b.min():g}, {p.b.max():g}] ms/um^2 | "
            f"Delta in [{p.big_delta.min():g}, {p.big_delta.max():g}] ms"
        )
    return 0


def _cmd_xai(args: argparse.Namespace) -> int:
    protocol = _load_protocol_from_args(args)
    sigma = _parse_sigma_arg(args.sigma)
    shap_samples = None if args.shap_samples <= 0 else args.shap_samples
    cfg = XAIOptimizationConfig(
        num_samples=args.num_samples,
        noise_model=cast(NoiseModel, args.noise),
        seed=args.seed,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        device=args.device,
        n_jobs=args.n_jobs,
        min_features=args.min_features,
        shap_samples=shap_samples,
        paper_narrow=not args.wide_limits,
    )
    result = optimize_protocol_xai(protocol, model_name=args.model, sigma=sigma, config=cfg)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n_keep = result.elbow_n_features if args.n_keep is None else args.n_keep
    reduced = result.top_k_protocol(n_keep)

    result.to_json(out_dir / "xai_results.json")
    reduced.to_json(out_dir / f"xai_top_{n_keep}_protocol.json")
    if not args.no_plots:
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        fig1 = plot_protocol_ranking(result, n_keep=n_keep, save_path=out_dir / "xai_protocol_ranking.png")
        fig2 = plot_optimization_curve(result, save_path=out_dir / "xai_rmse_curve.png")
        plt.close(fig1)
        plt.close(fig2)

    kept_pct = 100.0 * protocol.scan_time_fraction(result.top_k_mask(n_keep))
    print(
        f"[xai-dmri] XAI SHAP-RFE finished ({result.model_name}, device={result.device_used}): "
        f"elbow={result.elbow_n_features} shells, exported top {n_keep}/{protocol.n_shells} "
        f"({kept_pct:.1f}% of directions) -> {out_dir}"
    )
    return 0


def _cmd_fim(args: argparse.Namespace) -> int:
    protocol = _load_protocol_from_args(args)
    sigma = _parse_sigma_arg(args.sigma)
    cfg = FIMOptimizationConfig(
        num_samples=args.num_samples,
        seed=args.seed,
        chunk_size=args.chunk_size,
        n_jobs=args.n_jobs,
        min_features=args.min_features,
        normalize_parameters=args.normalize_parameters,
        paper_narrow=not args.wide_limits,
    )
    result = optimize_protocol_fim(protocol, model_name=args.model, sigma=sigma, config=cfg)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n_keep = result.elbow_n_features if args.n_keep is None else args.n_keep
    reduced = result.top_k_protocol(n_keep)

    result.to_json(out_dir / "fim_results.json")
    reduced.to_json(out_dir / f"fim_top_{n_keep}_protocol.json")
    if not args.no_plots:
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        fig1 = plot_protocol_ranking(result, n_keep=n_keep, save_path=out_dir / "fim_protocol_ranking.png")
        fig2 = plot_optimization_curve(result, save_path=out_dir / "fim_det_curve.png")
        plt.close(fig1)
        plt.close(fig2)

    kept_pct = 100.0 * protocol.scan_time_fraction(result.top_k_mask(n_keep))
    print(
        f"[xai-dmri] FIM D-optimality finished ({result.model_name}): "
        f"elbow={result.elbow_n_features} shells, exported top {n_keep}/{protocol.n_shells} "
        f"({kept_pct:.1f}% of directions) -> {out_dir}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``xai-dmri`` command-line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = cast(Literal["presets", "xai", "fim"], args.command)
    if cmd == "presets":
        return _cmd_presets()
    if cmd == "xai":
        return _cmd_xai(args)
    return _cmd_fim(args)


if __name__ == "__main__":
    raise SystemExit(main())
