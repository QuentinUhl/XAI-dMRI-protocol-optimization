# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Fisher Information Matrix (FIM) D-optimality protocol reduction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from graymatter_swissknife.models.find_model import find_model
from joblib import Parallel, delayed

from .protocols import Protocol
from .simulation import resolve_sigma_samples, sample_parameters


@dataclass(frozen=True)
class FIMOptimizationConfig:
    """Configuration for FIM D-optimality backward shell elimination.

    Parameters
    ----------
    num_samples : int, default=100_000
        Number of Monte Carlo parameter/noise draws used to estimate the expected FIM.
        Use ``1_000_000`` to match the sample count in Uhl et al. (Imaging Neuroscience, 2026).
    seed : int, default=301
        Random seed for reproducible parameter and noise sampling.
    chunk_size : int, default=10_000
        Number of samples processed per chunk to keep peak memory bounded at O(1).
    n_jobs : int, default=-1
        Number of parallel worker jobs for chunked Jacobian evaluation (``1`` for serial).
    min_features : int, default=1
        Stop backward elimination once this many shells remain.
    normalize_parameters : bool, default=False
        If ``True``, express the FIM in normalized ``[0, 1]`` parameter coordinates.
        Note that D-optimal shell rankings are invariant to diagonal parameter scaling.
    paper_narrow : bool, default=True
        Use the narrow gray-matter prior bounds from Uhl et al. when ``parameter_limits``
        is not explicitly provided.
    percentile_clip : tuple[float, float] | None, default=(2.5, 97.5)
        Percentile clipping applied when loading an empirical ``sigma`` distribution.
    """

    num_samples: int = 100_000
    seed: int = 301
    chunk_size: int = 10_000
    n_jobs: int = -1
    min_features: int = 1
    normalize_parameters: bool = False
    paper_narrow: bool = True
    percentile_clip: tuple[float, float] | None = (2.5, 97.5)


@dataclass(frozen=True)
class FIMOptimizationResult:
    """Structured output of :func:`optimize_protocol_fim`."""

    protocol: Protocol
    model_name: str
    param_names: list[str]
    parameter_limits: np.ndarray
    n_features: np.ndarray
    det_fim: np.ndarray
    log10_det_fim: np.ndarray
    candidate_n_features: np.ndarray
    candidate_det_fim: np.ndarray
    successive_support: np.ndarray
    sub_fim: np.ndarray
    ranks: np.ndarray
    elbow_n_features: int

    def top_k_mask(self, k: int) -> np.ndarray:
        """Boolean mask selecting the ``k`` most informative shells."""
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
            "method": "fim",
            "model_name": self.model_name,
            "param_names": list(self.param_names),
            "parameter_limits": self.parameter_limits.tolist(),
            "protocol": self.protocol.to_dict(),
            "n_features": [int(x) for x in self.n_features],
            "det_fim": [float(x) for x in self.det_fim],
            "log10_det_fim": [float(x) for x in self.log10_det_fim],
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


def detect_elbow(x: np.ndarray, y: np.ndarray) -> int:
    """Detect the knee/elbow point along a 1D curve using maximum perpendicular distance.

    Filters out non-finite values (e.g. ``log10(0) = -inf`` when ``n_features < n_params``)
    before computing normalized orthogonal distances to the chord connecting endpoints.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_v = x_arr[valid]
    y_v = y_arr[valid]
    if x_v.size == 0:
        return int(x_arr[0])
    if x_v.size < 3:
        return int(x_v[0])

    x_span = float(x_v.max() - x_v.min())
    y_span = float(y_v.max() - y_v.min())
    if x_span == 0.0 or y_span == 0.0:
        return int(x_v[0])

    x_norm = (x_v - x_v.min()) / x_span
    y_norm = (y_v - y_v.min()) / y_span
    start = np.array([x_norm[0], y_norm[0]])
    end = np.array([x_norm[-1], y_norm[-1]])
    line_vec = end - start
    line_norm = float(np.linalg.norm(line_vec))
    if line_norm == 0.0:
        return int(x_v[0])
    line_vec /= line_norm

    vecs = np.column_stack([x_norm - start[0], y_norm - start[1]])
    proj = np.outer(vecs @ line_vec, line_vec)
    distances = np.linalg.norm(vecs - proj, axis=1)
    return int(x_v[int(np.argmax(distances))])


def _accumulate_chunk_sub_fim(
    model_name: str,
    params_chunk: np.ndarray,
    inv_sigma_chunk: np.ndarray,
    protocol: Protocol,
    param_scale: np.ndarray | None,
) -> np.ndarray:
    """Compute summed per-shell Fisher Information matrices for one sample chunk."""
    model = find_model(model_name)
    acq = protocol.to_acquisition_parameters()
    n_acq = protocol.n_shells
    n_param = model.n_params
    chunk_sum = np.zeros((n_acq, n_param, n_param), dtype=np.float64)

    for idx in range(params_chunk.shape[0]):
        jac = np.asarray(model.get_jacobian(params_chunk[idx], acq), dtype=np.float64)
        if param_scale is not None:
            jac = jac * param_scale[None, :]
        weighted = jac * inv_sigma_chunk[idx, :, None]
        chunk_sum += np.einsum("ki,kj->kij", weighted, weighted)

    return chunk_sum


def compute_shell_fims(
    parameters: np.ndarray,
    sigma_dir_corr: np.ndarray,
    protocol: Protocol,
    *,
    model_name: str = "Nexi",
    chunk_size: int = 10_000,
    n_jobs: int = -1,
    param_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the expected per-shell Fisher Information Matrix in O(1) peak memory.

    Uses ``protocol.to_acquisition_parameters()`` (passing ``big_delta`` and
    ``small_delta`` cleanly, fixing the v1.0.0 double-subtraction of ``small_delta / 3``).

    Returns
    -------
    sub_fim : np.ndarray
        Expected FIM contribution of each shell, shape ``(n_shells, n_params, n_params)``.
    """
    params = np.asarray(parameters, dtype=np.float64)
    sig = np.asarray(sigma_dir_corr, dtype=np.float64)
    n_samples = params.shape[0]
    if sig.shape != (n_samples, protocol.n_shells):
        raise ValueError(
            f"`sigma_dir_corr` shape {sig.shape} must match (num_samples, n_shells) = {(n_samples, protocol.n_shells)}."
        )
    if np.any(sig <= 0):
        raise ValueError("All effective noise levels `sigma_dir_corr` must be strictly positive for FIM.")

    inv_sigma = 1.0 / sig
    slices = [
        (params[start : start + chunk_size], inv_sigma[start : start + chunk_size])
        for start in range(0, n_samples, chunk_size)
    ]

    if n_jobs == 1 or len(slices) == 1:
        partials = [_accumulate_chunk_sub_fim(model_name, p_c, is_c, protocol, param_scale) for p_c, is_c in slices]
    else:
        partials = Parallel(n_jobs=n_jobs)(
            delayed(_accumulate_chunk_sub_fim)(model_name, p_c, is_c, protocol, param_scale) for p_c, is_c in slices
        )

    return np.sum(partials, axis=0) / float(n_samples)


def optimize_protocol_fim(
    protocol: Protocol,
    *,
    model_name: str = "Nexi",
    sigma: float | np.ndarray | str | Path | None = None,
    parameter_limits: np.ndarray | None = None,
    config: FIMOptimizationConfig | None = None,
) -> FIMOptimizationResult:
    """Run greedy D-optimal backward shell elimination using the Fisher Information Matrix.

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
        Optional ``(n_params, 2)`` sampling bounds.
    config : FIMOptimizationConfig | None, default=None
        Optimization configuration.
    """
    cfg = config or FIMOptimizationConfig()
    if not (1 <= cfg.min_features < protocol.n_shells):
        raise ValueError(
            f"`min_features` must satisfy 1 <= min_features < n_shells ({protocol.n_shells}), got {cfg.min_features}."
        )

    parameters, limits, param_names = sample_parameters(
        model_name=model_name,
        num_samples=cfg.num_samples,
        parameter_limits=parameter_limits,
        paper_narrow=cfg.paper_narrow,
        seed=cfg.seed,
    )
    rng_sigma = np.random.default_rng(cfg.seed + 1)
    sigma_samples = resolve_sigma_samples(sigma, cfg.num_samples, rng_sigma, percentile_clip=cfg.percentile_clip)
    sigma_dir_corr = sigma_samples[:, None] / np.sqrt(protocol.nb_directions)[None, :]

    param_scale = (limits[:, 1] - limits[:, 0]) if cfg.normalize_parameters else None
    sub_fim = compute_shell_fims(
        parameters,
        sigma_dir_corr,
        protocol,
        model_name=model_name,
        chunk_size=cfg.chunk_size,
        n_jobs=cfg.n_jobs,
        param_scale=param_scale,
    )

    n_acq = protocol.n_shells
    support = np.ones(n_acq, dtype=bool)
    det_scores: list[float] = [float(np.linalg.det(np.sum(sub_fim, axis=0)))]
    n_features_list: list[int] = [n_acq]
    successive_support: list[np.ndarray] = [support.copy()]
    candidate_dets: list[np.ndarray] = []
    candidate_n_feats: list[np.ndarray] = []
    ranks = np.full(n_acq, cfg.min_features, dtype=np.int64)

    current_n = n_acq
    while current_n > cfg.min_features:
        active_indices = np.where(support)[0]
        step_dets = np.empty(active_indices.size, dtype=np.float64)
        for pos, k in enumerate(active_indices):
            trial_support = support.copy()
            trial_support[k] = False
            step_dets[pos] = float(np.linalg.det(np.sum(sub_fim[trial_support], axis=0)))

        best_pos = int(np.argmax(step_dets))
        drop_idx = int(active_indices[best_pos])
        best_det = float(step_dets[best_pos])

        candidate_dets.append(step_dets)
        candidate_n_feats.append(np.full(active_indices.size, current_n - 1, dtype=np.int64))

        ranks[drop_idx] = current_n
        support[drop_idx] = False
        current_n = int(support.sum())

        det_scores.append(best_det)
        n_features_list.append(current_n)
        successive_support.append(support.copy())

    det_arr = np.asarray(det_scores, dtype=np.float64)
    n_feat_arr = np.asarray(n_features_list, dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        log10_det = np.where(det_arr > 0.0, np.log10(det_arr), -np.inf)

    # Detect elbow over identifiable subsets (where det_fim > 0 and n_features >= n_params)
    identifiable = (n_feat_arr >= len(param_names)) & np.isfinite(log10_det)
    elbow_n = (
        detect_elbow(n_feat_arr[identifiable], log10_det[identifiable]) if np.any(identifiable) else int(n_feat_arr[0])
    )

    return FIMOptimizationResult(
        protocol=protocol,
        model_name=model_name,
        param_names=param_names,
        parameter_limits=limits,
        n_features=n_feat_arr,
        det_fim=det_arr,
        log10_det_fim=log10_det,
        candidate_n_features=np.concatenate(candidate_n_feats) if candidate_n_feats else np.array([], dtype=np.int64),
        candidate_det_fim=np.concatenate(candidate_dets) if candidate_dets else np.array([], dtype=np.float64),
        successive_support=np.asarray(successive_support, dtype=bool),
        sub_fim=sub_fim,
        ranks=ranks,
        elbow_n_features=elbow_n,
    )
