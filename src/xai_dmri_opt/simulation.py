# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Synthetic dMRI signal simulation, noise corruption, and empirical sigma loading."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

import numpy as np
from graymatter_swissknife.models.find_model import find_model
from joblib import Parallel, delayed

from .protocols import Protocol

NoiseModel = Literal["gaussian", "rician", "none"]

# Narrow cortical gray-matter parameter priors used in Uhl et al. (Imaging Neuroscience, 2026)
PAPER_PARAMETER_LIMITS: dict[str, np.ndarray] = {
    "Nexi": np.array([[1.0, 70.0], [1.7, 3.5], [0.5, 1.5], [0.15, 0.8]], dtype=np.float64),
    "Smex": np.array([[1.0, 70.0], [1.7, 3.5], [0.5, 1.5], [0.15, 0.8]], dtype=np.float64),
    "NexiDot": np.array([[1.0, 70.0], [1.7, 3.5], [0.5, 1.5], [0.15, 0.8], [0.0, 0.2]], dtype=np.float64),
    "Sandi": np.array([[1.7, 3.5], [0.5, 1.5], [0.15, 0.85], [3.0, 20.0], [0.05, 0.45]], dtype=np.float64),
    "Sandix": np.array(
        [[1.0, 70.0], [1.7, 3.5], [0.5, 1.5], [0.15, 0.85], [3.0, 20.0], [0.05, 0.45]], dtype=np.float64
    ),
}

PARAMETER_UNITS: dict[str, str] = {
    "t_ex": "ms",
    "Di": "um^2/ms",
    "De": "um^2/ms",
    "f": "",
    "f_dot": "",
    "rs": "um",
    "fs": "",
}


@dataclass(frozen=True)
class SimulatedDataset:
    """Container for simulated ground-truth parameters, signals, and noise levels."""

    parameters: np.ndarray
    signals_clean: np.ndarray
    signals_noisy: np.ndarray
    sigma: np.ndarray
    parameter_limits: np.ndarray
    param_names: list[str]
    protocol: Protocol
    model_name: str
    noise_model: NoiseModel


def get_default_parameter_limits(model_name: str, *, paper_narrow: bool = True) -> np.ndarray:
    """Return default parameter bounds ``(n_params, 2)`` for a supported model.

    Parameters
    ----------
    model_name : str
        Model name accepted by ``graymatter_swissknife.models.find_model``
        (e.g. ``"Nexi"``, ``"Smex"``, ``"NexiDot"``, ``"Sandi"``, ``"Sandix"``).
    paper_narrow : bool, default=True
        If ``True``, return the physiologically focused gray-matter priors from
        Uhl et al. (Imaging Neuroscience, 2026) when available; otherwise return the model's
        ``classic_limits`` from ``graymatter_swissknife``.
    """
    model = find_model(model_name)
    if paper_narrow and model_name in PAPER_PARAMETER_LIMITS:
        return PAPER_PARAMETER_LIMITS[model_name].copy()
    return np.asarray(model.classic_limits, dtype=np.float64).copy()


def load_empirical_sigma(
    path: str | Path | None = None,
    *,
    key: str = "sigma",
    percentile_clip: tuple[float, float] | None = (2.5, 97.5),
) -> np.ndarray:
    """Load an empirical noise-level distribution ``sigma``.

    Parameters
    ----------
    path : str | Path | None, default=None
        Path to a ``.npz``, ``.npy``, or 1-column text/CSV file. If ``None``,
        loads the bundled Connectome 2.0 complex-valued empirical distribution
        (``C2_complex_all_sigma.npz``).
    key : str, default="sigma"
        Array key to read when loading a ``.npz`` archive.
    percentile_clip : tuple[float, float] | None, default=(2.5, 97.5)
        Optional ``(low, high)`` percentile range to filter extreme outliers
        (matching the 2.5th-97.5th percentile filtering in Uhl et al.).
    """
    if path is None:
        data_resource = resources.files("xai_dmri_opt.data").joinpath("C2_complex_all_sigma.npz")
        with resources.as_file(data_resource) as npz_path, np.load(npz_path) as npz:
            sigma = np.asarray(npz[key], dtype=np.float64).ravel()
    else:
        in_path = Path(path)
        suffix = in_path.suffix.lower()
        if suffix == ".npz":
            with np.load(in_path) as npz:
                if key not in npz:
                    raise KeyError(f"Key '{key}' not found in '{in_path}'. Available keys: {list(npz.files)}")
                sigma = np.asarray(npz[key], dtype=np.float64).ravel()
        elif suffix == ".npy":
            sigma = np.asarray(np.load(in_path), dtype=np.float64).ravel()
        else:
            sigma = np.loadtxt(in_path, delimiter="," if suffix == ".csv" else None, dtype=np.float64).ravel()

    sigma = sigma[np.isfinite(sigma) & (sigma > 0)]
    if sigma.size == 0:
        raise ValueError("Loaded sigma distribution contains no positive finite values.")

    if percentile_clip is not None:
        lo_p, hi_p = percentile_clip
        if not (0.0 <= lo_p < hi_p <= 100.0):
            raise ValueError(f"`percentile_clip` must satisfy 0 <= low < high <= 100, got {percentile_clip}.")
        lo, hi = np.percentile(sigma, [lo_p, hi_p])
        sigma = sigma[(sigma >= lo) & (sigma <= hi)]

    return sigma


def resolve_sigma_samples(
    sigma: float | np.ndarray | str | Path | None,
    num_samples: int,
    rng: np.random.Generator,
    *,
    percentile_clip: tuple[float, float] | None = (2.5, 97.5),
) -> np.ndarray:
    """Draw ``num_samples`` voxel noise levels ``sigma`` from a scalar, array, or file."""
    if sigma is None or isinstance(sigma, (str, Path)):
        pool = load_empirical_sigma(sigma, percentile_clip=percentile_clip)
        return np.asarray(rng.choice(pool, size=num_samples, replace=True), dtype=np.float64)
    if isinstance(sigma, (int, float, np.floating, np.integer)):
        val = float(sigma)
        if val < 0:
            raise ValueError(f"Scalar `sigma` must be non-negative, got {val}.")
        return np.full(num_samples, val, dtype=np.float64)
    arr = np.asarray(sigma, dtype=np.float64).ravel()
    if arr.size == num_samples:
        return arr.copy()
    if arr.size == 0:
        raise ValueError("`sigma` array must not be empty.")
    return np.asarray(rng.choice(arr, size=num_samples, replace=True), dtype=np.float64)


def normalize_parameters(parameters: np.ndarray, parameter_limits: np.ndarray) -> np.ndarray:
    """Linearly map ground-truth parameters into ``[0, 1]`` using ``parameter_limits``."""
    span = parameter_limits[:, 1] - parameter_limits[:, 0]
    return np.asarray((parameters - parameter_limits[:, 0]) / span, dtype=np.float64)


def denormalize_parameters(norm_parameters: np.ndarray, parameter_limits: np.ndarray) -> np.ndarray:
    """Invert :func:`normalize_parameters` back to physical units."""
    span = parameter_limits[:, 1] - parameter_limits[:, 0]
    return np.asarray(norm_parameters * span + parameter_limits[:, 0], dtype=np.float64)


def sample_parameters(
    model_name: str,
    num_samples: int,
    *,
    parameter_limits: np.ndarray | None = None,
    paper_narrow: bool = True,
    seed: int = 12,
    enforce_constraints: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Uniformly sample ground-truth microstructure parameters with physical constraints.

    Returns
    -------
    parameters : np.ndarray
        Sampled parameter array of shape ``(num_samples, n_params)``.
    limits : np.ndarray
        Parameter limits used for sampling, shape ``(n_params, 2)``.
    param_names : list[str]
        Ordered parameter names from ``graymatter_swissknife``.
    """
    if num_samples <= 0:
        raise ValueError(f"`num_samples` must be strictly positive, got {num_samples}.")
    model = find_model(model_name)
    limits = (
        get_default_parameter_limits(model_name, paper_narrow=paper_narrow)
        if parameter_limits is None
        else np.asarray(parameter_limits, dtype=np.float64)
    )
    if limits.shape != (model.n_params, 2):
        raise ValueError(f"`parameter_limits` must have shape {(model.n_params, 2)}, got {limits.shape}.")
    if np.any(limits[:, 1] <= limits[:, 0]):
        raise ValueError("Each parameter limit must satisfy upper > lower.")

    rng = np.random.default_rng(seed)
    params = rng.uniform(limits[:, 0], limits[:, 1], size=(num_samples, model.n_params))

    if enforce_constraints and "Di" in model.param_names and "De" in model.param_names:
        di_idx = model.param_names.index("Di")
        de_idx = model.param_names.index("De")
        swap = params[:, di_idx] < params[:, de_idx]
        if np.any(swap):
            di_vals = params[swap, di_idx].copy()
            params[swap, di_idx] = params[swap, de_idx]
            params[swap, de_idx] = di_vals

    return params, limits, list(model.param_names)


def _eval_signal_chunk(model_name: str, params_chunk: np.ndarray, protocol: Protocol) -> np.ndarray:
    model = find_model(model_name)
    acq = protocol.to_acquisition_parameters()
    if hasattr(model, "get_signal_batch"):
        return np.asarray(model.get_signal_batch(params_chunk, acq), dtype=np.float64)
    return np.asarray([model.get_signal(p, acq) for p in params_chunk], dtype=np.float64)


def simulate_signals(
    parameters: np.ndarray,
    protocol: Protocol,
    *,
    model_name: str = "Nexi",
    chunk_size: int = 50_000,
    n_jobs: int = 1,
) -> np.ndarray:
    """Evaluate exact powder-averaged dMRI signals using ``graymatter_swissknife >= 2.1.0``.

    Uses fast vectorized/Numba ``get_signal_batch`` kernels in chunks.
    """
    params = np.asarray(parameters, dtype=np.float64)
    if params.ndim != 2:
        raise ValueError(f"`parameters` must be 2D (num_samples, n_params), got shape {params.shape}.")
    n_samples = params.shape[0]
    model = find_model(model_name)
    if params.shape[1] != model.n_params:
        raise ValueError(f"Model '{model_name}' expects {model.n_params} parameters, got {params.shape[1]}.")

    acq = protocol.to_acquisition_parameters()
    if n_jobs == 1 or n_samples <= chunk_size:
        if hasattr(model, "get_signal_batch"):
            chunks = [
                np.asarray(model.get_signal_batch(params[start : start + chunk_size], acq), dtype=np.float64)
                for start in range(0, n_samples, chunk_size)
            ]
            return np.vstack(chunks) if len(chunks) > 1 else chunks[0]
        return np.asarray([model.get_signal(p, acq) for p in params], dtype=np.float64)

    slices = [params[start : start + chunk_size] for start in range(0, n_samples, chunk_size)]
    results = Parallel(n_jobs=n_jobs)(delayed(_eval_signal_chunk)(model_name, chunk, protocol) for chunk in slices)
    return np.vstack(results)


def add_noise(
    signals: np.ndarray,
    nb_directions: np.ndarray,
    sigma: np.ndarray,
    *,
    noise_model: NoiseModel = "gaussian",
    seed: int = 12,
    chunk_size: int = 50_000,
) -> np.ndarray:
    """Add reproducible powder-averaged Gaussian or Rician noise to clean signals.

    Parameters
    ----------
    signals : np.ndarray
        Clean signals of shape ``(num_samples, n_shells)``.
    nb_directions : np.ndarray
        Direction count per shell, shape ``(n_shells,)``.
    sigma : np.ndarray
        Per-sample single-direction noise standard deviation, shape ``(num_samples,)``.
    noise_model : {"gaussian", "rician", "none"}, default="gaussian"
        Noise corruption model:
        - ``"gaussian"``: complex-valued averaging with effective standard deviation
          ``sigma / sqrt(nb_directions)``.
        - ``"rician"``: magnitude-valued averaging over ``nb_directions`` independent
          Rician-corrupted directions per shell (computed in low-memory chunks).
        - ``"none"``: returns a clean copy of ``signals``.
    seed : int, default=12
        Seed for ``np.random.default_rng``.
    chunk_size : int, default=50_000
        Chunk size for memory-bounded Rician sampling.
    """
    sig = np.asarray(signals, dtype=np.float64)
    n_samples, n_shells = sig.shape
    nb_dir = np.asarray(nb_directions, dtype=np.int64)
    sigma_arr = np.asarray(sigma, dtype=np.float64)
    if nb_dir.shape != (n_shells,):
        raise ValueError(f"`nb_directions` shape {nb_dir.shape} must match n_shells ({n_shells},).")
    if sigma_arr.shape != (n_samples,):
        raise ValueError(f"`sigma` shape {sigma_arr.shape} must match n_samples ({n_samples},).")

    if noise_model == "none":
        return sig.copy()

    rng = np.random.default_rng(seed)

    if noise_model == "gaussian":
        eff_sigma = sigma_arr[:, None] / np.sqrt(nb_dir)[None, :]
        return sig + rng.standard_normal(sig.shape) * eff_sigma

    if noise_model == "rician":
        noisy = np.empty_like(sig)
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            s_chunk = sig[start:end]
            sig_chunk = sigma_arr[start:end]
            for k, n_dir_k in enumerate(nb_dir):
                n_dir_int = int(n_dir_k)
                real = s_chunk[:, k : k + 1] + rng.standard_normal((end - start, n_dir_int)) * sig_chunk[:, None]
                imag = rng.standard_normal((end - start, n_dir_int)) * sig_chunk[:, None]
                noisy[start:end, k] = np.hypot(real, imag).mean(axis=1)
        return noisy

    raise ValueError(f"Unsupported `noise_model` '{noise_model}'. Expected 'gaussian', 'rician', or 'none'.")


def simulate_dataset(
    protocol: Protocol,
    *,
    model_name: str = "Nexi",
    num_samples: int = 100_000,
    sigma: float | np.ndarray | str | Path | None = None,
    noise_model: NoiseModel = "gaussian",
    parameter_limits: np.ndarray | None = None,
    paper_narrow: bool = True,
    percentile_clip: tuple[float, float] | None = (2.5, 97.5),
    seed: int = 12,
    chunk_size: int = 50_000,
    n_jobs: int = 1,
) -> SimulatedDataset:
    """End-to-end helper to sample parameters, simulate signals, and add noise."""
    parameters, limits, param_names = sample_parameters(
        model_name=model_name,
        num_samples=num_samples,
        parameter_limits=parameter_limits,
        paper_narrow=paper_narrow,
        seed=seed,
    )
    rng_sigma = np.random.default_rng(seed + 1)
    sigma_samples = resolve_sigma_samples(sigma, num_samples, rng_sigma, percentile_clip=percentile_clip)
    signals_clean = simulate_signals(
        parameters,
        protocol,
        model_name=model_name,
        chunk_size=chunk_size,
        n_jobs=n_jobs,
    )
    signals_noisy = add_noise(
        signals_clean,
        protocol.nb_directions,
        sigma_samples,
        noise_model=noise_model,
        seed=seed + 2,
        chunk_size=chunk_size,
    )
    return SimulatedDataset(
        parameters=parameters,
        signals_clean=signals_clean,
        signals_noisy=signals_noisy,
        sigma=sigma_samples,
        parameter_limits=limits,
        param_names=param_names,
        protocol=protocol,
        model_name=model_name,
        noise_model=noise_model,
    )
