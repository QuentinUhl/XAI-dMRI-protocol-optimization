# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for parameter sampling, signal simulation, and noise models."""

from __future__ import annotations

import numpy as np
import pytest

from xai_dmri_opt.protocols import connectome2_protocol
from xai_dmri_opt.simulation import (
    add_noise,
    denormalize_parameters,
    load_empirical_sigma,
    normalize_parameters,
    sample_parameters,
    simulate_dataset,
    simulate_signals,
)


def test_load_bundled_empirical_sigma() -> None:
    sigma = load_empirical_sigma()
    assert sigma.ndim == 1
    assert sigma.size > 700_000
    assert np.all(np.isfinite(sigma))
    assert np.all(sigma > 0)
    assert sigma.max() < 1.0


def test_sample_parameters_reproducible_and_constrained() -> None:
    p1, lim1, names1 = sample_parameters("Nexi", 500, paper_narrow=False, seed=42)
    p2, _, _ = sample_parameters("Nexi", 500, paper_narrow=False, seed=42)
    np.testing.assert_array_equal(p1, p2)
    assert names1 == ["t_ex", "Di", "De", "f"]
    assert np.all(p1[:, 1] >= p1[:, 2])  # Di >= De constraint enforced

    normed = normalize_parameters(p1, lim1)
    assert np.all((normed >= 0.0) & (normed <= 1.0))
    np.testing.assert_allclose(denormalize_parameters(normed, lim1), p1)


@pytest.mark.parametrize("model_name", ["Nexi", "Smex", "NexiDot", "Sandi", "Sandix"])
def test_simulate_signals_multi_model(model_name: str) -> None:
    protocol = connectome2_protocol()
    params, _, _ = sample_parameters(model_name, 16, seed=7)
    signals = simulate_signals(params, protocol, model_name=model_name)
    assert signals.shape == (16, protocol.n_shells)
    assert np.all(np.isfinite(signals))
    assert np.all((signals >= -1e-6) & (signals <= 1.0 + 1e-6))


def test_add_noise_models_and_reproducibility() -> None:
    rng = np.random.default_rng(0)
    clean = rng.uniform(0.1, 0.9, size=(2000, 4))
    nb_dir = np.array([16, 25, 36, 64])
    sigma = np.full(2000, 0.04)

    # Noiseless
    no_noise = add_noise(clean, nb_dir, sigma, noise_model="none", seed=5)
    np.testing.assert_array_equal(no_noise, clean)

    # Gaussian: reproducible and matches analytical sigma / sqrt(N_dir)
    g1 = add_noise(clean, nb_dir, sigma, noise_model="gaussian", seed=5)
    g2 = add_noise(clean, nb_dir, sigma, noise_model="gaussian", seed=5)
    np.testing.assert_array_equal(g1, g2)
    empirical_std = np.std(g1 - clean, axis=0)
    expected_std = 0.04 / np.sqrt(nb_dir)
    np.testing.assert_allclose(empirical_std, expected_std, rtol=0.12)

    # Rician: strictly positive and upward-biased at zero signal
    zero_sig = np.zeros((1000, 2))
    r1 = add_noise(zero_sig, np.array([20, 20]), np.full(1000, 0.05), noise_model="rician", seed=9, chunk_size=300)
    r2 = add_noise(zero_sig, np.array([20, 20]), np.full(1000, 0.05), noise_model="rician", seed=9, chunk_size=300)
    np.testing.assert_array_equal(r1, r2)
    # E[Rice(0, sigma)] = sigma * sqrt(pi / 2)
    np.testing.assert_allclose(r1.mean(), 0.05 * np.sqrt(np.pi / 2.0), rtol=0.05)


def test_simulate_dataset_end_to_end() -> None:
    ds = simulate_dataset(connectome2_protocol(), model_name="Nexi", num_samples=120, sigma=0.02, seed=3)
    assert ds.parameters.shape == (120, 4)
    assert ds.signals_clean.shape == (120, 15)
    assert ds.signals_noisy.shape == (120, 15)
