# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Unit, regression, and E2E tests for FIM D-optimality protocol optimization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from graymatter_swissknife.models.NEXI.nexi import Nexi
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters

from xai_dmri_opt.fim import (
    FIMOptimizationConfig,
    compute_shell_fims,
    detect_elbow,
    optimize_protocol_fim,
)
from xai_dmri_opt.protocols import connectome2_protocol, prisma_protocol
from xai_dmri_opt.simulation import sample_parameters


def test_fim_no_double_subtraction_of_small_delta() -> None:
    """Regression test for v1.0.0 bug where AcquisitionParameters(b, td, small_delta) subtracted delta/3 twice."""
    prisma = prisma_protocol()
    params, _, _ = sample_parameters("Nexi", 25, seed=11)
    sigma_dir = np.full((25, prisma.n_shells), 0.01)

    sub_fim = compute_shell_fims(params, sigma_dir, prisma, model_name="Nexi", chunk_size=10, n_jobs=1)

    # Exact reference with big_delta (single subtraction: td = big_delta - small_delta / 3)
    acq_correct = AcquisitionParameters(prisma.b, prisma.big_delta, prisma.small_delta)
    expected = np.zeros((prisma.n_shells, 4, 4))
    for p in params:
        jac = Nexi.get_jacobian(p, acq_correct) / 0.01
        expected += np.einsum("ki,kj->kij", jac, jac)
    expected /= 25.0

    np.testing.assert_allclose(sub_fim, expected, rtol=1e-12, atol=1e-12)

    # Verify it differs substantially from the buggy v1.0.0 double-subtracted td
    acq_buggy = AcquisitionParameters(prisma.b, prisma.td, prisma.small_delta)
    buggy = np.zeros((prisma.n_shells, 4, 4))
    for p in params:
        jac = Nexi.get_jacobian(p, acq_buggy) / 0.01
        buggy += np.einsum("ki,kj->kij", jac, jac)
    buggy /= 25.0
    assert not np.allclose(sub_fim, buggy, rtol=1e-2)


def test_fim_ranks_for_15_and_16_shell_protocols() -> None:
    """Regression test for v1.0.0 hardcoded `ranks = 16 - sum` failing on 16-shell Prisma."""
    cfg = FIMOptimizationConfig(num_samples=200, seed=10, chunk_size=100, n_jobs=1)

    res_c2 = optimize_protocol_fim(connectome2_protocol(), model_name="Nexi", sigma=0.02, config=cfg)
    assert sorted(res_c2.ranks.tolist()) == list(range(1, 16))
    assert 4 <= res_c2.elbow_n_features <= 15

    res_prisma = optimize_protocol_fim(prisma_protocol(), model_name="Nexi", sigma=0.02, config=cfg)
    assert sorted(res_prisma.ranks.tolist()) == list(range(1, 17))
    assert res_prisma.ranks.min() == 1
    assert res_prisma.ranks.max() == 16


def test_fim_d_optimality_invariant_to_parameter_normalization() -> None:
    """D-optimal ranking is invariant to diagonal parameter scaling: det(S^T F S) = det(S)^2 det(F)."""
    c2 = connectome2_protocol()
    res_raw = optimize_protocol_fim(
        c2,
        model_name="Nexi",
        sigma=0.02,
        config=FIMOptimizationConfig(num_samples=250, seed=7, n_jobs=1, normalize_parameters=False),
    )
    res_norm = optimize_protocol_fim(
        c2,
        model_name="Nexi",
        sigma=0.02,
        config=FIMOptimizationConfig(num_samples=250, seed=7, n_jobs=1, normalize_parameters=True),
    )
    np.testing.assert_array_equal(res_raw.ranks, res_norm.ranks)


def test_fim_smex_and_json_export(tmp_path: Path) -> None:
    c2 = connectome2_protocol()
    cfg = FIMOptimizationConfig(num_samples=80, seed=21, chunk_size=40, n_jobs=1)
    res = optimize_protocol_fim(c2, model_name="Smex", sigma=0.02, config=cfg)
    assert sorted(res.ranks.tolist()) == list(range(1, 16))
    top8 = res.top_k_protocol(8)
    assert top8.n_shells == 8

    out_json = res.to_json(tmp_path / "fim.json")
    assert out_json.exists()


def test_detect_elbow_handles_edge_cases() -> None:
    x = np.array([10, 9, 8, 7, 6, 5, 4])
    y = np.array([10.0, 9.9, 9.8, 9.6, 8.0, 5.0, 1.0])
    assert detect_elbow(x, y) in {6, 7}
    assert detect_elbow(np.array([5, 4]), np.array([1.0, 0.5])) == 5
    assert detect_elbow(np.array([5, 4, 3]), np.array([1.0, 1.0, 1.0])) == 5


def test_fim_reproduces_published_connectome2_top8() -> None:
    """Post-publication regression check: v2.0.0 FIM reproduces the exact published Connectome 2.0 top-8 subset.

    The v2.0.0 package was developed after publication of Uhl et al. (Imaging Neuroscience, 2026;
    doi:10.1162/IMAG.a.1380). Even with the v1.0.0 delta/3 double-subtraction bug fixed, the
    optimal 8-shell Connectome 2.0 NEXI subset matches the published figure exactly.
    """
    c2 = connectome2_protocol()
    cfg = FIMOptimizationConfig(num_samples=2_000, seed=301, chunk_size=1_000, n_jobs=1)
    res = optimize_protocol_fim(c2, model_name="Nexi", config=cfg)

    top8 = res.top_k_protocol(8)
    selected_pairs = {(float(b), float(d)) for b, d in zip(top8.b, top8.big_delta, strict=True)}
    published_top8 = {
        (2.5, 12.0),
        (1.0, 12.0),
        (5.0, 15.0),
        (2.5, 27.0),
        (1.0, 27.0),
        (2.5, 45.0),
        (7.35, 20.0),
        (1.0, 45.0),
    }
    assert selected_pairs == published_top8
