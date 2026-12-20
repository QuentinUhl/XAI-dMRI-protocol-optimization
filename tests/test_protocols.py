# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for acquisition protocols and presets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from xai_dmri_opt.protocols import (
    Protocol,
    connectome2_protocol,
    get_preset_protocol,
    list_presets,
    prisma_protocol,
)


def test_presets_metadata() -> None:
    assert list_presets() == ["connectome2", "prisma"]

    c2 = connectome2_protocol()
    assert c2.n_shells == 15
    assert c2.total_directions == 500
    np.testing.assert_allclose(c2.td, c2.big_delta - 5.0 / 3.0)
    assert get_preset_protocol("c2").n_shells == 15

    prisma = prisma_protocol()
    assert prisma.n_shells == 16
    assert prisma.total_directions == 320
    np.testing.assert_allclose(prisma.td, prisma.big_delta - 16.5 / 3.0)

    with pytest.raises(ValueError, match="Unknown protocol preset"):
        get_preset_protocol("unknown_scanner")


def test_to_acquisition_parameters_single_subtraction() -> None:
    """Ensure AcquisitionParameters computes td = big_delta - small_delta / 3 once."""
    prisma = prisma_protocol()
    acq = prisma.to_acquisition_parameters()
    np.testing.assert_allclose(acq.delta, prisma.big_delta)
    np.testing.assert_allclose(acq.td, prisma.big_delta - prisma.small_delta / 3.0)
    assert acq.small_delta == pytest.approx(16.5)


def test_protocol_subset_and_scan_time() -> None:
    c2 = connectome2_protocol()
    mask = np.zeros(c2.n_shells, dtype=bool)
    mask[:8] = True
    sub = c2.subset(mask)
    assert sub.n_shells == 8
    assert sub.total_directions == int(c2.nb_directions[:8].sum())
    assert c2.scan_time_fraction(mask) == pytest.approx(sub.total_directions / c2.total_directions)


def test_protocol_validation() -> None:
    with pytest.raises(ValueError, match="must satisfy big_delta >= small_delta"):
        Protocol("bad", np.array([1.0]), np.array([4.0]), 5.0, np.array([20]))

    with pytest.raises(ValueError, match="must match `b` shape"):
        Protocol("bad", np.array([1.0, 2.0]), np.array([12.0]), 5.0, np.array([20, 20]))


def test_protocol_json_and_csv_roundtrip(tmp_path: Path) -> None:
    c2 = connectome2_protocol()
    json_path = c2.to_json(tmp_path / "c2.json")
    loaded_json = Protocol.from_file(json_path)
    assert loaded_json.name == c2.name
    np.testing.assert_allclose(loaded_json.b, c2.b)
    np.testing.assert_allclose(loaded_json.big_delta, c2.big_delta)
    assert loaded_json.small_delta == pytest.approx(c2.small_delta)
    np.testing.assert_array_equal(loaded_json.nb_directions, c2.nb_directions)

    csv_path = tmp_path / "multi_sdelta.csv"
    csv_path.write_text(
        "b,delta,sdelta,n_dir\n1.0,15.0,5.0,20\n5.0,30.0,8.0,32\n10.0,45.0,10.0,44\n",
        encoding="utf-8",
    )
    loaded_csv = Protocol.from_file(csv_path)
    assert loaded_csv.n_shells == 3
    np.testing.assert_allclose(loaded_csv.small_delta_array, [5.0, 8.0, 10.0])
    np.testing.assert_allclose(loaded_csv.td, [15.0 - 5.0 / 3.0, 30.0 - 8.0 / 3.0, 45.0 - 10.0 / 3.0])
