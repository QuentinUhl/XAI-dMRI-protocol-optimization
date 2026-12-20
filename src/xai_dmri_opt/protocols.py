# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""Diffusion MRI acquisition protocols and built-in scanner presets."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters


@dataclass(frozen=True)
class Protocol:
    """Multi-shell, multi-diffusion-time PGSE dMRI acquisition protocol.

    Parameters
    ----------
    name : str
        Human-readable protocol identifier (e.g. ``"Connectome 2.0"``).
    b : np.ndarray
        Shell b-values in ms/um^2, shape ``(n_shells,)``.
    big_delta : np.ndarray
        Gradient pulse separation Delta in ms, shape ``(n_shells,)``.
    small_delta : float | np.ndarray
        Gradient pulse duration delta in ms (scalar or array of shape ``(n_shells,)``).
    nb_directions : np.ndarray
        Number of diffusion-encoding directions per shell, shape ``(n_shells,)``.
    """

    name: str
    b: np.ndarray
    big_delta: np.ndarray
    small_delta: float | np.ndarray
    nb_directions: np.ndarray

    def __post_init__(self) -> None:
        b_arr = np.asarray(self.b, dtype=np.float64)
        delta_arr = np.asarray(self.big_delta, dtype=np.float64)
        nb_dir_arr = np.asarray(self.nb_directions, dtype=np.int64)

        if b_arr.ndim != 1 or b_arr.size == 0:
            raise ValueError(f"`b` must be a non-empty 1D array, got shape {b_arr.shape}.")
        if delta_arr.shape != b_arr.shape:
            raise ValueError(f"`big_delta` shape {delta_arr.shape} must match `b` shape {b_arr.shape}.")
        if nb_dir_arr.shape != b_arr.shape:
            raise ValueError(f"`nb_directions` shape {nb_dir_arr.shape} must match `b` shape {b_arr.shape}.")
        if np.any(b_arr < 0):
            raise ValueError("All `b` values must be non-negative.")
        if np.any(delta_arr <= 0):
            raise ValueError("All `big_delta` values must be strictly positive.")
        if np.any(nb_dir_arr <= 0):
            raise ValueError("All `nb_directions` counts must be strictly positive.")

        sd: float | np.ndarray
        if isinstance(self.small_delta, (int, float, np.floating, np.integer)):
            sd = float(self.small_delta)
            if sd <= 0:
                raise ValueError(f"`small_delta` must be strictly positive, got {sd}.")
            if np.any(delta_arr < sd):
                raise ValueError("All `big_delta` values must satisfy big_delta >= small_delta.")
        else:
            sd_arr = np.asarray(self.small_delta, dtype=np.float64)
            if sd_arr.ndim == 0:
                sd = float(sd_arr.item())
                if sd <= 0:
                    raise ValueError(f"`small_delta` must be strictly positive, got {sd}.")
                if np.any(delta_arr < sd):
                    raise ValueError("All `big_delta` values must satisfy big_delta >= small_delta.")
            else:
                if sd_arr.shape != b_arr.shape:
                    raise ValueError(f"`small_delta` shape {sd_arr.shape} must match `b` shape {b_arr.shape}.")
                if np.any(sd_arr <= 0):
                    raise ValueError("All `small_delta` values must be strictly positive.")
                if np.any(delta_arr < sd_arr):
                    raise ValueError("All `big_delta` values must satisfy big_delta >= small_delta.")
                sd = sd_arr

        object.__setattr__(self, "b", b_arr)
        object.__setattr__(self, "big_delta", delta_arr)
        object.__setattr__(self, "small_delta", sd)
        object.__setattr__(self, "nb_directions", nb_dir_arr)

    @property
    def n_shells(self) -> int:
        """Number of ``(b, Delta)`` shells in the protocol."""
        return int(self.b.size)

    @property
    def td(self) -> np.ndarray:
        """Effective diffusion time ``td = Delta - delta / 3`` in ms."""
        return np.asarray(self.big_delta - np.asarray(self.small_delta) / 3.0, dtype=np.float64)

    @property
    def total_directions(self) -> int:
        """Total number of diffusion-weighted volumes across all shells."""
        return int(np.sum(self.nb_directions))

    @property
    def small_delta_array(self) -> np.ndarray:
        """Gradient pulse duration as a 1D array of shape ``(n_shells,)``."""
        if isinstance(self.small_delta, float):
            return np.full(self.n_shells, self.small_delta, dtype=np.float64)
        return np.asarray(self.small_delta, dtype=np.float64)

    def to_acquisition_parameters(self) -> AcquisitionParameters:
        """Convert to a ``graymatter_swissknife`` ``AcquisitionParameters`` object.

        Passes ``big_delta`` (not ``td``) alongside ``small_delta`` so
        ``AcquisitionParameters`` computes ``td = big_delta - small_delta / 3``
        exactly once.
        """
        return AcquisitionParameters(self.b, self.big_delta, self.small_delta)

    def subset(self, mask: np.ndarray | list[bool], *, name: str | None = None) -> Protocol:
        """Return a reduced protocol containing only the selected shells."""
        bool_mask = np.asarray(mask, dtype=bool)
        if bool_mask.shape != (self.n_shells,):
            raise ValueError(f"Mask shape {bool_mask.shape} must match n_shells ({self.n_shells},).")
        if not np.any(bool_mask):
            raise ValueError("Cannot build an empty protocol subset.")
        sd: float | np.ndarray = (
            self.small_delta
            if isinstance(self.small_delta, float)
            else np.asarray(self.small_delta, dtype=np.float64)[bool_mask]
        )
        return Protocol(
            name=name or f"{self.name} ({int(bool_mask.sum())}/{self.n_shells} shells)",
            b=self.b[bool_mask],
            big_delta=self.big_delta[bool_mask],
            small_delta=sd,
            nb_directions=self.nb_directions[bool_mask],
        )

    def scan_time_fraction(self, mask: np.ndarray | list[bool]) -> float:
        """Fraction of total diffusion-weighted directions retained by ``mask``."""
        bool_mask = np.asarray(mask, dtype=bool)
        if bool_mask.shape != (self.n_shells,):
            raise ValueError(f"Mask shape {bool_mask.shape} must match n_shells ({self.n_shells},).")
        return float(np.sum(self.nb_directions[bool_mask]) / self.total_directions)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the protocol to a JSON-compatible dictionary."""
        sd_val: float | list[float] = (
            self.small_delta
            if isinstance(self.small_delta, float)
            else [float(x) for x in np.asarray(self.small_delta)]
        )
        return {
            "name": self.name,
            "b": [float(x) for x in self.b],
            "big_delta": [float(x) for x in self.big_delta],
            "small_delta": sd_val,
            "nb_directions": [int(x) for x in self.nb_directions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Protocol:
        """Construct a ``Protocol`` from a dictionary."""
        return cls(
            name=str(data.get("name", "Custom protocol")),
            b=np.asarray(data["b"], dtype=np.float64),
            big_delta=np.asarray(data["big_delta"], dtype=np.float64),
            small_delta=data["small_delta"],
            nb_directions=np.asarray(data["nb_directions"], dtype=np.int64),
        )

    def to_json(self, path: str | Path) -> Path:
        """Write the protocol definition to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def from_json(cls, path: str | Path) -> Protocol:
        """Load a ``Protocol`` from a JSON file."""
        in_path = Path(path)
        data = json.loads(in_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_csv(cls, path: str | Path, *, name: str | None = None) -> Protocol:
        """Load a ``Protocol`` from a CSV table.

        Expected columns: ``b``, ``big_delta`` (or ``delta``), ``small_delta`` (or ``sdelta``),
        and ``nb_directions`` (or ``n_dir`` / ``directions``).
        """
        in_path = Path(path)
        with in_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"CSV file '{in_path}' has no header row.")
            fields = {f.strip().lower(): f for f in reader.fieldnames}
            b_col = fields.get("b") or fields.get("bval") or fields.get("b_value")
            d_col = fields.get("big_delta") or fields.get("delta")
            sd_col = fields.get("small_delta") or fields.get("sdelta")
            nd_col = fields.get("nb_directions") or fields.get("n_dir") or fields.get("directions")
            if not (b_col and d_col and sd_col and nd_col):
                raise ValueError(
                    f"CSV file '{in_path}' must contain columns for b, big_delta/delta, "
                    f"small_delta/sdelta, and nb_directions/n_dir. Found: {reader.fieldnames}"
                )
            rows = list(reader)

        if not rows:
            raise ValueError(f"CSV file '{in_path}' contains no rows.")

        b_vals = np.array([float(r[b_col]) for r in rows], dtype=np.float64)
        d_vals = np.array([float(r[d_col]) for r in rows], dtype=np.float64)
        sd_vals = np.array([float(r[sd_col]) for r in rows], dtype=np.float64)
        nd_vals = np.array([int(float(r[nd_col])) for r in rows], dtype=np.int64)
        small_delta: float | np.ndarray = float(sd_vals[0]) if np.allclose(sd_vals, sd_vals[0]) else sd_vals
        return cls(
            name=name or in_path.stem,
            b=b_vals,
            big_delta=d_vals,
            small_delta=small_delta,
            nb_directions=nd_vals,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> Protocol:
        """Load a ``Protocol`` from either a ``.json`` or ``.csv`` file."""
        in_path = Path(path)
        suffix = in_path.suffix.lower()
        if suffix == ".json":
            return cls.from_json(in_path)
        if suffix == ".csv":
            return cls.from_csv(in_path)
        raise ValueError(f"Unsupported protocol file format '{suffix}'. Use .json or .csv.")


def connectome2_protocol() -> Protocol:
    """Return the 15-shell Connectome 2.0 protocol from Uhl et al. (Imaging Neuroscience, 2026)."""
    return Protocol(
        name="Connectome 2.0",
        b=np.array([1.0, 2.5, 5.0, 7.35, 1.0, 2.5, 5.0, 7.5, 10.0, 1.0, 2.5, 5.0, 7.5, 10.0, 12.5]),
        big_delta=np.array([12.0, 12.0, 15.0, 20.0, 27.0, 27.0, 27.0, 27.0, 27.0, 45.0, 45.0, 45.0, 45.0, 45.0, 45.0]),
        small_delta=5.0,
        nb_directions=np.array([20, 30, 32, 34, 20, 30, 32, 34, 44, 20, 30, 32, 34, 44, 64]),
    )


def prisma_protocol() -> Protocol:
    """Return the 16-shell Siemens 3T Prisma protocol from Uhl et al. (Imaging Neuroscience, 2025)."""
    return Protocol(
        name="Siemens 3T Prisma",
        b=np.array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 3.2, 4.44, 1.0, 2.0, 3.2, 5.0, 1.0, 2.0, 3.2, 5.0]),
        big_delta=np.array(
            [28.3, 28.3, 36.0, 36.0, 45.0, 45.0, 45.0, 45.0, 55.0, 55.0, 55.0, 55.0, 65.0, 65.0, 65.0, 65.0]
        ),
        small_delta=16.5,
        nb_directions=np.full(16, 20, dtype=np.int64),
    )


_PRESETS = {
    "connectome2": connectome2_protocol,
    "c2": connectome2_protocol,
    "prisma": prisma_protocol,
}


def list_presets() -> list[str]:
    """List canonical built-in protocol preset names."""
    return ["connectome2", "prisma"]


def get_preset_protocol(name: str) -> Protocol:
    """Retrieve a built-in protocol preset by name (``'connectome2'``/``'c2'`` or ``'prisma'``)."""
    key = name.strip().lower()
    if key not in _PRESETS:
        raise ValueError(f"Unknown protocol preset '{name}'. Available presets: {', '.join(list_presets())}.")
    return _PRESETS[key]()
