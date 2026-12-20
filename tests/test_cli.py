# SPDX-FileCopyrightText: 2025-present Quentin Uhl <quentin.uhl@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for the `xai-dmri` CLI."""

from __future__ import annotations

from pathlib import Path

import pytest

from xai_dmri_opt.cli import main


def test_cli_presets(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["presets"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "connectome2" in out
    assert "prisma" in out


def test_cli_fim(tmp_path: Path) -> None:
    out_dir = tmp_path / "fim_out"
    rc = main(
        [
            "fim",
            "--preset",
            "connectome2",
            "--model",
            "Nexi",
            "--sigma",
            "0.02",
            "--num-samples",
            "150",
            "--n-jobs",
            "1",
            "--n-keep",
            "8",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "fim_results.json").exists()
    assert (out_dir / "fim_top_8_protocol.json").exists()
    assert (out_dir / "fim_protocol_ranking.png").exists()
    assert (out_dir / "fim_det_curve.png").exists()


def test_cli_xai(tmp_path: Path) -> None:
    out_dir = tmp_path / "xai_out"
    rc = main(
        [
            "xai",
            "--preset",
            "prisma",
            "--model",
            "Nexi",
            "--noise",
            "gaussian",
            "--sigma",
            "0.02",
            "--num-samples",
            "250",
            "--n-estimators",
            "8",
            "--max-depth",
            "3",
            "--device",
            "cpu",
            "--n-jobs",
            "2",
            "--shap-samples",
            "25",
            "--n-keep",
            "8",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "xai_results.json").exists()
    assert (out_dir / "xai_top_8_protocol.json").exists()
    assert (out_dir / "xai_protocol_ranking.png").exists()
    assert (out_dir / "xai_rmse_curve.png").exists()
