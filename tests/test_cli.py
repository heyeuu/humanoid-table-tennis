"""统一命令行入口（play / fetch-assets / calibrate）测试。"""

import json
from pathlib import Path

import pytest

from humanoid_table_tennis import assets, cli, viewer
from humanoid_table_tennis.paths import G1_ASSETS_DIR


def test_cli_play_dispatch_and_unknown_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def fake_run_viewer() -> int:
        nonlocal called
        called = True
        return 0

    monkeypatch.setattr(viewer, "run_viewer", fake_run_viewer)

    assert cli.main(["play"]) == 0
    assert called

    with pytest.raises(SystemExit):
        cli.main(["play", "--unknown"])


def test_cli_fetch_assets_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(assets, "verify_assets", lambda: [])
    assert cli.main(["fetch-assets", "--check"]) == 0

    monkeypatch.setattr(assets, "verify_assets", lambda: ["pelvis.STL"])
    assert cli.main(["fetch-assets", "--check"]) == 1

    def fake_ensure(*, force: bool) -> Path:
        assert force is False
        return G1_ASSETS_DIR

    monkeypatch.setattr(assets, "ensure_g1_assets", fake_ensure)
    assert cli.main(["fetch-assets"]) == 0

    def fail_ensure(*, force: bool) -> Path:
        assert force is True
        raise RuntimeError("offline")

    monkeypatch.setattr(assets, "ensure_g1_assets", fail_ensure)
    assert cli.main(["fetch-assets", "--force"]) == 1


def test_cli_calibrate_subcommands_and_error_handling(g1_assets: None, tmp_path: Path) -> None:
    assert cli.main(["calibrate", "table", "--damping", "65.0", "--output-dir", str(tmp_path)]) == 0
    assert (
        cli.main(
            [
                "calibrate",
                "racket",
                "--damping",
                "200.0",
                "--speed",
                "5.0",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert cli.main(["calibrate", "ball", "--speed", "5.0", "--output-dir", str(tmp_path)]) == 0

    for prefix in ("calibration_table_", "calibration_racket_", "validation_ball_"):
        reports = list(tmp_path.glob(f"{prefix}*.json"))
        assert len(reports) == 1
        payload = json.loads(reports[0].read_text(encoding="utf-8"))
        assert "git" in payload and "results" in payload

    assert cli.main(["calibrate", "ball", "--speed", "-1.0", "--output-dir", str(tmp_path)]) == 1
