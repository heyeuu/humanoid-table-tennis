"""通用实验元数据采集与 JSON 报告写入测试。"""

import json
import subprocess
from pathlib import Path

import pytest

from humanoid_table_tennis import reporting


def test_git_info_returns_commit_and_dirty_flags() -> None:
    info = reporting.git_info()

    assert set(info) == {"commit", "dirty"}
    assert info["commit"] is None or isinstance(info["commit"], str)
    assert info["dirty"] is None or isinstance(info["dirty"], bool)


def test_git_info_handles_git_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(
        args: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture_output, text, check
        return subprocess.CompletedProcess(args, returncode=128, stdout="", stderr="not a repo")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert reporting.git_info(tmp_path) == {"commit": None, "dirty": None}


def test_git_info_handles_missing_git_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_git(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        del args, kwargs
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing_git)

    assert reporting.git_info(tmp_path) == {"commit": None, "dirty": None}


def test_write_json_report_writes_atomically(tmp_path: Path) -> None:
    output_dir = tmp_path / "reports"
    payload = {"metric": 0.876, "label": "球台校准"}

    path = reporting.write_json_report("calibration_table", payload, output_dir=output_dir)

    assert path.parent == output_dir
    assert path.name.startswith("calibration_table_")
    assert path.suffix == ".json"
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert list(output_dir.glob("*.tmp")) == []


@pytest.mark.parametrize("prefix", ["", " ", " a", "a/b", "../escape", ".", ".."])
def test_write_json_report_rejects_invalid_prefix(tmp_path: Path, prefix: str) -> None:
    with pytest.raises(ValueError, match="报告文件前缀非法"):
        reporting.write_json_report(prefix, {"ok": True}, output_dir=tmp_path)
