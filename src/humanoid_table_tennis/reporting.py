"""通用实验元数据采集与时间戳 JSON 报告原子写入。"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from humanoid_table_tennis.paths import OUTPUTS_DIR, PROJECT_ROOT


def git_info(project_root: Path = PROJECT_ROOT) -> dict[str, str | bool | None]:
    """查询仓库当前 HEAD 提交与工作区脏状态；不可用时返回 ``None`` 字段。"""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return {"commit": None, "dirty": None}
    return {
        "commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def write_json_report(
    prefix: str,
    payload: Mapping[str, object],
    output_dir: Path = OUTPUTS_DIR,
) -> Path:
    """将 JSON 报告原子写入 ``output_dir / f"{prefix}_{timestamp}.json"``。"""
    if (
        not prefix
        or prefix.strip() != prefix
        or Path(prefix).name != prefix
        or prefix in {".", ".."}
    ):
        raise ValueError(f"报告文件前缀非法：{prefix!r}")

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = output_dir / f"{prefix}_{timestamp}.json"
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output_dir,
            prefix=f"{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path
