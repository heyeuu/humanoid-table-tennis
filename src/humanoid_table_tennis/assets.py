"""Unitree G1 网格资产清单校验与按需下载。"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile

from humanoid_table_tennis.paths import G1_ASSETS_DIR, G1_MANIFEST_PATH

UPSTREAM_COMMIT = "fb36886b3023db08c198264e1e9956ab202c3e3b"
UPSTREAM_URL = (
    "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/"
    f"{UPSTREAM_COMMIT}/unitree_g1/assets"
)

DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_TIMEOUT = 30.0
RETRY_BACKOFF_BASE_SECONDS = 1.0
RETRY_BACKOFF_FACTOR = 2
HASH_CHUNK_SIZE = 1024 * 1024
SHA256_HEX_LENGTH = 64
MANIFEST_FIELD_COUNT = 2


def read_manifest(manifest_path: Path = G1_MANIFEST_PATH) -> dict[str, str]:
    """解析 ``sha256 filename`` 格式的资产清单，返回 ``{文件名: 预期摘要}``。"""
    entries: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != MANIFEST_FIELD_COUNT:
            raise ValueError(
                f"资产清单格式错误：{manifest_path}:{line_number} 应为 'sha256 filename'"
            )
        digest, name = parts
        if len(digest) != SHA256_HEX_LENGTH or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError(f"资产清单 SHA256 非法：{manifest_path}:{line_number} {digest!r}")
        if Path(name).name != name:
            raise ValueError(f"资产文件名不能包含目录：{manifest_path}:{line_number} {name!r}")
        if name in entries:
            raise ValueError(f"资产清单存在重复文件名：{manifest_path}:{line_number} {name!r}")
        entries[name] = digest

    if not entries:
        raise ValueError(f"资产清单为空：{manifest_path}")
    return entries


def sha256_file(path: Path) -> str:
    """按分块方式计算文件的 SHA256 十六进制摘要。"""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _invalid_assets(asset_dir: Path, manifest: dict[str, str]) -> list[str]:
    """按已解析清单检查缺失或 SHA256 不匹配的资产文件。"""
    return [
        name
        for name, expected_digest in manifest.items()
        if not (asset_dir / name).is_file() or sha256_file(asset_dir / name) != expected_digest
    ]


def verify_assets(
    asset_dir: Path = G1_ASSETS_DIR,
    manifest_path: Path = G1_MANIFEST_PATH,
) -> list[str]:
    """返回缺失或 SHA256 不匹配的资产文件名列表。"""
    return _invalid_assets(asset_dir, read_manifest(manifest_path))


def download_asset(
    name: str,
    expected_digest: str,
    destination: Path,
    *,
    url_base: str = UPSTREAM_URL,
    timeout: float = DOWNLOAD_TIMEOUT,
) -> None:
    """下载单个网格资产，校验 SHA256 后原子写入目标路径。"""
    if Path(name).name != name:
        raise ValueError(f"资产文件名不能包含目录：{name!r}")

    url = f"{url_base}/{name}"
    payload: bytes | None = None
    last_error: Exception | None = None
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                payload = response.read()
            break
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = error
            if attempt < DOWNLOAD_ATTEMPTS - 1:
                retry_delay = RETRY_BACKOFF_BASE_SECONDS * RETRY_BACKOFF_FACTOR**attempt
                time.sleep(retry_delay)

    if payload is None:
        raise RuntimeError(f"下载 G1 资产失败：{name} ({url})") from last_error

    actual_digest = hashlib.sha256(payload).hexdigest()
    if actual_digest != expected_digest:
        raise ValueError(
            f"G1 资产 SHA256 不匹配：{name} 期望 {expected_digest}，实际 {actual_digest}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f"{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(payload)
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def ensure_g1_assets(
    asset_dir: Path = G1_ASSETS_DIR,
    manifest_path: Path = G1_MANIFEST_PATH,
    *,
    force: bool = False,
) -> Path:
    """校验 G1 网格资产；缺失、损坏或指定 ``force=True`` 时重新下载。"""
    manifest = read_manifest(manifest_path)
    asset_dir.mkdir(parents=True, exist_ok=True)

    invalid = list(manifest) if force else _invalid_assets(asset_dir, manifest)
    for name in invalid:
        download_asset(name, manifest[name], asset_dir / name)

    remaining = _invalid_assets(asset_dir, manifest)
    if remaining:
        raise RuntimeError(f"G1 资产校验失败：{', '.join(remaining)}")
    return asset_dir


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：``--check`` 仅校验，``--force`` 强制重新下载。"""
    parser = argparse.ArgumentParser(description="下载或校验 Unitree G1 网格资产。")
    parser.add_argument("--check", action="store_true", help="仅校验资产完整性，不执行下载")
    parser.add_argument("--force", action="store_true", help="强制重新下载清单内全部资产")
    args = parser.parse_args(argv)

    if args.check:
        invalid = verify_assets()
        if invalid:
            print(f"G1 资产缺失或损坏：{', '.join(invalid)}", file=sys.stderr)
            return 1
        print("G1 资产校验通过")
        return 0

    try:
        ensure_g1_assets(force=args.force)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"准备 G1 资产失败：{error}", file=sys.stderr)
        return 1
    print(f"G1 资产已就绪：{G1_ASSETS_DIR}")
    return 0
