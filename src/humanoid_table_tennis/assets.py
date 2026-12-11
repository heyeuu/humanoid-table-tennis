"""G1 mesh asset manifest and lazy download helpers."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
G1_DIR = PROJECT_ROOT / "models" / "objects" / "unitree_g1"
ASSETS_DIR = G1_DIR / "assets"
MANIFEST_PATH = G1_DIR / "assets.sha256"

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


def read_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, str]:
    """读取 ``sha256 filename`` 清单。"""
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
                f"资产清单格式错误: {manifest_path}:{line_number} 应为 'sha256 filename'"
            )
        digest, name = parts
        if len(digest) != SHA256_HEX_LENGTH or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError(f"资产清单 SHA256 非法: {manifest_path}:{line_number} {digest!r}")
        if Path(name).name != name:
            raise ValueError(f"资产文件名不能包含目录: {manifest_path}:{line_number} {name!r}")
        if name in entries:
            raise ValueError(f"资产清单重复文件: {manifest_path}:{line_number} {name!r}")
        entries[name] = digest

    if not entries:
        raise ValueError(f"资产清单为空: {manifest_path}")
    return entries


def sha256_file(path: Path) -> str:
    """计算文件 SHA256。"""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_assets(
    asset_dir: Path = ASSETS_DIR,
    manifest_path: Path = MANIFEST_PATH,
) -> list[str]:
    """返回缺失或 hash 不匹配的资产文件名。"""
    manifest = read_manifest(manifest_path)
    invalid: list[str] = []
    for name, expected_digest in manifest.items():
        path = asset_dir / name
        if not path.is_file() or sha256_file(path) != expected_digest:
            invalid.append(name)
    return invalid


def download_asset(
    name: str,
    expected_digest: str,
    destination: Path,
    *,
    url_base: str = UPSTREAM_URL,
    timeout: float = DOWNLOAD_TIMEOUT,
) -> None:
    """下载单个资产，校验后原子写入目标路径。"""
    if Path(name).name != name:
        raise ValueError(f"资产文件名不能包含目录: {name!r}")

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
            is_last_attempt = attempt == DOWNLOAD_ATTEMPTS - 1
            if not is_last_attempt:
                retry_delay = RETRY_BACKOFF_BASE_SECONDS * RETRY_BACKOFF_FACTOR**attempt
                time.sleep(retry_delay)

    if payload is None:
        raise RuntimeError(f"下载 G1 资产失败: {name} ({url})") from last_error

    actual_digest = hashlib.sha256(payload).hexdigest()
    if actual_digest != expected_digest:
        raise ValueError(
            f"G1 资产 SHA256 不匹配: {name} 期望 {expected_digest}，实际 {actual_digest}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(f"{destination.name}.tmp")
    try:
        temporary_path.write_bytes(payload)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def ensure_g1_assets(
    asset_dir: Path = ASSETS_DIR,
    manifest_path: Path = MANIFEST_PATH,
    *,
    force: bool = False,
) -> Path:
    """确保 G1 资产完整；缺失或损坏时按需下载。"""
    manifest = read_manifest(manifest_path)
    asset_dir.mkdir(parents=True, exist_ok=True)

    invalid = list(manifest) if force else verify_assets(asset_dir, manifest_path)

    for name in invalid:
        download_asset(name, manifest[name], asset_dir / name)

    remaining = verify_assets(asset_dir, manifest_path)
    if remaining:
        raise RuntimeError(f"G1 资产校验失败: {', '.join(remaining)}")
    return asset_dir


def main(argv: Sequence[str] | None = None) -> int:
    """CLI：``--check`` 只校验，``--force`` 强制重下。"""
    parser = argparse.ArgumentParser(description="Fetch or verify Unitree G1 mesh assets.")
    parser.add_argument("--check", action="store_true", help="only verify assets, do not download")
    parser.add_argument("--force", action="store_true", help="re-download every asset")
    args = parser.parse_args(argv)

    if args.check:
        invalid = verify_assets()
        if invalid:
            print(f"G1 assets missing or invalid: {', '.join(invalid)}", file=sys.stderr)
            return 1
        print("G1 assets OK")
        return 0

    try:
        ensure_g1_assets(force=args.force)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Failed to prepare G1 assets: {error}", file=sys.stderr)
        return 1
    print(f"G1 assets ready: {ASSETS_DIR}")
    return 0
