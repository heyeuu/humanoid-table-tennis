"""G1 资产清单、校验和惰性下载的测试。"""

import hashlib
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from types import TracebackType

import pytest

from humanoid_table_tennis import assets
from humanoid_table_tennis.paths import G1_ASSETS_DIR, G1_DIR, G1_MODEL_PATH

RACKET_MESHES = (
    "racket/racket_base.stl",
    "racket/racket_handle_top.stl",
    "racket/racket_handle_bottom.stl",
    "racket/racket_rubber_red.stl",
    "racket/racket_rubber_black.stl",
)


def write_manifest(path: Path, entries: dict[str, bytes]) -> None:
    """写入测试用 manifest。"""
    lines = [f"{hashlib.sha256(payload).hexdigest()}  {name}" for name, payload in entries.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_manifest_matches_g1_mesh_files() -> None:
    manifest = assets.read_manifest()
    tree = ET.parse(G1_MODEL_PATH)
    mesh_files = [element.attrib["file"] for element in tree.getroot().iter("mesh")]
    upstream_files = [path for path in mesh_files if path.startswith("assets/")]

    assert len(manifest) == 35
    assert set(manifest) == {Path(path).name for path in upstream_files}
    assert set(RACKET_MESHES) <= set(mesh_files)


def test_racket_mesh_files_are_present() -> None:
    for name in RACKET_MESHES:
        assert (G1_DIR / name).is_file()


@pytest.mark.parametrize(
    "content",
    [
        "",
        "one-field\n",
        "not-a-hash  pelvis.STL\n",
        "a" * 64 + "  ../pelvis.STL\n",
        "a" * 64 + "  pelvis.STL\n" + "b" * 64 + "  pelvis.STL\n",
    ],
)
def test_rejects_invalid_manifest(tmp_path: Path, content: str) -> None:
    manifest_path = tmp_path / "assets.sha256"
    manifest_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        assets.read_manifest(manifest_path)


def test_verify_assets_reports_missing_and_corrupt(tmp_path: Path) -> None:
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    manifest_path = tmp_path / "assets.sha256"
    write_manifest(
        manifest_path,
        {
            "good.STL": b"good",
            "missing.STL": b"missing",
            "corrupt.STL": b"expected",
        },
    )
    (asset_dir / "good.STL").write_bytes(b"good")
    (asset_dir / "corrupt.STL").write_bytes(b"wrong")

    invalid = assets.verify_assets(asset_dir, manifest_path)

    assert set(invalid) == {"missing.STL", "corrupt.STL"}


def test_ensure_skips_download_when_assets_are_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    manifest_path = tmp_path / "assets.sha256"
    write_manifest(manifest_path, {"pelvis.STL": b"pelvis"})
    (asset_dir / "pelvis.STL").write_bytes(b"pelvis")

    def fail_download(*args: object, **kwargs: object) -> None:
        raise AssertionError("download should not be called")

    monkeypatch.setattr(assets, "download_asset", fail_download)

    assert assets.ensure_g1_assets(asset_dir, manifest_path) == asset_dir


def test_ensure_downloads_missing_asset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asset_dir = tmp_path / "assets"
    manifest_path = tmp_path / "assets.sha256"
    write_manifest(manifest_path, {"pelvis.STL": b"pelvis"})

    def fake_download(name: str, expected_digest: str, destination: Path) -> None:
        assert name == "pelvis.STL"
        assert expected_digest == hashlib.sha256(b"pelvis").hexdigest()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"pelvis")

    monkeypatch.setattr(assets, "download_asset", fake_download)

    assets.ensure_g1_assets(asset_dir, manifest_path)

    assert (asset_dir / "pelvis.STL").read_bytes() == b"pelvis"


def test_ensure_rejects_bad_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asset_dir = tmp_path / "assets"
    manifest_path = tmp_path / "assets.sha256"
    write_manifest(manifest_path, {"pelvis.STL": b"pelvis"})

    def fake_download(name: str, expected_digest: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"wrong")

    monkeypatch.setattr(assets, "download_asset", fake_download)

    with pytest.raises(RuntimeError, match="校验失败"):
        assets.ensure_g1_assets(asset_dir, manifest_path)


def test_ensure_force_redownloads_present_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    manifest_path = tmp_path / "assets.sha256"
    write_manifest(manifest_path, {"pelvis.STL": b"pelvis"})
    (asset_dir / "pelvis.STL").write_bytes(b"pelvis")
    called = False

    def fake_download(name: str, expected_digest: str, destination: Path) -> None:
        nonlocal called
        called = True
        destination.write_bytes(b"pelvis")

    monkeypatch.setattr(assets, "download_asset", fake_download)

    assets.ensure_g1_assets(asset_dir, manifest_path, force=True)

    assert called


def test_main_check_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(assets, "verify_assets", lambda: [])

    assert assets.main(["--check"]) == 0


def test_main_check_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(assets, "verify_assets", lambda: ["pelvis.STL"])

    assert assets.main(["--check"]) == 1


def test_main_prepares_assets(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_ensure(*, force: bool) -> Path:
        assert force is False
        return G1_ASSETS_DIR

    monkeypatch.setattr(assets, "ensure_g1_assets", fake_ensure)

    assert assets.main([]) == 0


def test_main_reports_prepare_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_ensure(*, force: bool) -> Path:
        raise RuntimeError("offline")

    monkeypatch.setattr(assets, "ensure_g1_assets", fake_ensure)

    assert assets.main(["--force"]) == 1


class FakeResponse:
    """模拟 urllib 响应。"""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


def test_download_asset_verifies_and_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"pelvis"
    digest = hashlib.sha256(payload).hexdigest()

    def fake_urlopen(url: str, timeout: float) -> FakeResponse:
        assert url.endswith("/pelvis.STL")
        assert timeout > 0
        return FakeResponse(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    destination = tmp_path / "assets" / "pelvis.STL"

    assets.download_asset("pelvis.STL", digest, destination)

    assert destination.read_bytes() == payload
    assert list((tmp_path / "assets").glob("*.tmp")) == []


def test_download_asset_rejects_wrong_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(url: str, timeout: float) -> FakeResponse:
        return FakeResponse(b"wrong")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(ValueError, match="SHA256"):
        assets.download_asset(
            "pelvis.STL",
            hashlib.sha256(b"expected").hexdigest(),
            tmp_path / "pelvis.STL",
        )


def test_download_asset_retries_network_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_urlopen(url: str, timeout: float) -> FakeResponse:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", fail_urlopen)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    with pytest.raises(RuntimeError, match="下载 G1 资产失败"):
        assets.download_asset("pelvis.STL", "a" * 64, tmp_path / "pelvis.STL")


def test_download_asset_rejects_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="目录"):
        assets.download_asset("../pelvis.STL", "a" * 64, tmp_path / "pelvis.STL")
