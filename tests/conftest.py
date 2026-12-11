"""Pytest fixtures shared by model-dependent tests."""

import pytest

from humanoid_table_tennis.assets import ensure_g1_assets


@pytest.fixture(scope="session")
def g1_assets() -> None:
    """确保 G1 网格存在；只在需要 G1 的测试中使用。"""
    ensure_g1_assets()
