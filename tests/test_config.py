"""``TableConfig`` 的运行时校验测试。"""

import pytest
from pydantic import ValidationError

from humanoid_table_tennis.config import TableConfig


def test_default_geometry_matches_ittf_table() -> None:
    config = TableConfig()

    assert config.length == pytest.approx(2.74)
    assert config.width == pytest.approx(1.525)
    assert config.surface_height == pytest.approx(0.76)
    assert config.top_thickness == pytest.approx(0.025)
    assert config.net_height == pytest.approx(0.1525)
    assert config.net_side_overhang == pytest.approx(0.1525)
    assert config.half_length == pytest.approx(1.37)
    assert config.half_width == pytest.approx(0.7625)
    assert config.hit_plane_x == pytest.approx(-1.37)


def test_derived_geometry_follows_length() -> None:
    config = TableConfig(length=2.0)

    assert config.half_length == pytest.approx(1.0)
    assert config.hit_plane_x == pytest.approx(-1.0)


def test_rejects_non_positive_dimension() -> None:
    with pytest.raises(ValidationError):
        TableConfig(length=0.0)


def test_rejects_tabletop_thicker_than_height() -> None:
    with pytest.raises(ValidationError):
        TableConfig(top_thickness=1.0)


def test_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        TableConfig.model_validate({"unknown": 1})
