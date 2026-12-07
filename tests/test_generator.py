"""静态球场生成脚本的参数校验测试。"""

import pytest
from models import generate_table_tennis_scene as generator


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("TABLE_LENGTH", float("nan")),
        ("TABLE_WIDTH", float("inf")),
        ("TABLETOP_THICKNESS", 0.0),
        ("TABLE_LEG_WIDTH", -1.0),
        ("NET_HEIGHT", float("nan")),
        ("NET_THICKNESS", float("inf")),
    ],
)
def test_rejects_invalid_positive_size(
    monkeypatch: pytest.MonkeyPatch, name: str, value: float
) -> None:
    monkeypatch.setattr(generator, name, value)

    with pytest.raises(ValueError) as exc_info:
        generator.build_scene_xml()

    message = str(exc_info.value)
    assert name in message
    assert repr(value) in message


@pytest.mark.parametrize("height", [float("inf"), 0.01])
def test_rejects_invalid_tabletop_height(monkeypatch: pytest.MonkeyPatch, height: float) -> None:
    monkeypatch.setattr(generator, "TABLETOP_HEIGHT", height)

    with pytest.raises(ValueError) as exc_info:
        generator.build_scene_xml()

    message = str(exc_info.value)
    assert "TABLETOP_HEIGHT" in message
    assert "TABLETOP_THICKNESS" in message
    assert repr(height) in message


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("NET_SIDE_OVERHANG", -0.1),
        ("TABLE_LEG_END_INSET", float("nan")),
        ("TABLE_LEG_SIDE_INSET", float("inf")),
    ],
)
def test_rejects_invalid_non_negative_size(
    monkeypatch: pytest.MonkeyPatch, name: str, value: float
) -> None:
    monkeypatch.setattr(generator, name, value)

    with pytest.raises(ValueError) as exc_info:
        generator.build_scene_xml()

    message = str(exc_info.value)
    assert name in message
    assert repr(value) in message


def test_rejects_invalid_leg_position(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generator, "TABLE_LEG_WIDTH", 3.0)

    with pytest.raises(ValueError) as exc_info:
        generator.build_scene_xml()

    message = str(exc_info.value)
    assert "桌腿位置不合法" in message
    assert "leg_half_width=1.5" in message
    assert "leg_x=1.0" in message
    assert "TABLE_LEG_END_INSET" in message
