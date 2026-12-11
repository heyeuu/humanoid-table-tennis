"""参数化对象生成脚本的校验与几何一致性测试。"""

import mujoco
import pytest
from models import generate_objects as generator

from humanoid_table_tennis.config import BallConfig, TableConfig


def test_table_constants_match_config() -> None:
    config = TableConfig()

    assert config.length == pytest.approx(generator.TABLE_LENGTH)
    assert config.width == pytest.approx(generator.TABLE_WIDTH)
    assert config.surface_height == pytest.approx(generator.TABLETOP_HEIGHT)
    assert config.top_thickness == pytest.approx(generator.TABLETOP_THICKNESS)
    assert config.net_height == pytest.approx(generator.NET_HEIGHT)
    assert config.net_side_overhang == pytest.approx(generator.NET_SIDE_OVERHANG)


def test_generated_table_matches_config() -> None:
    config = TableConfig()
    model = mujoco.MjModel.from_xml_string(generator.build_table_xml())

    tabletop = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop")
    net = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "net")
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "table_center")

    assert model.nq == 0
    assert model.nlight == 0
    assert tabletop >= 0
    assert net >= 0
    assert site >= 0
    assert model.geom_size[tabletop].tolist()[0] == pytest.approx(config.half_length)
    assert model.geom_size[tabletop].tolist()[1] == pytest.approx(config.half_width)
    assert model.site_pos[site].tolist() == pytest.approx([0.0, 0.0, config.surface_height])


def test_generated_ball_matches_config() -> None:
    config = BallConfig()
    model = mujoco.MjModel.from_xml_string(generator.build_ball_xml(config))
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")

    assert model.nq == 7
    assert ball >= 0
    assert geom >= 0
    assert model.geom_size[geom].tolist()[0] == pytest.approx(config.radius)
    assert model.body_mass[ball] == pytest.approx(config.mass)


def test_generated_ball_uses_custom_config() -> None:
    config = BallConfig(radius=0.025, mass=0.003)
    model = mujoco.MjModel.from_xml_string(generator.build_ball_xml(config))
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")

    assert model.geom_size[geom].tolist()[0] == pytest.approx(0.025)
    assert model.body_mass[ball] == pytest.approx(0.003)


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
        generator.build_table_xml()

    message = str(exc_info.value)
    assert name in message
    assert repr(value) in message


@pytest.mark.parametrize("height", [float("inf"), 0.01])
def test_rejects_invalid_tabletop_height(monkeypatch: pytest.MonkeyPatch, height: float) -> None:
    monkeypatch.setattr(generator, "TABLETOP_HEIGHT", height)

    with pytest.raises(ValueError) as exc_info:
        generator.build_table_xml()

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
        generator.build_table_xml()

    message = str(exc_info.value)
    assert name in message
    assert repr(value) in message


def test_rejects_invalid_leg_position(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generator, "TABLE_LEG_WIDTH", 3.0)

    with pytest.raises(ValueError) as exc_info:
        generator.build_table_xml()

    message = str(exc_info.value)
    assert "桌腿位置不合法" in message
    assert "leg_half_width=1.5" in message
    assert "leg_x=1.0" in message
    assert "TABLE_LEG_END_INSET" in message
