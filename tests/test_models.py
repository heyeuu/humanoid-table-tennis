"""球台与乒乓球 MJCF 对象模型及生成脚本测试。"""

import mujoco
import pytest
from models import generate_objects as generator

from humanoid_table_tennis.config import BallConfig, TableConfig
from humanoid_table_tennis.paths import BALL_MODEL_PATH, TABLE_MODEL_PATH
from humanoid_table_tennis.simulation.scene import (
    BALL_GEOM,
    BALL_JOINT,
    TABLETOP_GEOM,
    require_id,
)

EXPECTED_TABLE_GEOMS = {
    TABLETOP_GEOM,
    "table_leg_near_left",
    "table_leg_near_right",
    "table_leg_far_left",
    "table_leg_far_right",
    "net",
    "table_frame_x",
    "table_frame_y",
    "table_frame_z",
}


def test_checked_in_xml_files_match_generator() -> None:
    assert TABLE_MODEL_PATH.read_text(encoding="utf-8") == generator.build_table_xml()
    assert BALL_MODEL_PATH.read_text(encoding="utf-8") == generator.build_ball_xml()


def test_table_model_matches_config() -> None:
    config = TableConfig()
    model = mujoco.MjModel.from_xml_path(str(TABLE_MODEL_PATH))

    assert model.nq == 0
    assert model.ngeom == len(EXPECTED_TABLE_GEOMS)
    assert model.nsite == 1
    assert model.nlight == 0
    for name in EXPECTED_TABLE_GEOMS:
        assert require_id(model, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0

    site = require_id(model, mujoco.mjtObj.mjOBJ_SITE, "table_center")
    assert model.site_pos[site].tolist() == pytest.approx([0.0, 0.0, config.surface_height])

    tabletop = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, TABLETOP_GEOM)
    size = model.geom_size[tabletop].tolist()
    pos = model.geom_pos[tabletop].tolist()
    assert size == pytest.approx(
        [config.half_length, config.half_width, config.top_thickness / 2.0]
    )
    assert pos[2] + size[2] == pytest.approx(config.surface_height)
    assert model.geom_friction[tabletop].tolist()[0] == pytest.approx(config.surface_friction)

    net = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, "net")
    net_size = model.geom_size[net].tolist()
    net_pos = model.geom_pos[net].tolist()
    assert net_size[1] == pytest.approx(config.half_width + config.net_side_overhang)
    assert net_pos[2] + net_size[2] == pytest.approx(config.surface_height + config.net_height)


def test_ball_model_matches_config() -> None:
    config = BallConfig()
    model = mujoco.MjModel.from_xml_path(str(BALL_MODEL_PATH))
    body = require_id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    joint = require_id(model, mujoco.mjtObj.mjOBJ_JOINT, BALL_JOINT)
    geom = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)

    assert model.nq == 7
    assert model.nbody == 2
    assert model.ngeom == 1
    assert model.nlight == 0
    assert model.nkey == 0
    assert joint >= 0
    assert model.geom_size[geom].tolist()[0] == pytest.approx(config.radius)
    assert model.body_mass[body] == pytest.approx(config.mass)
    assert model.body_inertia[body].tolist() == pytest.approx([config.moment_of_inertia] * 3)
    assert model.geom_fluid[geom].tolist()[0] == pytest.approx(1.0)
    assert model.geom_fluid[geom].tolist()[1:6] == pytest.approx(config.fluid_coefficients)


def test_generators_apply_custom_configs() -> None:
    table_cfg = TableConfig(length=3.0, width=1.6, surface_height=0.80, surface_friction=0.32)
    table_model = mujoco.MjModel.from_xml_string(generator.build_table_xml(table_cfg))
    tabletop = require_id(table_model, mujoco.mjtObj.mjOBJ_GEOM, TABLETOP_GEOM)
    assert table_model.geom_size[tabletop].tolist()[:2] == pytest.approx([1.5, 0.8])
    assert table_model.geom_friction[tabletop].tolist()[0] == pytest.approx(0.32)

    ball_cfg = BallConfig(radius=0.025, mass=0.003)
    ball_model = mujoco.MjModel.from_xml_string(generator.build_ball_xml(ball_cfg))
    ball = require_id(ball_model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    geom = require_id(ball_model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)
    assert ball_model.geom_size[geom].tolist()[0] == pytest.approx(0.025)
    assert ball_model.body_mass[ball] == pytest.approx(0.003)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("TABLE_LEG_WIDTH", -1.0),
        ("TABLE_LEG_WIDTH", 0.0),
        ("TABLE_LEG_WIDTH", float("nan")),
        ("TABLE_LEG_WIDTH", True),
        ("NET_THICKNESS", float("inf")),
        ("TABLE_LEG_END_INSET", -0.1),
        ("TABLE_LEG_END_INSET", float("nan")),
        ("TABLE_LEG_SIDE_INSET", float("inf")),
        ("TABLE_LEG_SIDE_INSET", False),
    ],
)
def test_rejects_invalid_table_structural_constants(
    monkeypatch: pytest.MonkeyPatch, name: str, value: object
) -> None:
    monkeypatch.setattr(generator, name, value)

    with pytest.raises(ValueError) as exc_info:
        generator.build_table_xml()

    message = str(exc_info.value)
    assert name in message
    assert repr(value) in message


def test_rejects_invalid_leg_position(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generator, "TABLE_LEG_WIDTH", 3.0)

    with pytest.raises(ValueError, match="桌腿位置超出桌板范围"):
        generator.build_table_xml()
