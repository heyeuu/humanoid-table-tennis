"""静态球场的编译与几何一致性测试。"""

from pathlib import Path

import mujoco
import pytest

import humanoid_table_tennis
from humanoid_table_tennis.config import TableConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_SCENE_PATH = PROJECT_ROOT / "models" / "table_tennis_scene.xml"

EXPECTED_GEOMS = {
    "ground",
    "tabletop",
    "table_leg_near_left",
    "table_leg_near_right",
    "table_leg_far_left",
    "table_leg_far_right",
    "net",
    "table_frame_x",
    "table_frame_y",
    "table_frame_z",
}


@pytest.fixture(scope="module")
def table_model() -> mujoco.MjModel:
    """编译静态球场，供本模块的测试复用。"""
    return mujoco.MjModel.from_xml_path(str(TABLE_SCENE_PATH))


def geom_id(model: mujoco.MjModel, name: str) -> int:
    """按名称查找 geom，找不到时立即失败。"""
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert geom >= 0, f"场景中缺少 geom: {name!r}"
    return geom


def test_table_scene_compiles(table_model: mujoco.MjModel) -> None:
    assert table_model.nq == 0
    assert table_model.ngeom == len(EXPECTED_GEOMS)
    assert table_model.nsite == 1
    assert table_model.nlight == 2


def test_lights_exist(table_model: mujoco.MjModel) -> None:
    for name in ("key_light", "fill_light"):
        assert mujoco.mj_name2id(table_model, mujoco.mjtObj.mjOBJ_LIGHT, name) >= 0, (
            f"场景中缺少 light: {name!r}"
        )


def test_all_expected_geoms_exist(table_model: mujoco.MjModel) -> None:
    for name in EXPECTED_GEOMS:
        assert geom_id(table_model, name) >= 0


def test_table_center_site_matches_config(table_model: mujoco.MjModel) -> None:
    config = TableConfig()
    site = mujoco.mj_name2id(table_model, mujoco.mjtObj.mjOBJ_SITE, "table_center")

    assert site >= 0, "场景中缺少 site: 'table_center'"
    assert table_model.site_pos[site].tolist() == pytest.approx([0.0, 0.0, config.surface_height])


def test_tabletop_matches_config(table_model: mujoco.MjModel) -> None:
    config = TableConfig()
    tabletop = geom_id(table_model, "tabletop")
    size = table_model.geom_size[tabletop].tolist()
    position = table_model.geom_pos[tabletop].tolist()

    assert size[0] == pytest.approx(config.half_length)
    assert size[1] == pytest.approx(config.half_width)
    assert size[2] == pytest.approx(config.top_thickness / 2.0)
    assert position[2] + size[2] == pytest.approx(config.surface_height)


def test_net_matches_config(table_model: mujoco.MjModel) -> None:
    config = TableConfig()
    net = geom_id(table_model, "net")
    size = table_model.geom_size[net].tolist()
    position = table_model.geom_pos[net].tolist()

    assert size[1] == pytest.approx(config.half_width + config.net_side_overhang)
    assert position[2] + size[2] == pytest.approx(config.surface_height + config.net_height)


def test_package_is_importable() -> None:
    assert humanoid_table_tennis.__doc__
