"""ITTF 标准球对象的编译与参数测试。"""

from pathlib import Path

import mujoco
import pytest

from humanoid_table_tennis.config import BallConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BALL_MODEL_PATH = PROJECT_ROOT / "models" / "objects" / "table_tennis_ball.xml"


@pytest.fixture(scope="module")
def ball_model() -> mujoco.MjModel:
    """编译球对象，供本模块的测试复用。"""
    return mujoco.MjModel.from_xml_path(str(BALL_MODEL_PATH))


def test_ball_model_compiles(ball_model: mujoco.MjModel) -> None:
    assert ball_model.nq == 7
    assert ball_model.nbody == 2
    assert ball_model.ngeom == 1
    assert ball_model.nlight == 0
    assert ball_model.nkey == 0


def test_ball_matches_ittf_config(ball_model: mujoco.MjModel) -> None:
    config = BallConfig()
    body = mujoco.mj_name2id(ball_model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    joint = mujoco.mj_name2id(ball_model, mujoco.mjtObj.mjOBJ_JOINT, "ball_freejoint")
    geom = mujoco.mj_name2id(ball_model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")

    assert body >= 0
    assert joint >= 0
    assert geom >= 0
    assert ball_model.geom_size[geom].tolist()[0] == pytest.approx(config.radius)
    assert ball_model.body_mass[body] == pytest.approx(config.mass)
