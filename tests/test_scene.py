"""组合场景的编译、对象挂载与预览状态测试。"""

import math
from pathlib import Path

import mujoco
import pytest

import humanoid_table_tennis
from humanoid_table_tennis.config import BallConfig, RacketConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = PROJECT_ROOT / "models" / "scenes" / "table_tennis.xml"

G1_JOINTS = {
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
}


@pytest.fixture(scope="module")
def scene_model(g1_assets: None) -> mujoco.MjModel:
    """编译组合场景，供本模块的测试复用。"""
    return mujoco.MjModel.from_xml_path(str(SCENE_PATH))


def object_id(model: mujoco.MjModel, object_type: int, name: str) -> int:
    """按名称查找对象，找不到时立即失败。"""
    object_id = mujoco.mj_name2id(model, object_type, name)
    assert object_id >= 0, f"场景中缺少对象: {name!r}"
    return object_id


def test_scene_compiles_with_expected_dofs(scene_model: mujoco.MjModel) -> None:
    assert scene_model.nq == 43
    assert scene_model.nv == 41
    assert scene_model.njnt == 31
    assert scene_model.nu == 0
    assert scene_model.nkey == 1


def test_g1_object_compiles_standalone(g1_assets: None) -> None:
    model = mujoco.MjModel.from_xml_path(
        str(SCENE_PATH.parents[1] / "objects" / "unitree_g1" / "g1_with_racket.xml")
    )

    assert model.nq == 36
    assert model.nu == 0
    assert object_id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm") >= 0
    assert object_id(model, mujoco.mjtObj.mjOBJ_BODY, "racket") >= 0


def test_scene_environment_is_preserved(scene_model: mujoco.MjModel) -> None:
    assert object_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "ground") >= 0
    for name in ("key_light", "fill_light"):
        assert object_id(scene_model, mujoco.mjtObj.mjOBJ_LIGHT, name) >= 0


def test_g1_joints_and_palm_site_exist(scene_model: mujoco.MjModel) -> None:
    for name in G1_JOINTS:
        assert object_id(scene_model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
    assert object_id(scene_model, mujoco.mjtObj.mjOBJ_SITE, "right_palm") >= 0


def test_racket_is_attached_to_right_wrist(scene_model: mujoco.MjModel) -> None:
    config = RacketConfig()
    racket = object_id(scene_model, mujoco.mjtObj.mjOBJ_BODY, "racket")
    wrist = object_id(scene_model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    center = object_id(scene_model, mujoco.mjtObj.mjOBJ_SITE, "racket_center")

    assert scene_model.body_parentid[racket] == wrist
    assert scene_model.body_pos[racket].tolist() == pytest.approx([0.085, 0.02, -0.04])
    assert scene_model.body_mass[racket] == pytest.approx(config.total_mass)
    assert scene_model.site_pos[center].tolist()[0] == pytest.approx(config.center_distance)
    for name in (
        "racket_base",
        "racket_handle_top",
        "racket_handle_bottom",
        "racket_rubber_red",
        "racket_rubber_black",
    ):
        assert object_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0


def test_racket_parts_are_symmetric(scene_model: mujoco.MjModel) -> None:
    handle_top = object_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "racket_handle_top")
    handle_bottom = object_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "racket_handle_bottom")
    rubber_red = object_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "racket_rubber_red")
    rubber_black = object_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "racket_rubber_black")

    assert scene_model.geom_pos[handle_top].tolist()[1] == pytest.approx(
        -scene_model.geom_pos[handle_bottom].tolist()[1]
    )
    assert scene_model.geom_pos[rubber_red].tolist()[1] == pytest.approx(
        -scene_model.geom_pos[rubber_black].tolist()[1]
    )


def test_ball_is_a_free_body(scene_model: mujoco.MjModel) -> None:
    config = BallConfig()
    ball = object_id(scene_model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    joint = object_id(scene_model, mujoco.mjtObj.mjOBJ_JOINT, "ball_freejoint")
    geom = object_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")

    assert scene_model.jnt_qposadr[joint] == 36
    assert scene_model.geom_size[geom].tolist()[0] == pytest.approx(config.radius)
    assert scene_model.body_mass[ball] == pytest.approx(config.mass)


def test_preview_keyframe_is_a_complete_finite_state(scene_model: mujoco.MjModel) -> None:
    key = object_id(scene_model, mujoco.mjtObj.mjOBJ_KEY, "preview")
    data = mujoco.MjData(scene_model)

    assert scene_model.key_qpos[key].shape == (scene_model.nq,)
    mujoco.mj_resetDataKeyframe(scene_model, data, key)
    mujoco.mj_forward(scene_model, data)

    assert data.time == pytest.approx(0.0)
    assert all(math.isfinite(value) for value in data.qpos.tolist())
    assert all(math.isfinite(value) for value in data.site_xpos.ravel().tolist())
    assert data.qpos[0:3].tolist() == pytest.approx([-1.77, 0.0, 0.79])
    assert data.qpos[3:7].tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert data.qpos[36:39].tolist() == pytest.approx([-1.37, -0.05, 0.95])
    assert data.qpos[39:43].tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0])

    racket = object_id(scene_model, mujoco.mjtObj.mjOBJ_BODY, "racket")
    center = object_id(scene_model, mujoco.mjtObj.mjOBJ_SITE, "racket_center")
    distance = math.dist(data.xpos[racket].tolist(), data.site_xpos[center].tolist())
    assert distance == pytest.approx(RacketConfig().center_distance)


def test_package_is_importable() -> None:
    assert humanoid_table_tennis.__doc__
