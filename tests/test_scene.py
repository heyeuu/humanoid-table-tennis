"""组合场景结构、关键帧、默认参数与站立稳定性测试。"""

import math

import mujoco
import pytest

import humanoid_table_tennis
from humanoid_table_tennis.config import BallConfig, RacketConfig, SimulationConfig, pair_friction
from humanoid_table_tennis.paths import G1_MODEL_PATH
from humanoid_table_tennis.simulation.scene import (
    BALL_GEOM,
    BALL_JOINT,
    BALL_NET_PAIR,
    BALL_RACKET_PAIR,
    BALL_TABLE_PAIR,
    RACKET_BLADE_GEOM,
    RACKET_CENTER_SITE,
    RACKET_HANDLE_GEOM,
    STAND_KEY,
    require_id,
)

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


def _ball_qpos_slice(model: mujoco.MjModel) -> slice:
    joint = require_id(model, mujoco.mjtObj.mjOBJ_JOINT, BALL_JOINT)
    start = int(model.jnt_qposadr[joint])
    return slice(start, start + 7)


def test_scene_compiles_with_expected_structure(scene_model: mujoco.MjModel) -> None:
    assert humanoid_table_tennis.__doc__
    assert scene_model.nq == 43
    assert scene_model.nv == 41
    assert scene_model.njnt == 31
    assert scene_model.nu == len(G1_JOINTS)
    assert scene_model.nkey == 2
    assert require_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "ground") >= 0
    for name in ("key_light", "fill_light"):
        assert require_id(scene_model, mujoco.mjtObj.mjOBJ_LIGHT, name) >= 0


def test_g1_object_compiles_standalone(g1_assets: None) -> None:
    model = mujoco.MjModel.from_xml_path(str(G1_MODEL_PATH))

    assert model.nq == 36
    assert model.nu == len(G1_JOINTS)
    assert require_id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm") >= 0
    assert require_id(model, mujoco.mjtObj.mjOBJ_BODY, "racket") >= 0
    assert require_id(model, mujoco.mjtObj.mjOBJ_GEOM, RACKET_BLADE_GEOM) >= 0
    assert require_id(model, mujoco.mjtObj.mjOBJ_GEOM, RACKET_HANDLE_GEOM) >= 0


def test_actuators_map_to_g1_joints(scene_model: mujoco.MjModel) -> None:
    for name in G1_JOINTS:
        assert require_id(scene_model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
    assert require_id(scene_model, mujoco.mjtObj.mjOBJ_SITE, "right_palm") >= 0

    for actuator_index in range(scene_model.nu):
        actuator_name = mujoco.mj_id2name(scene_model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_index)
        joint_id = int(scene_model.actuator_trnid[actuator_index, 0])
        joint_name = mujoco.mj_id2name(scene_model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)

        assert actuator_name == joint_name
        assert joint_name in G1_JOINTS


def test_scene_physics_and_contact_defaults(scene_model: mujoco.MjModel) -> None:
    config = SimulationConfig()
    assert scene_model.opt.timestep == pytest.approx(config.timestep)
    assert scene_model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert scene_model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert scene_model.opt.density == pytest.approx(config.air_density)
    assert scene_model.opt.viscosity == pytest.approx(config.air_viscosity)

    table_pair = require_id(scene_model, mujoco.mjtObj.mjOBJ_PAIR, BALL_TABLE_PAIR)
    racket_pair = require_id(scene_model, mujoco.mjtObj.mjOBJ_PAIR, BALL_RACKET_PAIR)
    net_pair = require_id(scene_model, mujoco.mjtObj.mjOBJ_PAIR, BALL_NET_PAIR)
    assert scene_model.pair_solref[table_pair].tolist() == pytest.approx(
        config.ball_table_solver.solref
    )
    assert scene_model.pair_solref[racket_pair].tolist() == pytest.approx(
        config.ball_racket_solver.solref
    )
    assert scene_model.pair_solref[net_pair].tolist() == pytest.approx(
        config.ball_net_solver.solref
    )
    assert scene_model.pair_solimp[net_pair].tolist() == pytest.approx(
        config.ball_net_solver.solimp
    )
    assert scene_model.pair_friction[table_pair].tolist() == pytest.approx(
        pair_friction(config.table.surface_friction)
    )
    assert scene_model.pair_friction[racket_pair].tolist() == pytest.approx(
        pair_friction(config.racket.rubber_friction)
    )
    assert scene_model.pair_friction[net_pair].tolist() == pytest.approx(
        pair_friction(config.table.net_friction)
    )


def test_racket_attachment_and_symmetry(scene_model: mujoco.MjModel) -> None:
    config = RacketConfig()
    racket = require_id(scene_model, mujoco.mjtObj.mjOBJ_BODY, "racket")
    wrist = require_id(scene_model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    center = require_id(scene_model, mujoco.mjtObj.mjOBJ_SITE, RACKET_CENTER_SITE)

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
        geom = require_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert scene_model.geom_contype[geom] == 0

    for name in (RACKET_BLADE_GEOM, RACKET_HANDLE_GEOM):
        geom = require_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert scene_model.geom_contype[geom] == 1
        assert scene_model.geom_conaffinity[geom] == 1

    blade = require_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, RACKET_BLADE_GEOM)
    handle = require_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, RACKET_HANDLE_GEOM)
    assert scene_model.geom_type[blade] == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert scene_model.geom_size[blade].tolist()[:2] == pytest.approx(config.blade_collision_size)
    assert scene_model.geom_pos[blade].tolist() == pytest.approx([config.center_distance, 0.0, 0.0])
    assert scene_model.geom_type[handle] == mujoco.mjtGeom.mjGEOM_BOX
    assert scene_model.geom_size[handle].tolist() == pytest.approx(config.handle_collision_size)
    assert scene_model.geom_pos[handle].tolist() == pytest.approx(
        [config.handle_length / 2.0, 0.0, 0.0]
    )

    handle_top = require_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "racket_handle_top")
    handle_bottom = require_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "racket_handle_bottom")
    rubber_red = require_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "racket_rubber_red")
    rubber_black = require_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "racket_rubber_black")
    assert scene_model.geom_pos[handle_top].tolist()[1] == pytest.approx(
        -scene_model.geom_pos[handle_bottom].tolist()[1]
    )
    assert scene_model.geom_pos[rubber_red].tolist()[1] == pytest.approx(
        -scene_model.geom_pos[rubber_black].tolist()[1]
    )


def test_ball_in_scene_matches_config(scene_model: mujoco.MjModel) -> None:
    config = BallConfig()
    ball = require_id(scene_model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    joint = require_id(scene_model, mujoco.mjtObj.mjOBJ_JOINT, BALL_JOINT)
    geom = require_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)

    assert scene_model.jnt_qposadr[joint] == 36
    assert scene_model.geom_size[geom].tolist()[0] == pytest.approx(config.radius)
    assert scene_model.body_mass[ball] == pytest.approx(config.mass)
    assert scene_model.body_inertia[ball].tolist() == pytest.approx([config.moment_of_inertia] * 3)
    assert scene_model.geom_fluid[geom].tolist()[1:6] == pytest.approx(config.fluid_coefficients)


def test_keyframes_are_complete_and_finite(scene_model: mujoco.MjModel) -> None:
    ball_qpos = _ball_qpos_slice(scene_model)
    data = mujoco.MjData(scene_model)

    preview = require_id(scene_model, mujoco.mjtObj.mjOBJ_KEY, "preview")
    mujoco.mj_resetDataKeyframe(scene_model, data, preview)
    mujoco.mj_forward(scene_model, data)
    assert data.time == pytest.approx(0.0)
    assert all(math.isfinite(value) for value in data.qpos.tolist())
    assert data.qpos[0:3].tolist() == pytest.approx([-1.77, 0.0, 0.792])
    assert data.qpos[ball_qpos][:3].tolist() == pytest.approx([-1.37, -0.05, 0.95])
    racket = require_id(scene_model, mujoco.mjtObj.mjOBJ_BODY, "racket")
    center = require_id(scene_model, mujoco.mjtObj.mjOBJ_SITE, RACKET_CENTER_SITE)
    assert math.dist(data.xpos[racket].tolist(), data.site_xpos[center].tolist()) == pytest.approx(
        RacketConfig().center_distance
    )

    stand = require_id(scene_model, mujoco.mjtObj.mjOBJ_KEY, STAND_KEY)
    mujoco.mj_resetDataKeyframe(scene_model, data, stand)
    mujoco.mj_forward(scene_model, data)
    assert data.qpos[ball_qpos][:3].tolist() == pytest.approx([-2.5, 0.0, 0.02])
    assert data.qvel.tolist() == pytest.approx([0.0] * scene_model.nv)


def test_robot_stands_for_five_seconds(scene_model: mujoco.MjModel) -> None:
    key = require_id(scene_model, mujoco.mjtObj.mjOBJ_KEY, STAND_KEY)
    data = mujoco.MjData(scene_model)
    mujoco.mj_resetDataKeyframe(scene_model, data, key)
    mujoco.mj_forward(scene_model, data)
    initial_position = data.qpos[:3].tolist()

    for _ in range(5000):
        mujoco.mj_step(scene_model, data)

    assert all(math.isfinite(value) for value in data.qpos.tolist())
    assert math.dist(data.qpos[:3].tolist(), initial_position) < 0.02
    assert data.qpos[3] > 0.99


@pytest.mark.parametrize("speed", [5.0, 10.0])
def test_ball_net_contact_damps_and_prevents_tunneling(
    scene_model: mujoco.MjModel, speed: float
) -> None:
    ball_qpos = _ball_qpos_slice(scene_model)
    ball_joint = require_id(scene_model, mujoco.mjtObj.mjOBJ_JOINT, BALL_JOINT)
    ball_dof = int(scene_model.jnt_dofadr[ball_joint])
    stand = require_id(scene_model, mujoco.mjtObj.mjOBJ_KEY, STAND_KEY)

    data = mujoco.MjData(scene_model)
    mujoco.mj_resetDataKeyframe(scene_model, data, stand)
    data.qpos[ball_qpos] = (0.2, 0.0, 0.84, 1.0, 0.0, 0.0, 0.0)
    data.qvel[ball_dof : ball_dof + 6] = (-speed, 0.0, 0.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(scene_model, data)

    rebound_vx = math.nan
    for _ in range(150):
        mujoco.mj_step(scene_model, data)
        assert float(data.qpos[ball_qpos][0]) > 0.0
        vx = float(data.qvel[ball_dof])
        if vx > 0.0:
            rebound_vx = vx
            break

    assert math.isfinite(rebound_vx)
    assert 0.05 < rebound_vx / speed < 0.35


def test_require_id_raises_on_missing_object(scene_model: mujoco.MjModel) -> None:
    with pytest.raises(ValueError, match="missing_object"):
        require_id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "missing_object")
