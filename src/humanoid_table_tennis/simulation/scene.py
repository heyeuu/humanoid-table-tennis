"""组合场景加载、运行时对象常量与 MuJoCo 物理参数写入。"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from humanoid_table_tennis.config import SimulationConfig, geom_friction, pair_friction
from humanoid_table_tennis.paths import SCENE_PATH

STAND_KEY = "stand"
BALL_JOINT = "ball_freejoint"
BALL_GEOM = "ball_geom"
TABLETOP_GEOM = "tabletop"
NET_GEOM = "net"
RACKET_CENTER_SITE = "racket_center"
RACKET_BLADE_GEOM = "racket_blade_collision"
RACKET_HANDLE_GEOM = "racket_handle_collision"
BALL_TABLE_PAIR = "ball_table"
BALL_RACKET_PAIR = "ball_racket_blade"
BALL_NET_PAIR = "ball_net"

_INTEGRATORS: dict[str, int] = {
    "implicitfast": int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST),
}
_CONES: dict[str, int] = {
    "elliptic": int(mujoco.mjtCone.mjCONE_ELLIPTIC),
}


def load_model(scene_path: Path = SCENE_PATH) -> mujoco.MjModel:
    """从 MJCF 文件编译 MuJoCo 模型。"""
    return mujoco.MjModel.from_xml_path(str(scene_path))


def require_id(model: mujoco.MjModel, object_type: int, name: str) -> int:
    """按类型与名称查询 MuJoCo 对象 ID，缺失时抛出 ValueError。"""
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"场景中缺少对象：{name!r}")
    return object_id


def apply_physics_config(model: mujoco.MjModel, config: SimulationConfig) -> None:
    """原地将仿真配置写入已编译的 ``MjModel``。"""
    model.opt.timestep = config.timestep
    model.opt.integrator = _INTEGRATORS[config.integrator]
    model.opt.cone = _CONES[config.cone]
    model.opt.density = config.air_density
    model.opt.viscosity = config.air_viscosity

    ball_geom = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)
    # geom_fluid[i, 0] 为流体启用标志，[1:6] 对应 5 个 fluidcoef 分量。
    model.geom_fluid[ball_geom, 1:6] = np.asarray(config.ball.fluid_coefficients)

    tabletop = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, TABLETOP_GEOM)
    model.geom_friction[tabletop] = geom_friction(config.table.surface_friction)

    net_geom = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, NET_GEOM)
    model.geom_friction[net_geom] = geom_friction(config.table.net_friction)

    for geom_name in (RACKET_BLADE_GEOM, RACKET_HANDLE_GEOM):
        geom_id = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        model.geom_friction[geom_id] = geom_friction(config.racket.rubber_friction)

    paired_contacts = (
        (BALL_TABLE_PAIR, config.ball_table_solver, config.table.surface_friction),
        (BALL_RACKET_PAIR, config.ball_racket_solver, config.racket.rubber_friction),
        (BALL_NET_PAIR, config.ball_net_solver, config.table.net_friction),
    )
    for pair_name, solver, sliding_friction in paired_contacts:
        pair_id = require_id(model, mujoco.mjtObj.mjOBJ_PAIR, pair_name)
        model.pair_solref[pair_id] = solver.solref
        model.pair_solimp[pair_id] = solver.solimp
        model.pair_friction[pair_id] = pair_friction(sliding_friction)
        if solver.solreffriction is None:
            model.pair_solreffriction[pair_id] = (0.0, 0.0)
        else:
            model.pair_solreffriction[pair_id] = solver.solreffriction
