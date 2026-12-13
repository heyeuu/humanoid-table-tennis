"""组合场景加载、运行时对象常量与 MuJoCo 物理参数写入。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy as np

from humanoid_table_tennis.config import SimulationConfig, geom_friction, pair_friction
from humanoid_table_tennis.paths import SCENE_PATH

STAND_KEY = "stand"
BALL_BODY = "ball"
BALL_JOINT = "ball_freejoint"
BALL_GEOM = "ball_geom"
TABLETOP_GEOM = "tabletop"
NET_GEOM = "net"
RACKET_BODY = "racket"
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


def _require_close(
    actual: float,
    expected: float,
    name: str,
    *,
    rel_tol: float = 1e-5,
    abs_tol: float = 1e-8,
) -> None:
    """校验已编译模型参数与配置值一致，不一致时立即抛出 ValueError。"""
    if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        raise ValueError(
            f"模型几何/惯量与配置不一致（运行时不支持覆盖已编译结构参数）："
            f"{name} 模型值={actual!r}，配置值={expected!r}"
        )


def _require_vector_close(
    actual: Sequence[float],
    expected: Sequence[float],
    name: str,
    *,
    rel_tol: float = 1e-5,
    abs_tol: float = 1e-8,
) -> None:
    """逐分量校验模型向量参数与配置一致。"""
    if len(actual) != len(expected) or not all(
        math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
        for a, b in zip(actual, expected, strict=True)
    ):
        raise ValueError(
            f"模型几何/惯量与配置不一致（运行时不支持覆盖已编译结构参数）："
            f"{name} 模型值={list(actual)!r}，配置值={list(expected)!r}"
        )


def _validate_compiled_geometry(model: mujoco.MjModel, config: SimulationConfig) -> None:
    """校验已编译模型的球、球台、球网与球拍几何/惯量与 ``SimulationConfig`` 一致。"""
    ball_body = require_id(model, mujoco.mjtObj.mjOBJ_BODY, BALL_BODY)
    ball_geom = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)
    _require_close(float(model.geom_size[ball_geom, 0]), config.ball.radius, "ball.radius")
    _require_close(float(model.body_mass[ball_body]), config.ball.mass, "ball.mass")
    _require_vector_close(
        model.body_inertia[ball_body].tolist(),
        [config.ball.moment_of_inertia] * 3,
        "ball.moment_of_inertia",
    )

    table = config.table
    tabletop = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, TABLETOP_GEOM)
    tabletop_size = model.geom_size[tabletop].tolist()
    tabletop_pos = model.geom_pos[tabletop].tolist()
    _require_vector_close(
        tabletop_size,
        [table.half_length, table.half_width, table.top_thickness / 2.0],
        "table.tabletop_size",
    )
    _require_close(
        tabletop_pos[2] + tabletop_size[2],
        table.surface_height,
        "table.surface_height",
    )

    net = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, NET_GEOM)
    net_size = model.geom_size[net].tolist()
    net_pos = model.geom_pos[net].tolist()
    _require_close(
        net_size[1],
        table.half_width + table.net_side_overhang,
        "table.net_half_width",
    )
    _require_close(2.0 * net_size[2], table.net_height, "table.net_height")
    _require_close(
        net_pos[2] + net_size[2],
        table.surface_height + table.net_height,
        "table.net_top_height",
    )

    racket = config.racket
    racket_body = require_id(model, mujoco.mjtObj.mjOBJ_BODY, RACKET_BODY)
    blade = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, RACKET_BLADE_GEOM)
    handle = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, RACKET_HANDLE_GEOM)
    center = require_id(model, mujoco.mjtObj.mjOBJ_SITE, RACKET_CENTER_SITE)
    _require_close(float(model.body_mass[racket_body]), racket.total_mass, "racket.total_mass")
    _require_vector_close(
        model.geom_size[blade].tolist()[:2],
        list(racket.blade_collision_size),
        "racket.blade_collision_size",
    )
    _require_close(
        float(model.geom_pos[blade, 0]), racket.center_distance, "racket.center_distance"
    )
    _require_vector_close(
        model.geom_size[handle].tolist(),
        list(racket.handle_collision_size),
        "racket.handle_collision_size",
    )
    _require_close(
        float(model.geom_pos[handle, 0]),
        racket.handle_length / 2.0,
        "racket.handle_length",
    )
    _require_close(
        float(model.site_pos[center, 0]),
        racket.center_distance,
        "racket.center_site",
    )


def apply_physics_config(model: mujoco.MjModel, config: SimulationConfig) -> None:
    """校验已编译模型的几何/惯量一致性后，原地写入可调物理参数。"""
    _validate_compiled_geometry(model, config)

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
