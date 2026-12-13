"""球台回弹、固定球拍恢复系数与球体空气阻力的物理校准与验证测量。"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mujoco

from humanoid_table_tennis.config import (
    SimulationConfig,
    pair_friction,
    require_finite_real,
    require_finite_sequence,
    require_non_negative_real,
    require_positive_real,
    require_positive_sequence,
)
from humanoid_table_tennis.simulation import Simulation, load_model
from humanoid_table_tennis.simulation.scene import BALL_GEOM, TABLETOP_GEOM, require_id

ITTF_RELEASE_HEIGHT_M = 0.30
TABLE_DEFAULT_POSITION = (-0.7, 0.0)
TABLE_DEFAULT_PHASE_OFFSETS = (-0.001, -0.0005, 0.0, 0.0005, 0.001)
TABLE_DEFAULT_DAMPINGS = (40.0, 50.0, 60.0, 65.0, 70.0, 80.0, 100.0)
TABLE_DEFAULT_FRICTION = 0.25

RACKET_DEFAULT_START_DISTANCE = 0.2
RACKET_POST_IMPACT_WINDOW_S = 0.1
RACKET_MAX_STEPS = 20_000
RACKET_DEFAULT_PHASE_OFFSETS = (-0.002, -0.001, 0.0, 0.001, 0.002)
RACKET_DEFAULT_DAMPINGS = (150.0, 200.0, 250.0, 300.0)
RACKET_DEFAULT_SPEEDS = (5.0, 10.0, 15.0)

BALL_DEFAULT_SPEEDS = (2.0, 5.0, 10.0, 15.0)
LITERATURE_DRAG_COEFFICIENT = 0.47


@dataclass(frozen=True)
class TableReboundResult:
    """单次 ITTF 30 cm 落球回弹测量结果。"""

    rebound_height: float
    impact_speed: float
    max_penetration: float
    target_rebound_height: float


@dataclass(frozen=True)
class RacketImpactResult:
    """单次固定扁圆柱拍面法向碰撞测量结果。"""

    speed: float
    cor: float
    target_cor: float
    max_penetration: float


@dataclass(frozen=True)
class BallDragResult:
    """单个来流速度下的球体阻力系数测量结果。"""

    speed: float
    drag_coefficient: float


def _has_ball_table_contact(data: mujoco.MjData, ball_geom: int, table_geom: int) -> bool:
    for index in range(data.ncon):
        contact: Any = data.contact[index]
        if {int(contact.geom1), int(contact.geom2)} == {ball_geom, table_geom}:
            return True
    return False


def measure_table_rebound(
    sim: Simulation,
    position: tuple[float, float] = TABLE_DEFAULT_POSITION,
    phase_offset: float = 0.0,
) -> TableReboundResult:
    """按 ITTF 30 cm 落球协议测量单次回弹高度、撞击速度与最大穿透深度 (m)。"""
    pos_x = require_finite_real(position[0], "position[0]")
    pos_y = require_finite_real(position[1], "position[1]")
    numeric_offset = require_finite_real(phase_offset, "phase_offset")

    table = sim.config.table
    radius = sim.config.ball.radius
    start_z = table.surface_height + ITTF_RELEASE_HEIGHT_M + numeric_offset + radius
    ball_geom = require_id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)
    table_geom = require_id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, TABLETOP_GEOM)

    sim.reset()
    sim.set_ball_state((pos_x, pos_y, start_z))

    impact_speed = math.nan
    hit = False
    rising = False
    apex = -math.inf
    max_penetration = 0.0
    for _ in range(int(1.5 / sim.config.timestep)):
        previous_vz = float(sim.ball_velocity[2])
        sim.step()
        z = float(sim.ball_position[2])
        max_penetration = max(max_penetration, table.surface_height + radius - z)
        if not hit and _has_ball_table_contact(sim.data, ball_geom, table_geom):
            hit = True
            impact_speed = previous_vz
        elif hit:
            apex = max(apex, z)
            if float(sim.ball_velocity[2]) > 0.0:
                rising = True
            elif rising:
                break
    if not hit:
        raise RuntimeError("落球测试未检测到球-台接触")

    return TableReboundResult(
        rebound_height=apex - table.surface_height - radius,
        impact_speed=impact_speed,
        max_penetration=max_penetration,
        target_rebound_height=table.coefficient_of_restitution**2 * ITTF_RELEASE_HEIGHT_M,
    )


def sweep_table_damping(
    model: mujoco.MjModel | None,
    base_config: SimulationConfig,
    dampings: Sequence[float],
    friction: float,
    position: tuple[float, float] = TABLE_DEFAULT_POSITION,
    phase_offsets: Sequence[float] = TABLE_DEFAULT_PHASE_OFFSETS,
) -> list[dict[str, Any]]:
    """扫描候选球-台接触阻尼，返回各阻尼下的多相位统计字典列表。"""
    validated_dampings = require_positive_sequence(dampings, "dampings")
    numeric_friction = require_non_negative_real(friction, "friction")
    validated_offsets = require_finite_sequence(phase_offsets, "phase_offsets")

    base_model = load_model() if model is None else model
    rows: list[dict[str, Any]] = []
    for damping in validated_dampings:
        config = base_config.model_copy(
            update={
                "table": base_config.table.model_copy(
                    update={"surface_friction": numeric_friction}
                ),
                "ball_table_solver": base_config.ball_table_solver.model_copy(
                    update={"damping": damping}
                ),
            }
        )
        sim = Simulation(config=config, model=base_model)
        results = [
            measure_table_rebound(sim, position=position, phase_offset=offset)
            for offset in validated_offsets
        ]
        rebounds = [result.rebound_height for result in results]
        impacts = [result.impact_speed for result in results]
        penetrations = [result.max_penetration for result in results]
        rows.append(
            {
                "damping": damping,
                "friction": numeric_friction,
                "rebounds": rebounds,
                "impacts": impacts,
                "penetrations": penetrations,
                "target_rebound_height": results[0].target_rebound_height,
                "mean_rebound": statistics.fmean(rebounds),
                "std_rebound": statistics.pstdev(rebounds),
                "min_rebound": min(rebounds),
                "max_rebound": max(rebounds),
                "mean_impact_speed": statistics.fmean(impacts),
                "max_penetration": max(penetrations),
            }
        )
    return rows


def measure_racket_cor(
    config: SimulationConfig,
    speed: float,
    start_distance: float = RACKET_DEFAULT_START_DISTANCE,
    phase_offset: float = 0.0,
) -> RacketImpactResult:
    """测量无重力固定扁圆柱拍面法向碰撞的恢复系数与最大穿透深度 (m)。"""
    numeric_speed = require_positive_real(speed, "speed")
    numeric_distance = require_positive_real(start_distance, "start_distance")
    numeric_offset = require_finite_real(phase_offset, "phase_offset")
    gap = numeric_distance + numeric_offset
    if gap <= 0.0:
        raise ValueError(
            f"起始间隙必须为正：start_distance={start_distance!r}, phase_offset={phase_offset!r}"
        )
    max_steps = math.ceil((gap / numeric_speed + RACKET_POST_IMPACT_WINDOW_S) / config.timestep)
    if max_steps > RACKET_MAX_STEPS:
        raise ValueError(
            f"球拍碰撞测试所需步数超出上限：max_steps={max_steps}, "
            f"limit={RACKET_MAX_STEPS}, speed={speed!r}, gap={gap!r}"
        )

    racket = config.racket
    blade_radius, blade_half_thickness = racket.blade_collision_size
    radius = config.ball.radius
    start_x = blade_half_thickness + radius + gap
    inertia = config.ball.moment_of_inertia
    contact = config.ball_racket_solver
    friction = pair_friction(racket.rubber_friction)
    solreffriction_attr = (
        ""
        if contact.solreffriction is None
        else f'\n          solreffriction="{contact.solreffriction[0]} {contact.solreffriction[1]}"'
    )
    xml = f"""
<mujoco model="racket_calibration">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{config.timestep}" integrator="{config.integrator}" cone="{config.cone}"
          gravity="0 0 0"/>
  <worldbody>
    <geom name="blade" type="cylinder"
          size="{blade_radius} {blade_half_thickness}"
          quat="0.70710678 0 0.70710678 0"
          pos="0 0 0"/>
    <body name="ball" pos="{start_x} 0 0">
      <inertial pos="0 0 0" mass="{config.ball.mass}"
                diaginertia="{inertia} {inertia} {inertia}"/>
      <freejoint name="ball_freejoint"/>
      <geom name="ball_geom" type="sphere" size="{radius}"/>
    </body>
  </worldbody>
  <contact>
    <pair name="ball_blade" geom1="ball_geom" geom2="blade"
          solref="{contact.solref[0]} {contact.solref[1]}"
          solimp="{" ".join(str(value) for value in contact.solimp)}"
          friction="{" ".join(str(value) for value in friction)}"{solreffriction_attr}/>
  </contact>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[0] = start_x
    data.qpos[3] = 1.0
    data.qvel[0] = -numeric_speed
    mujoco.mj_forward(model, data)

    hit = False
    incoming = math.nan
    outgoing = math.nan
    max_penetration = 0.0
    for _ in range(max_steps):
        previous_vx = float(data.qvel[0])
        mujoco.mj_step(model, data)
        max_penetration = max(max_penetration, blade_half_thickness + radius - float(data.qpos[0]))
        if not hit and data.ncon:
            hit = True
            incoming = previous_vx
        elif hit and data.ncon == 0 and data.qvel[0] > 0.0:
            outgoing = float(data.qvel[0])
            break
    if not hit or math.isnan(incoming) or math.isnan(outgoing):
        raise RuntimeError(f"球拍碰撞测试未完成：speed={speed!r}, hit={hit!r}")

    return RacketImpactResult(
        speed=numeric_speed,
        cor=abs(outgoing / incoming),
        target_cor=racket.restitution_model.at_speed(numeric_speed),
        max_penetration=max_penetration,
    )


def sweep_racket_damping(
    base_config: SimulationConfig,
    dampings: Sequence[float],
    speeds: Sequence[float],
    phase_offsets: Sequence[float] = RACKET_DEFAULT_PHASE_OFFSETS,
) -> list[dict[str, Any]]:
    """扫描候选球-拍接触阻尼与入射速度组合，返回多相位统计字典列表。"""
    validated_dampings = require_positive_sequence(dampings, "dampings")
    validated_speeds = require_positive_sequence(speeds, "speeds")
    validated_offsets = require_finite_sequence(phase_offsets, "phase_offsets")

    rows: list[dict[str, Any]] = []
    for damping in validated_dampings:
        config = base_config.model_copy(
            update={
                "ball_racket_solver": base_config.ball_racket_solver.model_copy(
                    update={"damping": damping}
                )
            }
        )
        for speed in validated_speeds:
            results = [
                measure_racket_cor(config, speed, phase_offset=offset)
                for offset in validated_offsets
            ]
            cors = [result.cor for result in results]
            penetrations = [result.max_penetration for result in results]
            rows.append(
                {
                    "damping": damping,
                    "speed": speed,
                    "cors": cors,
                    "penetrations": penetrations,
                    "target_cor": results[0].target_cor,
                    "mean_cor": statistics.fmean(cors),
                    "std_cor": statistics.pstdev(cors),
                    "min_cor": min(cors),
                    "max_cor": max(cors),
                    "max_penetration": max(penetrations),
                }
            )
    return rows


def measure_drag_coefficient(config: SimulationConfig, speed: float) -> BallDragResult:
    """基于 MuJoCo 椭球流体模型在无重力条件下计算单个来流速度的阻力系数 C_D。"""
    numeric_speed = require_positive_real(speed, "speed")
    radius = config.ball.radius
    inertia = config.ball.moment_of_inertia
    coefficients = " ".join(str(value) for value in config.ball.fluid_coefficients)
    xml = f"""
<mujoco model="ball_drag_calibration">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{config.timestep}" integrator="{config.integrator}" cone="{config.cone}"
          gravity="0 0 0" density="{config.air_density}" viscosity="{config.air_viscosity}"/>
  <worldbody>
    <body name="ball" pos="0 0 0">
      <inertial pos="0 0 0" mass="{config.ball.mass}"
                diaginertia="{inertia} {inertia} {inertia}"/>
      <freejoint name="ball_freejoint"/>
      <geom name="ball_geom" type="sphere" size="{radius}"
            shellinertia="false" fluidshape="ellipsoid" fluidcoef="{coefficients}"/>
    </body>
  </worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qvel[0] = numeric_speed
    mujoco.mj_forward(model, data)
    drag_force = -float(data.qfrc_fluid[0])
    area = math.pi * radius**2
    coefficient = 2.0 * drag_force / (config.air_density * area * numeric_speed**2)
    return BallDragResult(speed=numeric_speed, drag_coefficient=coefficient)


def sweep_ball_drag(config: SimulationConfig, speeds: Sequence[float]) -> list[BallDragResult]:
    """测量多个来流速度 (m/s) 下的球体阻力系数。"""
    validated = require_positive_sequence(speeds, "speeds")
    return [measure_drag_coefficient(config, speed) for speed in validated]
