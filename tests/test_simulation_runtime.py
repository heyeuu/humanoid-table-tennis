"""``Simulation`` 运行时封装测试。"""

import math

import mujoco
import pytest

from humanoid_table_tennis.config import BallConfig, RacketConfig, SimulationConfig, TableConfig
from humanoid_table_tennis.simulation import Simulation, apply_physics_config
from humanoid_table_tennis.simulation.scene import (
    BALL_NET_PAIR,
    BALL_RACKET_PAIR,
    BALL_TABLE_PAIR,
    NET_GEOM,
    RACKET_BLADE_GEOM,
    STAND_KEY,
    TABLETOP_GEOM,
    require_id,
)


@pytest.fixture(scope="module")
def simulation(g1_assets: None) -> Simulation:
    return Simulation()


def test_reset_state_is_complete(simulation: Simulation) -> None:
    sim = simulation
    sim.reset()

    assert sim.time == pytest.approx(0.0)
    assert sim.base_position.tolist() == pytest.approx([-1.77, 0.0, 0.792])
    assert sim.base_quaternion.tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert sim.ball_position.tolist() == pytest.approx([-2.5, 0.0, 0.02])
    assert sim.ball_velocity.tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert sim.racket_center.shape == (3,)
    assert all(math.isfinite(value) for value in sim.racket_center.tolist())
    assert sim.data.ctrl.shape == (sim.model.nu,)
    assert sim.control_decimation == 20


def test_set_ball_state(simulation: Simulation) -> None:
    sim = simulation
    sim.reset()

    sim.set_ball_state((0.1, -0.2, 1.1), (1.0, 2.0, 3.0), (4.0, 5.0, 6.0))

    assert sim.ball_position.tolist() == pytest.approx([0.1, -0.2, 1.1])
    assert sim.ball_velocity.tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert sim.ball_angular_velocity.tolist() == pytest.approx([4.0, 5.0, 6.0])


@pytest.mark.parametrize(
    "value",
    [
        (0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        (0.0, float("nan"), 0.0),
        (0.0, 0.0, float("inf")),
        (True, 0.0, 0.0),
    ],
)
def test_rejects_invalid_ball_state(simulation: Simulation, value: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        simulation.set_ball_state(value)


def test_step_advances_time_and_ball(simulation: Simulation) -> None:
    sim = simulation
    sim.reset()
    sim.set_ball_state((0.0, 0.0, 1.0))

    sim.step(100)

    assert sim.time == pytest.approx(0.1)
    assert sim.ball_position.tolist()[2] < 1.0
    assert all(math.isfinite(value) for value in sim.data.qpos.tolist())


def test_step_refreshes_racket_kinematics(simulation: Simulation) -> None:
    sim = simulation
    sim.reset()
    before = sim.racket_center
    sim.set_joint_targets([0.3] * sim.model.nu)

    sim.step(1)
    after_step = sim.racket_center
    mujoco.mj_forward(sim.model, sim.data)
    after_forward = sim.racket_center

    assert after_step.tolist() != pytest.approx(before.tolist())
    assert after_step.tolist() == pytest.approx(after_forward.tolist())
    sim.step(0)
    assert sim.time == pytest.approx(sim.config.timestep)


def test_set_joint_targets(simulation: Simulation) -> None:
    sim = simulation
    sim.reset()
    stand_key = require_id(sim.model, mujoco.mjtObj.mjOBJ_KEY, STAND_KEY)
    targets = sim.model.key_ctrl[stand_key].tolist()

    sim.set_joint_targets([0.0] * sim.model.nu)
    assert sim.data.ctrl.tolist() == pytest.approx([0.0] * sim.model.nu)

    sim.set_joint_targets(None)
    assert sim.data.ctrl.tolist() == pytest.approx(targets)

    sim.set_joint_targets(targets)
    assert sim.data.ctrl.tolist() == pytest.approx(targets)


def test_rejects_invalid_joint_targets(simulation: Simulation) -> None:
    with pytest.raises(ValueError, match="targets"):
        simulation.set_joint_targets([0.0])


def test_serve_sets_ball_state(simulation: Simulation) -> None:
    sim = simulation
    sim.reset()

    sim.serve()

    assert sim.ball_position.tolist() == pytest.approx([1.2, 0.0, 1.0])
    assert sim.ball_velocity.tolist() == pytest.approx([-4.0, 0.0, -1.0])


@pytest.mark.parametrize("steps", [-1, True])
def test_rejects_invalid_steps(simulation: Simulation, steps: int) -> None:
    with pytest.raises(ValueError, match="steps"):
        simulation.step(steps)


def test_config_overrides_do_not_mutate_external_model(scene_model: mujoco.MjModel) -> None:
    original_timestep = scene_model.opt.timestep
    base = SimulationConfig()
    solver = base.ball_table_solver.model_copy(update={"damping": 77.0})
    net_solver = base.ball_net_solver.model_copy(update={"damping": 600.0})
    config = base.model_copy(
        update={
            "timestep": 0.0005,
            "control_frequency": 100.0,
            "table": base.table.model_copy(update={"net_friction": 0.6}),
            "ball_table_solver": solver,
            "ball_net_solver": net_solver,
        }
    )
    sim = Simulation(config=config, model=scene_model)

    table_pair = require_id(sim.model, mujoco.mjtObj.mjOBJ_PAIR, BALL_TABLE_PAIR)
    racket_pair = require_id(sim.model, mujoco.mjtObj.mjOBJ_PAIR, BALL_RACKET_PAIR)
    net_pair = require_id(sim.model, mujoco.mjtObj.mjOBJ_PAIR, BALL_NET_PAIR)
    blade = require_id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, RACKET_BLADE_GEOM)
    tabletop = require_id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, TABLETOP_GEOM)
    net_geom = require_id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, NET_GEOM)

    assert scene_model.opt.timestep == pytest.approx(original_timestep)
    assert scene_model.pair_solref[table_pair].tolist() == pytest.approx(
        base.ball_table_solver.solref
    )
    assert scene_model.pair_solref[net_pair].tolist() == pytest.approx(base.ball_net_solver.solref)
    assert scene_model.geom_friction[net_geom].tolist()[0] == pytest.approx(base.table.net_friction)
    assert sim.model.opt.timestep == pytest.approx(0.0005)
    assert sim.model.pair_solref[table_pair].tolist() == pytest.approx([-1.0e6, -77.0])
    assert sim.model.pair_solref[net_pair].tolist() == pytest.approx([-3.0e5, -600.0])
    assert sim.model.pair_friction[table_pair].tolist()[0] == pytest.approx(
        base.table.surface_friction
    )
    assert sim.model.pair_friction[racket_pair].tolist()[0] == pytest.approx(
        base.racket.rubber_friction
    )
    assert sim.model.pair_friction[net_pair].tolist()[0] == pytest.approx(0.6)
    assert sim.model.geom_friction[blade].tolist()[0] == pytest.approx(base.racket.rubber_friction)
    assert sim.model.geom_friction[tabletop].tolist()[0] == pytest.approx(
        base.table.surface_friction
    )
    assert sim.model.geom_friction[net_geom].tolist()[0] == pytest.approx(0.6)
    assert sim.control_decimation == 20


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"ball": BallConfig(radius=0.025)}, "ball.radius"),
        ({"ball": BallConfig(mass=0.003)}, "ball.mass"),
        ({"table": TableConfig(length=3.0)}, "table.tabletop_size"),
        ({"table": TableConfig(surface_height=0.80)}, "table.surface_height"),
        ({"table": TableConfig(net_height=0.16)}, "table.net_height"),
        ({"table": TableConfig(net_side_overhang=0.2)}, "table.net_half_width"),
        ({"racket": RacketConfig(blade_radius=0.08)}, "racket.blade_collision_size"),
        ({"racket": RacketConfig(center_distance=0.18)}, "racket.center_distance"),
        ({"racket": RacketConfig(handle_length=0.12)}, "racket.handle_collision_size"),
        ({"racket": RacketConfig(blade_mass=0.16)}, "racket.total_mass"),
    ],
)
def test_rejects_mismatched_compiled_geometry_without_mutating_model(
    scene_model: mujoco.MjModel, override: dict[str, object], match: str
) -> None:
    original_timestep = scene_model.opt.timestep
    config = SimulationConfig().model_copy(update={"timestep": 0.0005, **override})

    with pytest.raises(ValueError, match=match):
        apply_physics_config(scene_model, config)

    assert scene_model.opt.timestep == pytest.approx(original_timestep)
