"""``Simulation`` 运行时封装测试。"""

import math
import time
from collections.abc import Callable
from types import TracebackType

import mujoco
import mujoco.viewer
import pytest

from humanoid_table_tennis.config import SimulationConfig
from humanoid_table_tennis.simulation import Simulation
from humanoid_table_tennis.simulation import viewer as viewer_module
from humanoid_table_tennis.simulation.scene import (
    BALL_RACKET_PAIR,
    BALL_TABLE_PAIR,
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
    assert sim.base_position.tolist() == pytest.approx([-1.77, 0.0, 0.79])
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
    config = base.model_copy(
        update={
            "timestep": 0.0005,
            "control_frequency": 100.0,
            "ball_table_solver": solver,
        }
    )
    sim = Simulation(config=config, model=scene_model)

    table_pair = require_id(sim.model, mujoco.mjtObj.mjOBJ_PAIR, BALL_TABLE_PAIR)
    racket_pair = require_id(sim.model, mujoco.mjtObj.mjOBJ_PAIR, BALL_RACKET_PAIR)
    blade = require_id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, RACKET_BLADE_GEOM)
    tabletop = require_id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, TABLETOP_GEOM)

    assert scene_model.opt.timestep == pytest.approx(original_timestep)
    assert scene_model.pair_solref[table_pair].tolist() == pytest.approx(
        base.ball_table_solver.solref
    )
    assert sim.model.opt.timestep == pytest.approx(0.0005)
    assert sim.model.pair_solref[table_pair].tolist() == pytest.approx([-1.0e6, -77.0])
    assert sim.model.pair_friction[table_pair].tolist()[0] == pytest.approx(
        base.table.surface_friction
    )
    assert sim.model.pair_friction[racket_pair].tolist()[0] == pytest.approx(
        base.racket.rubber_friction
    )
    assert sim.model.geom_friction[blade].tolist()[0] == pytest.approx(base.racket.rubber_friction)
    assert sim.model.geom_friction[tabletop].tolist()[0] == pytest.approx(
        base.table.surface_friction
    )
    assert sim.control_decimation == 20


def test_run_viewer_accumulates_sub_timestep_frames_and_handles_keys(
    g1_assets: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeHandle:
        def __init__(self, key_callback: Callable[[int], None] | None) -> None:
            self._key_callback = key_callback
            self._iteration = 0
            self.sync_calls = 0

        def __enter__(self) -> "FakeHandle":
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            return None

        def is_running(self) -> bool:
            self._iteration += 1
            if self._key_callback is not None:
                if self._iteration == 3:
                    self._key_callback(viewer_module.KEY_SERVE)
                elif self._iteration == 4:
                    self._key_callback(viewer_module.KEY_PAUSE)
                elif self._iteration == 5:
                    self._key_callback(viewer_module.KEY_RESET)
            return self._iteration <= 5

        def sync(self) -> None:
            self.sync_calls += 1
            observed_times.append(float(captured[0].time))

    # 每次循环 0.0006 s：第 1 帧不足 1 步，第 2 帧累计 0.0012 s 后推进 1 步。
    timestamps = iter([0.0, 0.0006, 0.0012, 0.0018, 0.0024, 0.0030])
    captured: list[mujoco.MjData] = []
    observed_times: list[float] = []
    handle_box: list[FakeHandle] = []

    def fake_launch_passive(
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        key_callback: Callable[[int], None] | None = None,
    ) -> FakeHandle:
        captured.append(data)
        handle = FakeHandle(key_callback)
        handle_box.append(handle)
        return handle

    monkeypatch.setattr(mujoco.viewer, "launch_passive", fake_launch_passive)
    monkeypatch.setattr(time, "perf_counter", lambda: next(timestamps))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    assert viewer_module.run_viewer() == 0
    assert handle_box[0].sync_calls == 5
    # 第 1 帧未满 1 ms，第 2 帧累计满 1 ms 推进 1 步，第 4 帧暂停，第 5 帧重置归零。
    assert observed_times == pytest.approx([0.0, 0.001, 0.001, 0.001, 0.0])
