"""球台回弹、固定球拍恢复系数与球体阻力测量测试。"""

import math

import mujoco
import pytest

from humanoid_table_tennis import calibration
from humanoid_table_tennis.config import SimulationConfig
from humanoid_table_tennis.simulation import Simulation
from humanoid_table_tennis.simulation.scene import BALL_TABLE_PAIR, require_id


@pytest.fixture(scope="module")
def simulation(g1_assets: None) -> Simulation:
    return Simulation()


def test_measure_table_rebound(simulation: Simulation) -> None:
    result = calibration.measure_table_rebound(simulation)

    expected = (
        simulation.config.table.coefficient_of_restitution**2 * calibration.ITTF_RELEASE_HEIGHT_M
    )
    assert result.target_rebound_height == pytest.approx(expected)
    assert result.target_rebound_height - 0.01 <= result.rebound_height
    assert result.rebound_height <= result.target_rebound_height + 0.01
    assert result.impact_speed < -2.0
    assert 0.0 <= result.max_penetration < 0.01


def test_sweep_table_damping_does_not_mutate_model(scene_model: mujoco.MjModel) -> None:
    base = SimulationConfig()
    table_pair = require_id(scene_model, mujoco.mjtObj.mjOBJ_PAIR, BALL_TABLE_PAIR)
    original_solref = scene_model.pair_solref[table_pair].tolist()

    rows = calibration.sweep_table_damping(
        scene_model, base, dampings=[70.0], friction=0.25, phase_offsets=(0.0,)
    )

    assert scene_model.pair_solref[table_pair].tolist() == pytest.approx(original_solref)
    assert len(rows) == 1
    assert rows[0]["damping"] == pytest.approx(70.0)
    assert rows[0]["std_rebound"] == pytest.approx(0.0)
    assert math.isfinite(rows[0]["target_rebound_height"])


def test_measure_racket_cor_and_sweep() -> None:
    base = SimulationConfig()
    result = calibration.measure_racket_cor(base, 5.0)
    assert result.target_cor == pytest.approx(0.7668)
    assert abs(result.cor - result.target_cor) < 0.05
    assert 0.0 <= result.max_penetration < 0.02

    # 低速入射时飞行时间超过 0.3 s，也应能完整测得碰撞与回弹。
    slow_result = calibration.measure_racket_cor(base, 0.5)
    assert 0.0 < slow_result.cor < 1.0
    assert 0.0 <= slow_result.max_penetration < 0.01

    with_fric = base.model_copy(
        update={
            "ball_racket_solver": base.ball_racket_solver.model_copy(
                update={"solreffriction": (-0.0, -200.0)}
            )
        }
    )
    assert 0.0 < calibration.measure_racket_cor(with_fric, 5.0).cor < 1.0

    rows = calibration.sweep_racket_damping(
        base, dampings=[200.0], speeds=[5.0], phase_offsets=(0.0,)
    )
    assert len(rows) == 1
    assert rows[0]["mean_cor"] == pytest.approx(rows[0]["cors"][0])
    assert rows[0]["std_cor"] == pytest.approx(0.0)


def test_measure_and_sweep_ball_drag() -> None:
    config = SimulationConfig()
    result = calibration.measure_drag_coefficient(config, 5.0)
    assert result.drag_coefficient == pytest.approx(0.47, abs=0.02)

    results = calibration.sweep_ball_drag(config, [2.0, 5.0, 10.0])
    assert len(results) == 3
    assert all(0.3 < item.drag_coefficient < 0.7 for item in results)


def test_calibration_rejects_invalid_inputs(simulation: Simulation) -> None:
    base = SimulationConfig()
    with pytest.raises(ValueError, match="phase_offset"):
        calibration.measure_table_rebound(simulation, phase_offset=float("nan"))
    with pytest.raises(ValueError, match="dampings"):
        calibration.sweep_table_damping(None, base, [], 0.25)
    with pytest.raises(ValueError, match="friction"):
        calibration.sweep_table_damping(None, base, [65.0], -0.1)
    with pytest.raises(ValueError, match="phase_offsets"):
        calibration.sweep_table_damping(None, base, [65.0], 0.25, phase_offsets=())
    with pytest.raises(ValueError, match="speed"):
        calibration.measure_racket_cor(base, 0.0)
    with pytest.raises(ValueError, match="start_distance"):
        calibration.measure_racket_cor(base, 5.0, start_distance=-1.0)
    with pytest.raises(ValueError, match="起始间隙"):
        calibration.measure_racket_cor(base, 5.0, start_distance=0.001, phase_offset=-0.002)
    with pytest.raises(ValueError, match="步数超出上限"):
        calibration.measure_racket_cor(base, 1.0e-6)
    with pytest.raises(ValueError, match="speeds"):
        calibration.sweep_ball_drag(base, [])
    with pytest.raises(ValueError, match="speeds"):
        calibration.sweep_ball_drag(base, [0.0])
