"""物理对象、材料模型、接触求解器与顶层仿真配置测试。"""

import pytest
from pydantic import ValidationError

from humanoid_table_tennis.config import (
    BallConfig,
    ContactSolverConfig,
    LinearRestitution,
    RacketConfig,
    SimulationConfig,
    StrictConfig,
    TableConfig,
    geom_friction,
    pair_friction,
)

ALL_CONFIG_CLASSES: tuple[type[StrictConfig], ...] = (
    TableConfig,
    BallConfig,
    RacketConfig,
    LinearRestitution,
    ContactSolverConfig,
    SimulationConfig,
)


@pytest.mark.parametrize("config_cls", ALL_CONFIG_CLASSES)
def test_strict_config_rejects_unknown_field_and_is_frozen(
    config_cls: type[StrictConfig],
) -> None:
    with pytest.raises(ValidationError):
        config_cls.model_validate({"unknown": 1})

    instance = config_cls()
    first_field = next(iter(config_cls.model_fields))
    with pytest.raises(ValidationError):
        setattr(instance, first_field, getattr(instance, first_field))


@pytest.mark.parametrize(
    ("config_cls", "field", "value"),
    [
        (TableConfig, "length", float("inf")),
        (TableConfig, "surface_friction", float("nan")),
        (TableConfig, "net_friction", float("nan")),
        (TableConfig, "coefficient_of_restitution", float("-inf")),
        (BallConfig, "radius", float("nan")),
        (BallConfig, "mass", float("inf")),
        (RacketConfig, "blade_radius", float("inf")),
        (RacketConfig, "rubber_friction", float("nan")),
        (LinearRestitution, "intercept", float("nan")),
        (ContactSolverConfig, "damping", float("nan")),
        (SimulationConfig, "timestep", float("nan")),
        (SimulationConfig, "air_density", float("inf")),
    ],
)
def test_strict_config_rejects_non_finite_numbers(
    config_cls: type[StrictConfig], field: str, value: float
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        config_cls.model_validate({field: value})

    error = exc_info.value.errors()[0]
    assert error["loc"] == (field,)
    assert error["type"] == "finite_number"


def test_table_defaults_and_coordinate_transforms() -> None:
    config = TableConfig()

    assert config.length == pytest.approx(2.74)
    assert config.width == pytest.approx(1.525)
    assert config.surface_height == pytest.approx(0.76)
    assert config.top_thickness == pytest.approx(0.025)
    assert config.net_height == pytest.approx(0.1525)
    assert config.net_side_overhang == pytest.approx(0.1525)
    assert config.half_length == pytest.approx(1.37)
    assert config.half_width == pytest.approx(0.7625)
    assert config.hit_plane_x == pytest.approx(-1.37)
    assert config.surface_friction == pytest.approx(0.25)
    assert config.net_friction == pytest.approx(0.5)
    assert config.coefficient_of_restitution == pytest.approx(0.876)

    custom = TableConfig(length=2.0)
    assert custom.half_length == pytest.approx(1.0)
    assert custom.hit_plane_x == pytest.approx(-1.0)

    world = (1.0, -0.5, 0.9)
    table = config.world_to_table(world)
    assert table == pytest.approx((1.0, -0.5, 0.14))
    assert config.table_to_world(table) == pytest.approx(world)
    assert config.world_to_table((0.0, 0.0, config.surface_height)) == pytest.approx(
        (0.0, 0.0, 0.0)
    )


@pytest.mark.parametrize(
    "point",
    [
        (0.0, 0.0),
        (0.0, 0.0, float("inf")),
        (float("nan"), 0.0, 0.0),
        (True, 0.0, 0.0),
    ],
)
def test_table_rejects_invalid_points(point: tuple[float, ...]) -> None:
    config = TableConfig()
    for method in (config.world_to_table, config.table_to_world):
        with pytest.raises(ValueError, match="三维有限数值"):
            method(point)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"length": 0.0},
        {"top_thickness": 1.0},
        {"surface_friction": -0.1},
        {"net_friction": -0.1},
        {"coefficient_of_restitution": 0.0},
        {"coefficient_of_restitution": 1.0},
    ],
)
def test_table_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TableConfig.model_validate(kwargs)


def test_ball_defaults_and_validation() -> None:
    config = BallConfig()

    assert config.radius == pytest.approx(0.020)
    assert config.diameter == pytest.approx(0.040)
    assert config.mass == pytest.approx(0.0027)
    assert config.moment_of_inertia == pytest.approx((2.0 / 3.0) * 0.0027 * 0.020**2)
    assert config.fluid_coefficients == pytest.approx((0.235, 0.25, 0.0, 1.0, 1.0))

    for kwargs in (
        {"radius": 0.0},
        {"fluid_coefficients": (-0.1, 0.25, 0.0, 1.0, 1.0)},
        {"fluid_coefficients": (0.235, 0.25, 0.0, 1.0)},
    ):
        with pytest.raises(ValidationError):
            BallConfig.model_validate(kwargs)


def test_racket_defaults_and_validation() -> None:
    config = RacketConfig()

    assert config.blade_radius == pytest.approx(0.075)
    assert config.blade_diameter == pytest.approx(0.150)
    assert config.blade_thickness == pytest.approx(0.007)
    assert config.collision_thickness == pytest.approx(0.009)
    assert config.blade_collision_size == pytest.approx((0.075, 0.0045))
    assert config.handle_collision_size == pytest.approx((0.05, 0.0115, 0.015))
    assert config.center_distance == pytest.approx(0.175)
    assert config.total_mass == pytest.approx(0.1873)
    assert config.rubber_friction == pytest.approx(0.8)
    assert config.restitution_model.at_speed(5.0) == pytest.approx(0.7668)

    for kwargs in (
        {"blade_radius": 0.0},
        {"blade_thickness": 0.2},
        {"rubber_thickness": 0.1},
    ):
        with pytest.raises(ValidationError):
            RacketConfig.model_validate(kwargs)


def test_linear_restitution_model() -> None:
    model = LinearRestitution()

    assert model.at_speed(0.0) == pytest.approx(0.8473)
    assert model.at_speed(5.0) == pytest.approx(0.7668)
    assert model.at_speed(10.0) == pytest.approx(0.6863)

    for speed in (-1.0, float("nan"), float("inf"), True, 100.0):
        with pytest.raises(ValueError):
            model.at_speed(speed)

    for kwargs in ({"intercept": 0.0}, {"intercept": 1.0}, {"slope_per_mps": 0.1}):
        with pytest.raises(ValidationError):
            LinearRestitution.model_validate(kwargs)


def test_contact_solver_and_friction_helpers() -> None:
    contact = ContactSolverConfig(stiffness=1.0e6, damping=60.0)

    assert contact.solref == pytest.approx((-1.0e6, -60.0))
    assert contact.solimp == pytest.approx((0.98, 0.99, 0.001, 0.5, 2.0))
    assert ContactSolverConfig(solimp=(0.9, 0.95, 0.001, 0.5, 1.0)).solimp[4] == pytest.approx(1.0)
    assert contact.solreffriction is None
    assert geom_friction(0.25) == pytest.approx((0.25, 0.005, 0.0001))
    assert pair_friction(0.8) == pytest.approx((0.8, 0.8, 0.005, 0.0001, 0.0001))

    for kwargs in (
        {"stiffness": 0.0},
        {"damping": -1.0},
        {"solimp": (0.0, 0.99, 0.001, 0.5, 2.0)},
        {"solimp": (0.99, 0.95, 0.001, 0.5, 2.0)},
        {"solimp": (0.9, 0.95, 0.0, 0.5, 2.0)},
        {"solimp": (0.9, 0.95, 0.001, 1.0, 2.0)},
        {"solimp": (0.9, 0.95, 0.001, 0.5, 0.0)},
        {"solimp": (0.9, 0.95, 0.001, 0.5, 0.5)},
    ):
        with pytest.raises(ValidationError):
            ContactSolverConfig.model_validate(kwargs)


def test_simulation_config_defaults_and_overrides() -> None:
    base = SimulationConfig()

    assert base.timestep == pytest.approx(0.001)
    assert base.control_frequency == pytest.approx(50.0)
    assert base.control_decimation == 20
    assert base.ball_table_solver.damping == pytest.approx(65.0)
    assert base.ball_racket_solver.damping == pytest.approx(200.0)
    assert base.ball_net_solver.stiffness == pytest.approx(3.0e5)
    assert base.ball_net_solver.damping == pytest.approx(700.0)
    assert base.ball_net_solver.solimp == pytest.approx((0.9, 0.95, 0.001, 0.5, 2.0))
    assert base.ball_table_solver.solreffriction == pytest.approx((-0.0, -200.0))

    updated = base.model_copy(
        update={
            "table": base.table.model_copy(update={"surface_friction": 0.3}),
            "racket": base.racket.model_copy(
                update={"restitution_model": LinearRestitution(intercept=0.9, slope_per_mps=-0.01)}
            ),
            "ball_table_solver": ContactSolverConfig(stiffness=5.0e5, damping=120.0),
        }
    )
    assert updated.ball_table_solver.stiffness == pytest.approx(5.0e5)
    assert updated.table.surface_friction == pytest.approx(0.3)
    assert updated.racket.restitution_model.at_speed(5.0) == pytest.approx(0.85)

    for frequency in (60.0, 30.0, 2000.0):
        with pytest.raises(ValidationError):
            SimulationConfig(control_frequency=frequency, timestep=0.001)
