"""``TableConfig`` 的运行时校验测试。"""

import pytest
from pydantic import ValidationError

from humanoid_table_tennis.config import BallConfig, RacketConfig, TableConfig


def test_default_geometry_matches_ittf_table() -> None:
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


def test_derived_geometry_follows_length() -> None:
    config = TableConfig(length=2.0)

    assert config.half_length == pytest.approx(1.0)
    assert config.hit_plane_x == pytest.approx(-1.0)


def test_table_frame_conversion_round_trip() -> None:
    config = TableConfig()
    world = (1.0, -0.5, 0.9)

    table = config.world_to_table(world)

    assert table == pytest.approx((1.0, -0.5, 0.14))
    assert config.table_to_world(table) == pytest.approx(world)


def test_table_frame_origin_is_table_surface_center() -> None:
    config = TableConfig()
    surface_center = (0.0, 0.0, config.surface_height)

    assert config.world_to_table(surface_center) == pytest.approx((0.0, 0.0, 0.0))
    assert config.table_to_world((0.0, 0.0, 0.0)) == pytest.approx(surface_center)


def test_rejects_non_3d_point() -> None:
    config = TableConfig()

    with pytest.raises(ValueError, match="三维有限数值"):
        config.world_to_table((0.0, 0.0))

    with pytest.raises(ValueError, match="三维有限数值"):
        config.table_to_world((0.0, 0.0))


@pytest.mark.parametrize(
    "point",
    [
        (0.0, 0.0, float("inf")),
        (float("nan"), 0.0, 0.0),
        (0.0, float("-inf"), 0.0),
    ],
)
def test_rejects_non_finite_point(point: tuple[float, float, float]) -> None:
    config = TableConfig()

    for method in (config.world_to_table, config.table_to_world):
        with pytest.raises(ValueError, match="三维有限数值") as exc_info:
            method(point)

        assert repr(point) in str(exc_info.value)


@pytest.mark.parametrize(
    "field",
    [
        "length",
        "width",
        "surface_height",
        "top_thickness",
        "net_height",
        "net_side_overhang",
    ],
)
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_rejects_non_finite_field(field: str, value: float) -> None:
    with pytest.raises(ValidationError) as exc_info:
        TableConfig.model_validate({field: value})

    error = exc_info.value.errors()[0]
    assert error["loc"] == (field,)
    assert error["type"] == "finite_number"


def test_rejects_infinite_surface_height() -> None:
    with pytest.raises(ValidationError):
        TableConfig(surface_height=float("inf"))


def test_rejects_non_positive_dimension() -> None:
    with pytest.raises(ValidationError):
        TableConfig(length=0.0)


def test_rejects_tabletop_thicker_than_height() -> None:
    with pytest.raises(ValidationError):
        TableConfig(top_thickness=1.0)


def test_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        TableConfig.model_validate({"unknown": 1})


def test_racket_defaults() -> None:
    config = RacketConfig()

    assert config.blade_width == pytest.approx(0.150)
    assert config.blade_length == pytest.approx(0.174)
    assert config.blade_half_width == pytest.approx(0.075)
    assert config.blade_half_length == pytest.approx(0.087)
    assert config.blade_thickness == pytest.approx(0.009)
    assert config.blade_mass == pytest.approx(0.1554)
    assert config.blade_half_thickness == pytest.approx(0.0045)
    assert config.center_distance == pytest.approx(0.1585)
    assert config.total_mass == pytest.approx(0.1873)
    assert config.handle_length == pytest.approx(0.100)


@pytest.mark.parametrize(
    "field",
    [
        "blade_width",
        "blade_length",
        "blade_thickness",
        "blade_mass",
        "handle_length",
        "handle_width",
        "handle_thickness",
        "handle_mass",
        "center_distance",
    ],
)
def test_rejects_non_finite_racket_field(field: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        RacketConfig.model_validate({field: float("inf")})

    error = exc_info.value.errors()[0]
    assert error["loc"] == (field,)
    assert error["type"] == "finite_number"


def test_rejects_non_positive_racket_dimension() -> None:
    with pytest.raises(ValidationError):
        RacketConfig(blade_width=0.0)


def test_rejects_blade_thicker_than_face() -> None:
    with pytest.raises(ValidationError):
        RacketConfig(blade_thickness=0.2)


def test_rejects_unknown_racket_field() -> None:
    with pytest.raises(ValidationError):
        RacketConfig.model_validate({"unknown": 1})


def test_ball_defaults_match_ittf() -> None:
    config = BallConfig()

    assert config.radius == pytest.approx(0.020)
    assert config.diameter == pytest.approx(0.040)
    assert config.mass == pytest.approx(0.0027)


@pytest.mark.parametrize("field", ["radius", "mass"])
def test_rejects_non_finite_ball_field(field: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        BallConfig.model_validate({field: float("nan")})

    error = exc_info.value.errors()[0]
    assert error["loc"] == (field,)
    assert error["type"] == "finite_number"


def test_rejects_non_positive_ball_dimension() -> None:
    with pytest.raises(ValidationError):
        BallConfig(radius=0.0)


def test_rejects_unknown_ball_field() -> None:
    with pytest.raises(ValidationError):
        BallConfig.model_validate({"unknown": 1})
