"""物理对象、材料模型、接触求解器与顶层仿真配置。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_TORSIONAL_FRICTION = 0.005
DEFAULT_ROLLING_FRICTION = 0.0001


class StrictConfig(BaseModel):
    """不可变、禁止未知字段与非有限浮点数的配置基类。"""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )


def require_finite_real(value: object, name: str) -> float:
    """校验并返回有限实数，拒绝布尔值。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} 必须是有限数值，实际为 {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} 必须是有限数值，实际为 {value!r}")
    return numeric


def require_positive_real(value: object, name: str) -> float:
    """校验并返回有限正实数。"""
    numeric = require_finite_real(value, name)
    if numeric <= 0.0:
        raise ValueError(f"{name} 必须是有限正数，实际为 {value!r}")
    return numeric


def require_non_negative_real(value: object, name: str) -> float:
    """校验并返回有限非负实数。"""
    numeric = require_finite_real(value, name)
    if numeric < 0.0:
        raise ValueError(f"{name} 必须是有限非负数，实际为 {value!r}")
    return numeric


def require_finite_sequence(values: Sequence[float], name: str) -> list[float]:
    """校验非空有限实数序列并返回浮点列表。"""
    if not values:
        raise ValueError(f"{name} 不能为空")
    return [require_finite_real(value, name) for value in values]


def require_positive_sequence(values: Sequence[float], name: str) -> list[float]:
    """校验非空有限正实数序列并返回浮点列表。"""
    if not values:
        raise ValueError(f"{name} 不能为空")
    return [require_positive_real(value, name) for value in values]


def require_point3(point: Sequence[float], name: str = "point") -> tuple[float, float, float]:
    """校验并返回三维有限实数坐标。"""
    if len(point) != 3:
        raise ValueError(f"{name} 必须是三维有限数值，实际为 {point!r}")
    coords: list[float] = []
    for value in point:
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} 必须是三维有限数值，实际为 {point!r}")
        coords.append(float(value))
    return (coords[0], coords[1], coords[2])


def geom_friction(sliding: float) -> tuple[float, float, float]:
    """构造 MuJoCo 几何体 3 维摩擦向量 (sliding, torsional, rolling)。"""
    return (sliding, DEFAULT_TORSIONAL_FRICTION, DEFAULT_ROLLING_FRICTION)


def pair_friction(sliding: float) -> tuple[float, float, float, float, float]:
    """构造 MuJoCo 接触对 5 维摩擦向量 (slide1, slide2, spin, roll1, roll2)。"""
    return (
        sliding,
        sliding,
        DEFAULT_TORSIONAL_FRICTION,
        DEFAULT_ROLLING_FRICTION,
        DEFAULT_ROLLING_FRICTION,
    )


class LinearRestitution(StrictConfig):
    """法向恢复系数随入射速度线性衰减模型：e(v) = intercept + slope_per_mps * v。

    默认参数取自 40 mm 乒乓球对夹紧反胶的拟合结果（Kawazoe & Suzuki）。
    """

    intercept: float = Field(default=0.8473, gt=0, lt=1, description="零速度恢复系数")
    slope_per_mps: float = Field(default=-0.0161, le=0, description="单位速度变化量 (s/m)")

    def at_speed(self, speed: float) -> float:
        """计算给定非负法向入射速度 (m/s) 对应的恢复系数。"""
        numeric_speed = require_non_negative_real(speed, "speed")
        restitution = self.intercept + self.slope_per_mps * numeric_speed
        if not 0.0 < restitution < 1.0:
            raise ValueError(
                f"恢复系数超出 (0, 1)：speed={speed!r}, restitution={restitution!r}, "
                f"intercept={self.intercept!r}, slope_per_mps={self.slope_per_mps!r}"
            )
        return restitution


class ContactSolverConfig(StrictConfig):
    """MuJoCo 直接刚度/阻尼格式接触求解器参数（solref = (-stiffness, -damping)）。"""

    stiffness: float = Field(default=1.0e6, gt=0, description="接触刚度 (N/m)")
    damping: float = Field(default=65.0, ge=0, description="接触阻尼 (N·s/m)")
    solimp: tuple[float, float, float, float, float] = Field(
        default=(0.98, 0.99, 0.001, 0.5, 2.0),
        description="约束阻抗参数 (dmin, dmax, width, midpoint, power)",
    )
    solreffriction: tuple[float, float] | None = Field(
        default=None,
        description="摩擦方向参考加速度；None 表示使用 MuJoCo 默认值",
    )

    @property
    def solref(self) -> tuple[float, float]:
        return (-self.stiffness, -self.damping)

    @model_validator(mode="after")
    def _validate_solimp(self) -> Self:
        dmin, dmax, width, midpoint, power = self.solimp
        if not (0.0 < dmin <= 1.0 and 0.0 < dmax <= 1.0):
            raise ValueError(f"solimp 的 dmin/dmax 必须在 (0, 1]，实际为 {self.solimp!r}")
        if dmin > dmax:
            raise ValueError(f"solimp 要求 dmin <= dmax，实际为 {self.solimp!r}")
        if width <= 0.0:
            raise ValueError(f"solimp 的 width 必须为正，实际为 {self.solimp!r}")
        if not (0.0 < midpoint < 1.0):
            raise ValueError(f"solimp 的 midpoint 必须在 (0, 1)，实际为 {self.solimp!r}")
        if power < 1.0:
            raise ValueError(f"solimp 的 power 不能小于 1，实际为 {self.solimp!r}")
        return self


class TableConfig(StrictConfig):
    """ITTF 标准球台几何与材料参数。"""

    length: float = Field(default=2.74, gt=0, description="桌面长边长度 (m)")
    width: float = Field(default=1.525, gt=0, description="桌面短边宽度 (m)")
    surface_height: float = Field(default=0.76, gt=0, description="桌面离地高度 (m)")
    top_thickness: float = Field(default=0.025, gt=0, description="桌板厚度 (m)")
    net_height: float = Field(default=0.1525, gt=0, description="球网高度 (m)")
    net_side_overhang: float = Field(default=0.1525, ge=0, description="球网两侧伸出量 (m)")
    surface_friction: float = Field(default=0.25, ge=0, description="台面滑动摩擦系数")
    net_friction: float = Field(default=0.5, ge=0, description="球网滑动摩擦系数")
    coefficient_of_restitution: float = Field(
        default=0.876,
        gt=0,
        lt=1,
        description="对标准 40 mm 球的法向恢复系数",
    )

    @property
    def half_length(self) -> float:
        return self.length / 2.0

    @property
    def half_width(self) -> float:
        return self.width / 2.0

    @property
    def hit_plane_x(self) -> float:
        """机器人侧桌沿所在击球面的 x 坐标（world 原点在桌面中心正下方地面，+x 指向对侧）。"""
        return -self.half_length

    def world_to_table(self, point: Sequence[float]) -> tuple[float, float, float]:
        """将 world 坐标转换为以桌面中心为原点的桌面坐标 (m)。"""
        x, y, z = require_point3(point, "point")
        return (x, y, z - self.surface_height)

    def table_to_world(self, point: Sequence[float]) -> tuple[float, float, float]:
        """将桌面坐标转换为 world 坐标 (m)。"""
        x, y, z = require_point3(point, "point")
        return (x, y, z + self.surface_height)

    @model_validator(mode="after")
    def _validate_geometry(self) -> Self:
        if self.top_thickness >= self.surface_height:
            raise ValueError(
                f"top_thickness 必须小于 surface_height："
                f"top_thickness={self.top_thickness!r}, "
                f"surface_height={self.surface_height!r}"
            )
        return self


class BallConfig(StrictConfig):
    """ITTF 标准 40 mm 乒乓球物理与流体参数。"""

    radius: float = Field(default=0.020, gt=0, description="球半径 (m)")
    mass: float = Field(default=0.0027, gt=0, description="球质量 (kg)")
    fluid_coefficients: tuple[float, float, float, float, float] = Field(
        default=(0.235, 0.25, 0.0, 1.0, 1.0),
        description="MuJoCo 椭球流体模型系数 (blunt, slender, angular, kutta, magnus)",
    )

    @property
    def diameter(self) -> float:
        return 2.0 * self.radius

    @property
    def moment_of_inertia(self) -> float:
        """薄壳球转动惯量 (2/3 m r², kg·m²)。"""
        return (2.0 / 3.0) * self.mass * self.radius**2

    @model_validator(mode="after")
    def _validate_fluid_coefficients(self) -> Self:
        if any(value < 0.0 for value in self.fluid_coefficients):
            raise ValueError(f"fluid_coefficients 不能为负，实际为 {self.fluid_coefficients!r}")
        return self


class RacketConfig(StrictConfig):
    """右手球拍几何尺寸、质量分配与胶皮材料参数。

    默认尺寸与球拍 STL 外形对齐：底板厚 7 mm，双面各 1 mm 胶皮（总厚 9 mm），
    有效拍面半径 75 mm（中心位于 x = 175 mm），手柄长 100 mm、总厚 23 mm，总质量 0.1873 kg。
    """

    blade_radius: float = Field(default=0.075, gt=0, description="拍面碰撞圆柱半径 (m)")
    blade_thickness: float = Field(default=0.007, gt=0, description="底板厚度 (m)")
    blade_mass: float = Field(default=0.1554, gt=0, description="拍面与双面胶皮质量 (kg)")
    handle_length: float = Field(default=0.100, gt=0, description="手柄长度 (m)")
    handle_width: float = Field(default=0.030, gt=0, description="手柄宽度 (m)")
    handle_thickness: float = Field(default=0.023, gt=0, description="手柄厚度 (m)")
    handle_mass: float = Field(default=0.0319, gt=0, description="手柄半壳总质量 (kg)")
    center_distance: float = Field(
        default=0.175, gt=0, description="拍面中心到球拍 body 原点的距离 (m)"
    )
    rubber_thickness: float = Field(default=0.001, gt=0, description="单面胶皮厚度 (m)")
    rubber_friction: float = Field(default=0.8, ge=0, description="胶皮滑动摩擦系数")
    restitution_model: LinearRestitution = Field(
        default_factory=LinearRestitution,
        description="法向恢复系数随入射速度衰减模型",
    )

    @property
    def blade_diameter(self) -> float:
        return 2.0 * self.blade_radius

    @property
    def collision_thickness(self) -> float:
        """含双面胶皮的拍面碰撞总厚度 (m)。"""
        return self.blade_thickness + 2.0 * self.rubber_thickness

    @property
    def blade_collision_size(self) -> tuple[float, float]:
        """MuJoCo 拍面圆柱碰撞体尺寸 (radius, half_height)。"""
        return (self.blade_radius, self.collision_thickness / 2.0)

    @property
    def handle_collision_size(self) -> tuple[float, float, float]:
        """球拍局部坐标系下手柄碰撞盒半尺寸 (x, y, z)。"""
        return (
            self.handle_length / 2.0,
            self.handle_thickness / 2.0,
            self.handle_width / 2.0,
        )

    @property
    def total_mass(self) -> float:
        return self.blade_mass + self.handle_mass

    @model_validator(mode="after")
    def _validate_geometry(self) -> Self:
        if self.collision_thickness >= self.blade_diameter:
            raise ValueError(
                f"含胶皮碰撞厚度必须小于拍面直径："
                f"collision_thickness={self.collision_thickness!r}, "
                f"blade_diameter={self.blade_diameter!r}"
            )
        return self


class SimulationConfig(StrictConfig):
    """组合场景的对象参数、接触求解器与运行时步进配置。"""

    table: TableConfig = Field(default_factory=TableConfig)
    ball: BallConfig = Field(default_factory=BallConfig)
    racket: RacketConfig = Field(default_factory=RacketConfig)
    timestep: float = Field(default=0.001, gt=0, description="物理步长 (s)")
    control_frequency: float = Field(default=50.0, gt=0, description="控制频率 (Hz)")
    integrator: Literal["implicitfast"] = Field(default="implicitfast")
    cone: Literal["elliptic"] = Field(default="elliptic")
    air_density: float = Field(default=1.225, gt=0, description="空气密度 (kg/m³)")
    air_viscosity: float = Field(default=1.8e-5, gt=0, description="空气动力粘度 (Pa·s)")
    ball_table_solver: ContactSolverConfig = Field(
        default_factory=lambda: ContactSolverConfig(
            stiffness=1.0e6,
            damping=65.0,
            solimp=(0.98, 0.99, 0.001, 0.5, 2.0),
            solreffriction=(-0.0, -200.0),
        )
    )
    ball_racket_solver: ContactSolverConfig = Field(
        default_factory=lambda: ContactSolverConfig(
            stiffness=1.0e6,
            damping=200.0,
            solimp=(0.98, 0.99, 0.001, 0.5, 2.0),
        )
    )
    ball_net_solver: ContactSolverConfig = Field(
        default_factory=lambda: ContactSolverConfig(
            stiffness=3.0e5,
            damping=700.0,
            solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
        )
    )

    @property
    def control_decimation(self) -> int:
        """每个控制周期包含的物理步数。"""
        steps = 1.0 / (self.control_frequency * self.timestep)
        rounded = round(steps)
        if not math.isclose(steps, rounded, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"control_frequency 与 timestep 无法整除："
                f"control_frequency={self.control_frequency!r}, "
                f"timestep={self.timestep!r}, steps={steps!r}"
            )
        return int(rounded)

    @model_validator(mode="after")
    def _validate_control(self) -> Self:
        if self.control_frequency > 1.0 / self.timestep:
            raise ValueError(
                f"control_frequency 不能高于物理步进频率："
                f"control_frequency={self.control_frequency!r}, "
                f"timestep={self.timestep!r}"
            )
        _ = self.control_decimation
        return self
