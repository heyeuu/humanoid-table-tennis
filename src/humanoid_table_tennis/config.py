"""仿真场景的几何参数配置。

桌面尺寸与球网高度来自国际乒联，
长度单位：m，角度单位：rad。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TableConfig(BaseModel):
    """ITTF 标准球台的几何参数。"""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )

    length: float = Field(default=2.74, gt=0, description="桌面长边长度，单位 m")
    width: float = Field(default=1.525, gt=0, description="桌面短边宽度，单位 m")
    surface_height: float = Field(default=0.76, gt=0, description="桌面离地高度，单位 m")
    top_thickness: float = Field(default=0.025, gt=0, description="桌板厚度，单位 m")
    net_height: float = Field(default=0.1525, gt=0, description="球网高度，单位 m")
    net_side_overhang: float = Field(default=0.1525, ge=0, description="球网两侧伸出量，单位 m")

    @property
    def half_length(self) -> float:
        """桌面长边的一半。"""
        return self.length / 2.0

    @property
    def half_width(self) -> float:
        """桌面短边的一半。"""
        return self.width / 2.0

    @property
    def hit_plane_x(self) -> float:
        """虚拟击球面的 x 坐标。

        世界坐标系原点位于桌面中心正下方的地面，+x 指向对侧；机器人位于 x < 0 一侧。
        """
        return -self.half_length

    def world_to_table(self, point: Sequence[float]) -> tuple[float, float, float]:
        """将 world 坐标转换为桌面坐标。

        当前球台与 world 方向一致，仅存在 z 方向平移；坐标单位为米。
        """
        if len(point) != 3 or not all(
            isinstance(value, Real) and math.isfinite(value) for value in point
        ):
            raise ValueError(f"point 必须是三维有限数值，实际为 {point!r}")
        x, y, z = point
        return (x, y, z - self.surface_height)

    def table_to_world(self, point: Sequence[float]) -> tuple[float, float, float]:
        """将桌面坐标转换为 world 坐标。"""
        if len(point) != 3 or not all(
            isinstance(value, Real) and math.isfinite(value) for value in point
        ):
            raise ValueError(f"point 必须是三维有限数值，实际为 {point!r}")
        x, y, z = point
        return (x, y, z + self.surface_height)

    @model_validator(mode="after")
    def _validate_geometry(self) -> Self:
        if self.top_thickness >= self.surface_height:
            raise ValueError(
                f"top_thickness 必须小于 surface_height，实际 "
                f"top_thickness={self.top_thickness!r}, "
                f"surface_height={self.surface_height!r}"
            )
        return self
