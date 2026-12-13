"""根据物理配置生成参数化球台与球对象的 MJCF 文件（单位：m）。"""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco

from humanoid_table_tennis.config import (
    BallConfig,
    TableConfig,
    geom_friction,
    require_non_negative_real,
    require_positive_real,
)
from humanoid_table_tennis.paths import BALL_MODEL_PATH, TABLE_MODEL_PATH

# 桌腿与结构辅助尺寸（内缩量由桌沿量至桌腿中心）
TABLE_LEG_WIDTH = 0.07
TABLE_LEG_END_INSET = 0.37
TABLE_LEG_SIDE_INSET = 0.2125
NET_THICKNESS = 0.008

# ITTF 球台标线与球网视觉细化尺寸（纯视觉，不参与碰撞）
BORDER_LINE_WIDTH = 0.02
CENTER_LINE_WIDTH = 0.003
LINE_THICKNESS = 0.0004
NET_TOP_TAPE_HEIGHT = 0.015
NET_TOP_TAPE_THICKNESS = 0.009
NET_POST_RADIUS = 0.006

# 桌面坐标系调试轴与中心标记显示尺寸（归入 group="4"，默认隐藏，查看器按 4 切换）
TABLE_FRAME_AXIS_LENGTH = 0.2
TABLE_FRAME_AXIS_RADIUS = 0.003
TABLE_CENTER_SITE_SIZE = 0.02

MJCF_FLOAT_FORMAT = ".12g"


def mjcf_vector(*values: float) -> str:
    """将数值序列格式化为空格分隔的 MJCF 属性字符串。"""
    return " ".join(f"{value:{MJCF_FLOAT_FORMAT}}" for value in values)


def build_table_xml(config: TableConfig | None = None) -> str:
    """根据 ``TableConfig`` 与结构尺寸常量生成球台 MJCF 文本。"""
    table = TableConfig() if config is None else config
    leg_width = require_positive_real(TABLE_LEG_WIDTH, "TABLE_LEG_WIDTH")
    net_thickness = require_positive_real(NET_THICKNESS, "NET_THICKNESS")
    leg_end_inset = require_non_negative_real(TABLE_LEG_END_INSET, "TABLE_LEG_END_INSET")
    leg_side_inset = require_non_negative_real(TABLE_LEG_SIDE_INSET, "TABLE_LEG_SIDE_INSET")

    table_half_length = table.half_length
    table_half_width = table.half_width
    tabletop_half_thickness = table.top_thickness / 2.0
    leg_half_width = leg_width / 2.0
    leg_half_height = (table.surface_height - table.top_thickness) / 2.0
    leg_x = table_half_length - leg_end_inset
    leg_y = table_half_width - leg_side_inset
    if not (
        leg_half_width <= leg_x <= table_half_length - leg_half_width
        and leg_half_width <= leg_y <= table_half_width - leg_half_width
    ):
        raise ValueError(
            f"桌腿位置超出桌板范围：leg_half_width={leg_half_width!r}, "
            f"leg_x={leg_x!r}, leg_y={leg_y!r}, "
            f"table_half_length={table_half_length!r}, "
            f"table_half_width={table_half_width!r}, "
            f"TABLE_LEG_END_INSET={TABLE_LEG_END_INSET!r}, "
            f"TABLE_LEG_SIDE_INSET={TABLE_LEG_SIDE_INSET!r}"
        )

    leg_size = mjcf_vector(leg_half_width, leg_half_width, leg_half_height)
    leg_geoms = []
    for end, x in (("near", -leg_x), ("far", leg_x)):
        for side, y in (("left", leg_y), ("right", -leg_y)):
            leg_pos = mjcf_vector(x, y, leg_half_height)
            leg_geoms.append(
                f'    <geom name="table_leg_{end}_{side}" type="box" size="{leg_size}"\n'
                f'          pos="{leg_pos}" rgba="0.22 0.24 0.27 1"/>'
            )
    leg_elements = "\n".join(leg_geoms)

    tabletop_size = mjcf_vector(table_half_length, table_half_width, tabletop_half_thickness)
    tabletop_pos = mjcf_vector(0.0, 0.0, table.surface_height - tabletop_half_thickness)
    tabletop_friction = mjcf_vector(*geom_friction(table.surface_friction))
    net_friction = mjcf_vector(*geom_friction(table.net_friction))

    border_width = require_positive_real(BORDER_LINE_WIDTH, "BORDER_LINE_WIDTH")
    center_line_width = require_positive_real(CENTER_LINE_WIDTH, "CENTER_LINE_WIDTH")
    line_half_thickness = require_positive_real(LINE_THICKNESS, "LINE_THICKNESS") / 2.0
    if border_width >= table_half_width or border_width >= table_half_length:
        raise ValueError(
            f"球台边线宽度超出桌面尺寸：BORDER_LINE_WIDTH={BORDER_LINE_WIDTH!r}, "
            f"table_half_length={table_half_length!r}, table_half_width={table_half_width!r}"
        )
    line_z = table.surface_height + line_half_thickness
    sideline_size = mjcf_vector(table_half_length, border_width / 2.0, line_half_thickness)
    sideline_y = table_half_width - border_width / 2.0
    endline_size = mjcf_vector(
        border_width / 2.0, table_half_width - border_width, line_half_thickness
    )
    endline_x = table_half_length - border_width / 2.0
    center_line_size = mjcf_vector(
        table_half_length - border_width, center_line_width / 2.0, line_half_thickness
    )
    sideline_left_pos = mjcf_vector(0.0, sideline_y, line_z)
    sideline_right_pos = mjcf_vector(0.0, -sideline_y, line_z)
    endline_near_pos = mjcf_vector(-endline_x, 0.0, line_z)
    endline_far_pos = mjcf_vector(endline_x, 0.0, line_z)
    center_line_pos = mjcf_vector(0.0, 0.0, line_z)

    table_center_pos = mjcf_vector(0.0, 0.0, table.surface_height)
    axis_x = mjcf_vector(
        0.0, 0.0, table.surface_height, TABLE_FRAME_AXIS_LENGTH, 0.0, table.surface_height
    )
    axis_y = mjcf_vector(
        0.0, 0.0, table.surface_height, 0.0, TABLE_FRAME_AXIS_LENGTH, table.surface_height
    )
    axis_z = mjcf_vector(
        0.0, 0.0, table.surface_height, 0.0, 0.0, table.surface_height + TABLE_FRAME_AXIS_LENGTH
    )
    net_half_height = table.net_height / 2.0
    net_half_width = table_half_width + table.net_side_overhang
    net_size = mjcf_vector(net_thickness / 2.0, net_half_width, net_half_height)
    net_pos = mjcf_vector(0.0, 0.0, table.surface_height + net_half_height)

    net_tape_half_height = require_positive_real(NET_TOP_TAPE_HEIGHT, "NET_TOP_TAPE_HEIGHT") / 2.0
    net_tape_half_thickness = (
        require_positive_real(NET_TOP_TAPE_THICKNESS, "NET_TOP_TAPE_THICKNESS") / 2.0
    )
    net_post_radius = require_positive_real(NET_POST_RADIUS, "NET_POST_RADIUS")
    net_tape_size = mjcf_vector(net_tape_half_thickness, net_half_width, net_tape_half_height)
    net_tape_pos = mjcf_vector(
        0.0, 0.0, table.surface_height + table.net_height - net_tape_half_height
    )
    net_mesh_size = mjcf_vector(net_half_height, net_half_width, 0.001)
    net_post_size = mjcf_vector(net_post_radius, net_half_height)
    net_post_left_pos = mjcf_vector(0.0, net_half_width, table.surface_height + net_half_height)
    net_post_right_pos = mjcf_vector(0.0, -net_half_width, table.surface_height + net_half_height)

    return f"""<!-- 由 {Path(__file__).name} 自动生成，参数来源为 TableConfig。 -->
<mujoco model="table_tennis_table">
  <asset>
    <texture name="table_net_texture" type="2d" builtin="flat" mark="edge"
             rgb1="0.10 0.12 0.15" rgb2="0.10 0.12 0.15" markrgb="0.88 0.90 0.92"
             width="16" height="16"/>
    <material name="table_net_material" texture="table_net_texture"
              texuniform="true" texrepeat="45 45" rgba="1 1 1 0.65"/>
  </asset>
  <worldbody>
    <!-- 世界坐标原点位于桌面中心正下方地面，+x 指向对侧，+z 向上 -->
    <geom name="tabletop" type="box" size="{tabletop_size}"
          pos="{tabletop_pos}" friction="{tabletop_friction}" rgba="0.10 0.30 0.55 1"/>
    <!-- ITTF 白色边线（2 cm）、端线（2 cm）与双打中线（3 mm），纯视觉不参与碰撞 -->
    <geom name="table_sideline_left" type="box" size="{sideline_size}"
          pos="{sideline_left_pos}" rgba="0.95 0.96 0.96 1"
          contype="0" conaffinity="0" group="2"/>
    <geom name="table_sideline_right" type="box" size="{sideline_size}"
          pos="{sideline_right_pos}" rgba="0.95 0.96 0.96 1"
          contype="0" conaffinity="0" group="2"/>
    <geom name="table_endline_near" type="box" size="{endline_size}"
          pos="{endline_near_pos}" rgba="0.95 0.96 0.96 1"
          contype="0" conaffinity="0" group="2"/>
    <geom name="table_endline_far" type="box" size="{endline_size}"
          pos="{endline_far_pos}" rgba="0.95 0.96 0.96 1"
          contype="0" conaffinity="0" group="2"/>
    <geom name="table_center_line" type="box" size="{center_line_size}"
          pos="{center_line_pos}" rgba="0.95 0.96 0.96 1"
          contype="0" conaffinity="0" group="2"/>
    <!-- 桌面坐标系调试标记（归入 group="4"，查看器按 4 切换）：原点位于上表面中心，红=+x，绿=+y，蓝=+z -->
    <site name="table_center" pos="{table_center_pos}" size="{TABLE_CENTER_SITE_SIZE}"
          rgba="1 1 0 1" group="4"/>
    <geom name="table_frame_x" type="capsule" fromto="{axis_x}"
          size="{TABLE_FRAME_AXIS_RADIUS}" rgba="1 0 0 1"
          contype="0" conaffinity="0" group="4"/>
    <geom name="table_frame_y" type="capsule" fromto="{axis_y}"
          size="{TABLE_FRAME_AXIS_RADIUS}" rgba="0 1 0 1"
          contype="0" conaffinity="0" group="4"/>
    <geom name="table_frame_z" type="capsule" fromto="{axis_z}"
          size="{TABLE_FRAME_AXIS_RADIUS}" rgba="0 0 1 1"
          contype="0" conaffinity="0" group="4"/>
    <!-- 桌腿 -->
{leg_elements}

    <!-- 球网（薄盒物理碰撞，归入碰撞组 group="3"）与纯视觉网格面、网带、网柱 -->
    <geom name="net" type="box" size="{net_size}"
          pos="{net_pos}" friction="{net_friction}"
          group="3" rgba="0.10 0.12 0.15 0.25"/>
    <geom name="net_mesh" type="box" size="{net_mesh_size}"
          pos="{net_pos}" quat="0.70710678 0 0.70710678 0"
          material="table_net_material" contype="0" conaffinity="0" group="2"/>
    <geom name="net_top_tape" type="box" size="{net_tape_size}"
          pos="{net_tape_pos}" rgba="0.95 0.96 0.96 1"
          contype="0" conaffinity="0" group="2"/>
    <geom name="net_post_left" type="cylinder" size="{net_post_size}"
          pos="{net_post_left_pos}" rgba="0.22 0.24 0.27 1"
          contype="0" conaffinity="0" group="2"/>
    <geom name="net_post_right" type="cylinder" size="{net_post_size}"
          pos="{net_post_right_pos}" rgba="0.22 0.24 0.27 1"
          contype="0" conaffinity="0" group="2"/>
  </worldbody>
</mujoco>
"""


def build_ball_xml(config: BallConfig | None = None) -> str:
    """根据 ``BallConfig`` 生成乒乓球 MJCF 文本。"""
    ball = BallConfig() if config is None else config
    radius = mjcf_vector(ball.radius)
    mass = mjcf_vector(ball.mass)
    inertia = mjcf_vector(ball.moment_of_inertia)
    fluid_coefficients = mjcf_vector(*ball.fluid_coefficients)
    return f"""<!-- 由 {Path(__file__).name} 自动生成，参数来源为 BallConfig。 -->
<mujoco model="table_tennis_ball">
  <worldbody>
    <body name="ball">
      <inertial pos="0 0 0" mass="{mass}"
                diaginertia="{inertia} {inertia} {inertia}"/>
      <freejoint name="ball_freejoint"/>
      <geom name="ball_geom" type="sphere" size="{radius}"
            shellinertia="false" fluidshape="ellipsoid"
            fluidcoef="{fluid_coefficients}" rgba="1 0.45 0.05 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def write_xml(path: Path, xml: str) -> None:
    """编译校验 MJCF 文本后原子写入目标路径。"""
    mujoco.MjModel.from_xml_string(xml)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(xml)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    """生成球台与乒乓球对象 MJCF 文件。"""
    write_xml(TABLE_MODEL_PATH, build_table_xml())
    write_xml(BALL_MODEL_PATH, build_ball_xml())
    print(f"已生成 {TABLE_MODEL_PATH.name} 与 {BALL_MODEL_PATH.name}")


if __name__ == "__main__":
    main()
