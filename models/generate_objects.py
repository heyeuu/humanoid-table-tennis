"""生成参数化的球台与球 MJCF，尺寸单位为米。"""

import math
from numbers import Real
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco

from humanoid_table_tennis.config import BallConfig

# 桌面
TABLE_LENGTH = 2.74
TABLE_WIDTH = 1.525
TABLETOP_HEIGHT = 0.76
TABLETOP_THICKNESS = 0.025

# 桌腿
TABLE_LEG_WIDTH = 0.07
# 内缩量从桌边量到腿中心。
TABLE_LEG_END_INSET = 0.37
TABLE_LEG_SIDE_INSET = 0.2125

# 球网
NET_HEIGHT = 0.1525
NET_SIDE_OVERHANG = 0.1525
NET_THICKNESS = 0.008

# 桌面坐标系调试轴长度
TABLE_FRAME_AXIS_LENGTH = 0.2
TABLE_FRAME_AXIS_RADIUS = 0.003

# 桌面中心 site 的显示尺寸
TABLE_CENTER_SITE_SIZE = 0.02

MJCF_FLOAT_FORMAT = ".12g"


def mjcf_vector(*values: float) -> str:
    """将一组数值格式化为 MJCF 属性值。"""
    return " ".join(f"{value:{MJCF_FLOAT_FORMAT}}" for value in values)


def build_table_xml() -> str:
    """根据球台尺寸生成 MJCF 文本。"""
    positive_sizes = {
        "TABLE_LENGTH": TABLE_LENGTH,
        "TABLE_WIDTH": TABLE_WIDTH,
        "TABLETOP_THICKNESS": TABLETOP_THICKNESS,
        "TABLE_LEG_WIDTH": TABLE_LEG_WIDTH,
        "NET_HEIGHT": NET_HEIGHT,
        "NET_THICKNESS": NET_THICKNESS,
    }
    for name, value in positive_sizes.items():
        if not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} 必须是有限正数，实际为 {value!r}")

    non_negative = {
        "NET_SIDE_OVERHANG": NET_SIDE_OVERHANG,
        "TABLE_LEG_END_INSET": TABLE_LEG_END_INSET,
        "TABLE_LEG_SIDE_INSET": TABLE_LEG_SIDE_INSET,
    }
    for name, value in non_negative.items():
        if not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} 必须是有限非负数，实际为 {value!r}")

    if (
        not isinstance(TABLETOP_HEIGHT, Real)
        or not math.isfinite(TABLETOP_HEIGHT)
        or TABLETOP_HEIGHT <= TABLETOP_THICKNESS
    ):
        raise ValueError(
            f"TABLETOP_HEIGHT 必须为有限数且大于 TABLETOP_THICKNESS，"
            f"实际 TABLETOP_HEIGHT={TABLETOP_HEIGHT!r}, "
            f"TABLETOP_THICKNESS={TABLETOP_THICKNESS!r}"
        )

    table_half_length = TABLE_LENGTH / 2
    table_half_width = TABLE_WIDTH / 2
    tabletop_half_thickness = TABLETOP_THICKNESS / 2
    leg_half_width = TABLE_LEG_WIDTH / 2
    leg_half_height = (TABLETOP_HEIGHT - TABLETOP_THICKNESS) / 2
    leg_x = table_half_length - TABLE_LEG_END_INSET
    leg_y = table_half_width - TABLE_LEG_SIDE_INSET
    if not (
        leg_half_width <= leg_x <= table_half_length - leg_half_width
        and leg_half_width <= leg_y <= table_half_width - leg_half_width
    ):
        raise ValueError(
            f"桌腿位置不合法：leg_half_width={leg_half_width!r}, "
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
    tabletop_pos = mjcf_vector(0, 0, TABLETOP_HEIGHT - tabletop_half_thickness)
    table_center_pos = mjcf_vector(0, 0, TABLETOP_HEIGHT)
    axis_x = mjcf_vector(0, 0, TABLETOP_HEIGHT, TABLE_FRAME_AXIS_LENGTH, 0, TABLETOP_HEIGHT)
    axis_y = mjcf_vector(0, 0, TABLETOP_HEIGHT, 0, TABLE_FRAME_AXIS_LENGTH, TABLETOP_HEIGHT)
    axis_z = mjcf_vector(0, 0, TABLETOP_HEIGHT, 0, 0, TABLETOP_HEIGHT + TABLE_FRAME_AXIS_LENGTH)
    net_half_height = NET_HEIGHT / 2
    net_half_width = table_half_width + NET_SIDE_OVERHANG
    net_size = mjcf_vector(NET_THICKNESS / 2, net_half_width, net_half_height)
    net_pos = mjcf_vector(0, 0, TABLETOP_HEIGHT + net_half_height)

    return f"""<!-- 由 {Path(__file__).name} 生成；请在脚本中修改尺寸。 -->
<mujoco model="table_tennis_table">
  <worldbody>
    <!-- 原点在桌面中心正下方的地面，+x 指向对侧，+z 向上 -->
    <geom name="tabletop" type="box" size="{tabletop_size}"
          pos="{tabletop_pos}" rgba="0.10 0.30 0.55 1"/>
    <!-- 桌面坐标系：原点在球台上表面中心，方向与 world 坐标系一致 -->
    <site name="table_center" pos="{table_center_pos}" size="{TABLE_CENTER_SITE_SIZE}" rgba="1 1 0 1"/>
    <!-- 桌面坐标系调试轴：红=x（对侧），绿=y（机器人左侧），蓝=z（向上）。 -->
    <geom name="table_frame_x" type="capsule" fromto="{axis_x}"
          size="{TABLE_FRAME_AXIS_RADIUS}" rgba="1 0 0 1" contype="0" conaffinity="0"/>
    <geom name="table_frame_y" type="capsule" fromto="{axis_y}"
          size="{TABLE_FRAME_AXIS_RADIUS}" rgba="0 1 0 1" contype="0" conaffinity="0"/>
    <geom name="table_frame_z" type="capsule" fromto="{axis_z}"
          size="{TABLE_FRAME_AXIS_RADIUS}" rgba="0 0 1 1" contype="0" conaffinity="0"/>
    <!-- 桌腿 -->
{leg_elements}

    <!-- 球网（薄盒近似） -->
    <geom name="net" type="box" size="{net_size}"
          pos="{net_pos}" rgba="0.16 0.18 0.20 1"/>
  </worldbody>
</mujoco>
"""


def build_ball_xml(config: BallConfig | None = None) -> str:
    """生成 ITTF 标准球的 MJCF 文本。"""
    ball = BallConfig() if config is None else config
    radius = mjcf_vector(ball.radius)
    mass = mjcf_vector(ball.mass)
    return f"""<!-- 由 {Path(__file__).name} 生成；球只定义物理属性，不定义初始状态。 -->
<mujoco model="table_tennis_ball">
  <worldbody>
    <body name="ball">
      <freejoint name="ball_freejoint"/>
      <geom name="ball_geom" type="sphere" size="{radius}" mass="{mass}"
            rgba="1 0.45 0.05 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def write_xml(path: Path, xml: str) -> None:
    """校验 MJCF 后原子写入目标文件。"""
    mujoco.MjModel.from_xml_string(xml)
    temporary_path = None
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
    """生成球台和球的对象 MJCF。"""
    objects_dir = Path(__file__).with_name("objects")
    table_path = objects_dir / "table_tennis_table.xml"
    ball_path = objects_dir / "table_tennis_ball.xml"

    write_xml(table_path, build_table_xml())
    write_xml(ball_path, build_ball_xml())
    print(f"Generated {table_path.name} and {ball_path.name}")


if __name__ == "__main__":
    main()
