# 乒乓球拍 STL 资产

本目录包含乒乓球拍装配体的 5 个视觉 STL 网格。

| 项目 | 内容 |
|---|---|
| 来源 | [MakerWorld 模型 415170](https://makerworld.com/zh/models/415170-fully-3d-printable-ping-pong-paddle) |
| 作者 | `3d_printall` |
| 许可证 | CC BY-NC-ND |

## 网格文件

| 文件 | 部件 | 方向 |
|---|---|---|
| `racket_base.stl` | 底板 | — |
| `racket_handle_top.stl` | 上手柄半壳 | +y 侧 |
| `racket_handle_bottom.stl` | 下手柄半壳（镜像） | -y 侧 |
| `racket_rubber_red.stl` | 正面胶皮 | +y 侧 |
| `racket_rubber_black.stl` | 反面胶皮（镜像） | -y 侧 |

## 局部坐标系

原点位于拍柄末端底板中面：`+x` 由拍柄末端指向拍面，`+y` 为拍面法向（指向红色胶皮），`+z` 沿拍面宽度方向。

![球拍局部坐标系](docs/racket_frame.svg)

## 质量与碰撞模型

- 总质量为 0.187300 kg，部件质量分配见 [`RacketConfig`](../../../../src/humanoid_table_tennis/config.py) 与 [`g1_with_racket.xml`](../g1_with_racket.xml)。
- 5 个 STL 网格仅用于可视化（`contype="0" conaffinity="0"`）。仿真碰撞由 `racket_blade_collision`（扁圆柱，半径 75 mm、总厚 9 mm，含 7 mm 底板与双面 1 mm 胶皮，中心 `x = 175 mm`）与 `racket_handle_collision`（盒体，100 mm × 23 mm × 30 mm）承担，兼顾拍面轮廓贴合与解析碰撞效率。
