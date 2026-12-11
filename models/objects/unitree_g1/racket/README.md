# 乒乓球拍 STL

球拍几何基于第三方 3D 打印模型；本目录只包含组装后的 5 个网格。

| 项目 | 内容 |
|---|---|
| 来源 | [MakerWorld 模型 415170](https://makerworld.com/zh/models/415170-fully-3d-printable-ping-pong-paddle) |
| 作者 | `3d_printall` |
| 许可证 | CC BY-NC-ND |

## 文件

| 文件 | 内容 | 方向 |
|---|---|---|
| `racket_base.stl` | 底板 / 球拍芯 | — |
| `racket_handle_top.stl` | 上手柄半壳 | +y 侧 |
| `racket_handle_bottom.stl` | 下手柄半壳（镜像） | -y 侧 |
| `racket_rubber_red.stl` | 正面胶皮 | +y 侧 |
| `racket_rubber_black.stl` | 反面胶皮（镜像） | -y 侧 |

## 坐标系

球拍局部坐标系：`+x` 从拍柄末端指向拍面，`+y` 为拍面法向并朝红胶皮，
`+z` 为拍面宽度；原点位于拍柄末端、底板中面。

![球拍局部坐标系](docs/racket_frame.svg)

图：球拍局部坐标系

## 质量

MJCF 中球拍总质量为 0.187300 kg；质量分配见
[`RacketConfig`](../../../../src/humanoid_table_tennis/config.py) 和
[`g1_with_racket.xml`](../g1_with_racket.xml)。
