# Unitree G1 29 自由度模型

本目录包含 Unitree G1 的 MJCF 模型、许可证与 35 个 STL 网格的 SHA256 校验清单（`assets.sha256`）。

## 上游来源

- 仓库：[google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- 路径：`unitree_g1/g1_mjlab.xml`
- 固定 commit：`fb36886b3023db08c198264e1e9956ab202c3e3b`
- 许可证：BSD-3-Clause，见 [LICENSE](LICENSE)

## 网格资产准备

```bash
uv run table-tennis fetch-assets
uv run table-tennis fetch-assets --check
```

## 相对上游的变更

- 移除局部 `meshdir`，将 STL 路径统一为 `assets/` 前缀；
- 在 `right_wrist_yaw_link` 下挂载 `racket` body，并排除右手与球拍自碰撞；
- 移植同 commit `g1.xml` 中的 29 个位置执行器及关节 `armature`、`frictionloss`、`actuatorfrcrange` 参数；
- 球拍视觉网格关闭碰撞，改用扁圆柱拍面与盒体手柄碰撞体（详见 [`racket/README.md`](racket/README.md)）。

## 引用

使用本模型时需按上游仓库要求引用 MuJoCo Menagerie 与 Unitree G1 模型。
