# Unitree G1 29 自由度模型

本目录包含 Unitree G1 的 MJCF 模型定义、许可证和网格清单；按 `assets.sha256` 下载 35 个
STL 文件。

## 来源

- 仓库：[google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- 路径：`unitree_g1/g1_mjlab.xml`
- 固定 commit：`fb36886b3023db08c198264e1e9956ab202c3e3b`
- 许可证：BSD-3-Clause，见 [LICENSE](LICENSE)

## 网格资产

G1 使用 35 个 STL 网格，`assets.sha256` 固定它们的 SHA256。

下载或校验：

```bash
uv run python scripts/fetch_g1_assets.py
uv run python scripts/fetch_g1_assets.py --check
```

## 相对上游的修改

- 移除了 `meshdir` 并给网格路径加 `assets/` 前缀；
- 在右手腕添加 `racket` body，并排除右手与球拍的碰撞。

具体见 XML 注释和
[`racket/README.md`](racket/README.md)。

## 引用

如果使用 G1 模型，请按上游项目说明引用 MuJoCo Menagerie 和 Unitree G1 模型。
