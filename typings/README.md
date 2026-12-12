# 本地类型 Stub

MuJoCo 4.1 未内置 `py.typed` 或 `.pyi` 类型声明文件。本目录声明项目实际调用的 MuJoCo API 子集，以支持 `mypy --strict` 静态类型检查。

- 新增 MuJoCo API 调用时同步补充 `typings/mujoco/` 对应声明。
- 本目录仅用于静态类型检查，不影响运行时行为。
