# 本地类型 stub

MuJoCo 4.1 没有提供 `py.typed` 或 `.pyi` 文件，mypy 会把它视为 untyped 模块。
本目录只声明项目实际使用的 MuJoCo API 子集，保证 mypy 能检查我们自己的代码。

- 新增 MuJoCo 调用时，同步扩展 `typings/mujoco/`。
- 本目录不影响运行时；真实行为由 pytest 验证。
- 不追求覆盖完整 MuJoCo API，避免维护一个与上游脱节的巨大 stub。
