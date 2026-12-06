# 基于强化学习的人形机器人接打乒乓球控制仿真

## 项目简介

本项目为毕业设计课题，基于 MuJoCo 和 Python，研究深度强化学习在人形机器人接打乒乓球任务中的应用，开展机器人建模、运动控制、策略训练及仿真实验。

## 研究目标

- 搭建人形机器人乒乓球仿真环境。
- 研究基于深度强化学习的接打乒乓球控制方法。
- 开展策略训练、仿真测试及实验分析。
- 完成毕业设计相关研究成果与论文。

## 开发说明

项目处于初期研究与开发阶段。AI 协作规范见 [AGENTS.md](AGENTS.md)。

### 开发环境

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

```powershell
uv sync --locked
uv run pre-commit install
```

### 质量检查

```powershell
uv run pre-commit run --all-files
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov --cov-report=term-missing
```

### 分支与 PR

- 从 `main` 开分支开发，不直接提交 `main`。
- 提交前通过上述质量检查。
- 通过 Pull Request 合并，使用 Squash merge。

### 静态球场

在仓库根目录打开场景：

```powershell
uv run --locked python -m mujoco.viewer --mjcf=models/table_tennis_scene.xml
```

调整尺寸时，修改 [生成脚本](models/generate_table_tennis_scene.py) 顶部以米为单位的参数，再重新生成 MJCF：

```powershell
uv run --locked python models/generate_table_tennis_scene.py
```
