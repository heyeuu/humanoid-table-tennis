# 基于强化学习的人形机器人接打乒乓球控制仿真

基于 MuJoCo 与 Python 开展人形机器人接打乒乓球仿真建模、物理校准与深度强化学习控制研究。

## 当前内容

- 组合场景：ITTF 标准球台与球网、Unitree G1（29 自由度位置控制）+ 右手球拍（扁圆柱拍面 + 盒体手柄）、ITTF 40 mm 乒乓球。
- 物理校准：按 ITTF 30 cm 落球校准球-台阻尼，按经验线性模型校准固定球拍阻尼，验证球体椭球流体阻力系数。
- 运行时与入口：`Simulation` 运行时接口、交互式查看器与统一命令行入口 `table-tennis`（`python -m humanoid_table_tennis`）。

## 目录结构

```text
src/humanoid_table_tennis/
  __main__.py      # python -m humanoid_table_tennis 入口
  paths.py         # 项目共享路径
  config.py        # 球台、球、球拍、求解器与顶层仿真配置
  assets.py        # Unitree G1 网格资产校验与下载
  simulation/      # 无头 MuJoCo 仿真内核（场景加载、参数写入与 Simulation 运行时）
  reporting.py     # 通用实验元数据与时间戳 JSON 报告原子写入
  calibration.py   # 球台、球拍与球体阻力的物理校准与验证测量
  viewer.py        # 交互式 MuJoCo 场景查看器
  cli.py           # 统一命令行入口（play / fetch-assets / calibrate）
models/            # MJCF 对象、组合场景与参数化生成脚本
tests/             # 按模块划分的单元与物理一致性测试
doc/               # 物理参数与校准记录
```

## 快速开始

```bash
uv sync
uv run table-tennis fetch-assets
uv run pytest
```

启动交互查看器（快捷键：`Enter` 发球，`Backspace` 重置，`Space` 暂停/继续）：

```bash
uv run table-tennis play
```

## 物理校准

参数依据、校准方法及基线数据见 [doc/physics_parameters.md](doc/physics_parameters.md)。报告输出至 `outputs/`。

```bash
uv run table-tennis calibrate table
uv run table-tennis calibrate racket
uv run table-tennis calibrate ball
```

## 开发规范

协作与工程规范见 [AGENTS.md](AGENTS.md)。
