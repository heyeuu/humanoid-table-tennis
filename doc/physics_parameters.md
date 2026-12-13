# 仿真物理参数与校准

默认参数由 `SimulationConfig`、`TableConfig`、`BallConfig` 与 `RacketConfig` 定义，与 MJCF 文件保持同步并由测试校验。材料恢复系数经 `calibration` 模块标定为 MuJoCo 接触求解器参数。

## 1. 默认参数

### 球台

| 参数 | 默认值 | 来源 / 说明 |
|---|---:|---|
| 长度 × 宽度 × 台面高度 | 2.74 m × 1.525 m × 0.76 m | ITTF Laws 2.1 |
| 白色边线 / 端线 / 双打中线宽度 | 2 cm / 2 cm / 3 mm | ITTF Laws 2.1.4–2.1.5（纯视觉，无碰撞） |
| 球网高度 / 两侧伸出量 | 0.1525 m / 0.1525 m | ITTF Laws 2.2（物理碰撞盒归入 `group="3"`，视觉叠加网格面、15 mm 白网带与网柱） |
| 台面滑动摩擦 `μ` | 0.25 | Nakashima et al. 2010 |
| 球-台法向恢复系数 | 0.876 | 由 ITTF 2.1.3 30 cm → 23 cm 换算 |
| 球-台求解器刚度 / 阻尼 | 1.0e6 N/m / 65 N·s/m | 直接格式 `solref`，阻尼按 30 cm 落球校准 |
| 球-台求解器 `solimp` | 0.98 0.99 0.001 0.5 2 | 公开 MuJoCo 球台模型参数 |
| 球网滑动摩擦 `μ` | 0.5 | 织物球网经验近似 |
| 球-网求解器刚度 / 阻尼 | 3.0e5 N/m / 700 N·s/m | 高阻尼低弹性薄盒近似，抑制高速穿透并吸收法向动能 |
| 球-网求解器 `solimp` | 0.9 0.95 0.001 0.5 2 | 较球台更柔顺的约束阻抗，无重力 2–15 m/s 五相位实测 `e ≈ 0.14–0.18`、最大穿透 ≤ 8.7 mm、零穿透 |

### 球

| 参数 | 默认值 | 来源 / 说明 |
|---|---:|---|
| 直径 / 质量 | 40 mm / 2.7 g | ITTF Laws 2.3 |
| 转动惯量 | `2/3 m r² = 7.2e-7 kg·m²` | 薄壳球模型 |
| `fluidcoef` | 0.235 0.25 0.0 1.0 1.0 | 公开 MuJoCo 椭球流体参数 |
| 实测阻力系数 `C_D` | 0.472 | 2–15 m/s 测量值（文献约 0.4–0.5） |

### 球拍

| 参数 | 默认值 | 来源 / 说明 |
|---|---:|---|
| 总质量 | 0.1873 kg | 部件分配见 `RacketConfig` |
| 拍面碰撞圆柱尺寸（半径 × 半厚） | 0.075 m × 0.0045 m | 直径 150 mm × 总厚 9 mm（7 mm 底板 + 双面 1 mm 胶皮），中心 `x = 175 mm` |
| 手柄碰撞盒半尺寸 | 0.05 × 0.0115 × 0.015 m | 100 × 23 × 30 mm |
| 胶皮滑动摩擦 `μ` | 0.8 | 反胶文献范围 0.4–2.1 的常数近似 |
| 法向恢复系数模型 | `e(v) = 0.8473 - 0.0161 v` | Kawazoe & Suzuki 线性拟合 |
| 球-拍求解器刚度 / 阻尼 | 1.0e6 N/m / 200 N·s/m | 直接格式 `solref`，以 5 m/s 为校准基准 |

### 仿真运行时

| 参数 | 默认值 | 说明 |
|---|---:|---|
| 物理步长 / 控制频率 | 0.001 s / 50 Hz | 每控制周期 20 物理步（与 HITTER 接口一致） |
| 积分器 / 接触锥 | `implicitfast` / `elliptic` | 高刚度接触稳定性与椭圆摩擦锥 |
| 空气密度 / 动力粘度 | 1.225 kg/m³ / 1.8e-5 Pa·s | 标准海平面空气参数 |

## 2. 校准协议与基线测量

校准与验证脚本均向 `outputs/` 写入带 UTC 时间戳的 JSON 报告，记录 `SimulationConfig` 快照、候选参数、相位样本统计及 Git commit 信息。调整材料参数后需重新运行对应校准脚本并更新求解器阻尼。

### 球台回弹（`uv run table-tennis calibrate table`）

按 ITTF 30 cm 落球协议释放球体，测量首次碰撞后的最高点；目标高度为 `coefficient_of_restitution² × 0.30`（默认 `0.2302 m`）。默认参数下 5 个接触相位的基线测量：

| 指标 | 测量值 |
|---|---:|
| 回弹高度（均值 ± 标准差） | 0.2305 ± 0.0064 m |
| 最小 / 最大回弹高度 | 0.2205 / 0.2397 m |
| 最大穿透深度 | 2.23 mm |
| 撞击速度 | 约 -2.38 m/s |

对比高弹性球台（如 Nakashima et al. 2010 的 `e ≈ 0.93`）时，可覆盖 `ball_table_solver.damping`（约 17 N·s/m）并重新扫描。

### 球拍恢复系数（`uv run table-tennis calibrate racket`）

无重力下对固定拍面进行法向碰撞测试，默认阻尼（200 N·s/m）在 5 个接触相位下的基线测量：

| 入射速度 | 模型目标 | 测量值（均值 ± 标准差） | 最大穿透深度 |
|---:|---:|---:|---:|
| 5 m/s | 0.767 | 0.736 ± 0.046 | 4.0 mm |
| 10 m/s | 0.686 | 0.788 ± 0.051 | 9.0 mm |
| 15 m/s | 0.606 | 0.719 ± 0.048 | 12.0 mm |

### 球体阻力（`uv run table-tennis calibrate ball`）

无重力下读取 `qfrc_fluid`，按 `C_D = 2 F_D / (ρ A v²)` 计算，2–15 m/s 范围内实测 `C_D = 0.472`。

## 3. 模型局限

1. 固定 `solref` 无法表达橡胶恢复系数随入射速度下降的非线性：当前参数在 5 m/s 附近贴合目标，在 10–15 m/s 偏高约 0.10–0.11；如需速度相关反弹，需引入自定义接触或事件驱动反弹模型。
2. 胶皮摩擦采用常数 0.8 近似，未建模法向载荷与胶皮类型相关性。
3. 球台默认按 ITTF 标称 23 cm 回弹校准，不同实体球台存在弹性差异。
4. 球拍 STL 仅用于可视化，碰撞由扁圆柱拍面与盒体手柄解析原语近似，兼顾轮廓贴合与高速击球稳定性。
5. 球网物理采用 8 mm 薄盒配合高阻尼接触对近似柔性织物吸能（相比默认接触在 ≥ 5 m/s 下会直接穿透网面，当前参数在 2–15 m/s 内零穿透且实测恢复系数约 0.14–0.18），未建模网绳弹性形变与局部兜网效应。
6. 旋转与 Magnus 效应沿用公开流体参数，后续策略训练需将其纳入敏感性分析。

## 4. 参考文献

- ITTF Laws of Table Tennis 2.1.3（30 cm 落球回弹约 23 cm）：<https://web.archive.org/web/20160524232139/www.ittf.com/ittf_handbook/hb.asp?s_number=2>
- Nakashima et al., *Modeling of Rebound Phenomenon of a Rigid Ball with Friction and Elastic Effects*, ACC 2010（球台 `e ≈ 0.93`、`μ ≈ 0.25`）：<http://congres.cran.univ-lorraine.fr/2010/ACC%202010/data/papers/1886.pdf>
- Kawazoe & Suzuki, *Comparison of the 40 mm Ball with the 38 mm Ball Impacted to the Table Tennis Racket*（`e_RB40 = -0.0161 v + 0.8473`）：<https://kawazoe-lab.com/wp-content/uploads/2016/08/20041130.pdf>
- Google DeepMind, *competitive_robot_table_tennis*（MuJoCo 球/台参数与流体系数）：<https://github.com/google-deepmind/competitive_robot_table_tennis>
- HITTER, arXiv:2508.21043（29 关节 50 Hz 全身控制接口）：<https://arxiv.org/abs/2508.21043>
- MuJoCo Solver Parameters 文档：<https://mujoco.readthedocs.io/en/latest/modeling.html#solver-parameters>
