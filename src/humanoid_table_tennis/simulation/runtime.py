"""组合场景仿真运行时封装。"""

from __future__ import annotations

import copy
from collections.abc import Sequence

import mujoco
import numpy as np
from numpy.typing import NDArray

from humanoid_table_tennis.config import SimulationConfig
from humanoid_table_tennis.simulation.scene import (
    BALL_JOINT,
    RACKET_CENTER_SITE,
    STAND_KEY,
    apply_physics_config,
    load_model,
    require_id,
)

Vector = NDArray[np.float64]


def _as_vector(value: Sequence[float], length: int, name: str) -> Vector:
    """校验并返回指定维度的一维有限浮点向量，拒绝布尔元素。"""
    if any(isinstance(item, bool) for item in value):
        raise ValueError(f"{name} 必须是 {length} 维数值向量，实际为 {value!r}")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 必须是 {length} 维数值向量，实际为 {value!r}") from error
    if array.shape != (length,):
        raise ValueError(f"{name} 必须是 {length} 维向量，实际为 {value!r}")
    if not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{name} 必须是有限数值，实际为 {value!r}")
    return array


class Simulation:
    """乒乓球组合场景运行时封装。

    传入外部 ``model`` 时会在内部浅拷贝一份 ``MjModel``，避免覆盖调用方持有的模型参数。
    """

    def __init__(
        self,
        config: SimulationConfig | None = None,
        model: mujoco.MjModel | None = None,
    ) -> None:
        self.config = SimulationConfig() if config is None else config
        self.model = load_model() if model is None else copy.copy(model)
        apply_physics_config(self.model, self.config)
        self.data = mujoco.MjData(self.model)

        self._ball_joint = require_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, BALL_JOINT)
        self._ball_qpos_adr = int(self.model.jnt_qposadr[self._ball_joint])
        self._ball_dof_adr = int(self.model.jnt_dofadr[self._ball_joint])
        self._racket_center = require_id(self.model, mujoco.mjtObj.mjOBJ_SITE, RACKET_CENTER_SITE)
        self._stand_key = require_id(self.model, mujoco.mjtObj.mjOBJ_KEY, STAND_KEY)

        self.reset()

    def reset(self) -> None:
        """将状态重置至 ``stand`` 关键帧并刷新前向运动学。"""
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._stand_key)
        mujoco.mj_forward(self.model, self.data)

    def set_ball_state(
        self,
        position: Sequence[float],
        velocity: Sequence[float] = (0.0, 0.0, 0.0),
        angular_velocity: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        """设置球的世界坐标位置 (m)、线速度 (m/s) 与角速度 (rad/s)。"""
        position_array = _as_vector(position, 3, "position")
        velocity_array = _as_vector(velocity, 3, "velocity")
        angular_array = _as_vector(angular_velocity, 3, "angular_velocity")

        qpos_start = self._ball_qpos_adr
        self.data.qpos[qpos_start : qpos_start + 3] = position_array
        self.data.qpos[qpos_start + 3 : qpos_start + 7] = (1.0, 0.0, 0.0, 0.0)
        dof_start = self._ball_dof_adr
        self.data.qvel[dof_start : dof_start + 3] = velocity_array
        self.data.qvel[dof_start + 3 : dof_start + 6] = angular_array
        mujoco.mj_forward(self.model, self.data)

    def set_joint_targets(self, targets: Sequence[float] | None = None) -> None:
        """设置 29 个关节执行器的位置目标；为 ``None`` 时恢复 ``stand`` 关键帧目标。"""
        if targets is None:
            target_array = self.model.key_ctrl[self._stand_key]
        else:
            target_array = _as_vector(targets, self.model.nu, "targets")
        self.data.ctrl[:] = target_array

    def step(self, steps: int = 1) -> None:
        """向前推进指定数量的物理步，并在步进后刷新运动学派生位置。"""
        if isinstance(steps, bool) or steps < 0:
            raise ValueError(f"steps 必须为非负整数，实际为 {steps!r}")
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)
        if steps > 0:
            mujoco.mj_kinematics(self.model, self.data)

    def serve(
        self,
        position: Sequence[float] = (1.2, 0.0, 1.0),
        velocity: Sequence[float] = (-4.0, 0.0, -1.0),
    ) -> None:
        """从球台对侧发射一个无旋球。"""
        self.set_ball_state(position, velocity)

    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def ball_position(self) -> Vector:
        start = self._ball_qpos_adr
        return np.array(self.data.qpos[start : start + 3], copy=True)

    @property
    def ball_velocity(self) -> Vector:
        start = self._ball_dof_adr
        return np.array(self.data.qvel[start : start + 3], copy=True)

    @property
    def ball_angular_velocity(self) -> Vector:
        start = self._ball_dof_adr
        return np.array(self.data.qvel[start + 3 : start + 6], copy=True)

    @property
    def racket_center(self) -> Vector:
        return np.array(self.data.site_xpos[self._racket_center], copy=True)

    @property
    def base_position(self) -> Vector:
        return np.array(self.data.qpos[:3], copy=True)

    @property
    def base_quaternion(self) -> Vector:
        return np.array(self.data.qpos[3:7], copy=True)

    @property
    def control_decimation(self) -> int:
        return self.config.control_decimation
