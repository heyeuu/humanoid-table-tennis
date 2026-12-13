"""交互式 MuJoCo 场景查看器。

快捷键：
Enter 发球，Backspace 重置场景，Space 暂停/继续。
"""

from __future__ import annotations

import time

import mujoco.viewer

from humanoid_table_tennis.config import SimulationConfig
from humanoid_table_tennis.simulation import Simulation

# GLFW 键码
KEY_SERVE = 257  # Enter
KEY_RESET = 259  # Backspace
KEY_PAUSE = 32  # Space
MAX_STEPS_PER_FRAME = 200
FRAME_SLEEP_SECONDS = 0.001


def run_viewer(config: SimulationConfig | None = None) -> int:
    """启动被动式查看器并按固定物理步长累加器推进仿真。"""
    sim = Simulation(config=config)
    state = {"reset": False, "serve": False, "paused": False}

    def on_key(keycode: int) -> None:
        if keycode == KEY_RESET:
            state["reset"] = True
        elif keycode == KEY_SERVE:
            state["serve"] = True
        elif keycode == KEY_PAUSE:
            state["paused"] = not state["paused"]

    print("快捷键：Enter 发球，Backspace 重置，Space 暂停/继续")
    with mujoco.viewer.launch_passive(
        sim.model,
        sim.data,
        key_callback=on_key,
    ) as viewer:
        last_wall_time = time.perf_counter()
        accumulator = 0.0
        while viewer.is_running():
            now = time.perf_counter()
            timestep = float(sim.model.opt.timestep)
            max_frame_delta = MAX_STEPS_PER_FRAME * timestep if timestep > 0.0 else 0.0
            frame_delta = min(max(now - last_wall_time, 0.0), max_frame_delta)
            last_wall_time = now

            reset_this_frame = state["reset"]
            if reset_this_frame:
                viewer.sync()
                sim.reset()
                accumulator = 0.0
                state["reset"] = False
            if state["serve"]:
                sim.serve()
                state["serve"] = False

            if state["paused"] or reset_this_frame or timestep <= 0.0:
                accumulator = 0.0
            else:
                accumulator += frame_delta
                steps = int(accumulator / timestep)
                if steps > 0:
                    sim.step(steps)
                    accumulator -= steps * timestep

            viewer.sync()
            time.sleep(FRAME_SLEEP_SECONDS)

    return 0
