"""交互式 MuJoCo 查看器测试。"""

import time
from collections.abc import Callable
from types import TracebackType

import mujoco
import mujoco.viewer
import pytest

from humanoid_table_tennis import viewer as viewer_module


def test_run_viewer_accumulates_sub_timestep_frames_and_handles_keys(
    g1_assets: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeHandle:
        def __init__(
            self,
            model: mujoco.MjModel,
            data: mujoco.MjData,
            key_callback: Callable[[int], None] | None,
        ) -> None:
            self._model = model
            self._data = data
            self._key_callback = key_callback
            self._iteration = 0
            self._pending_native_reset = False
            self.sync_calls = 0

        def __enter__(self) -> "FakeHandle":
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            return None

        def is_running(self) -> bool:
            self._iteration += 1
            if self._key_callback is not None:
                if self._iteration == 3:
                    self._key_callback(viewer_module.KEY_SERVE)
                elif self._iteration == 4:
                    self._key_callback(viewer_module.KEY_PAUSE)
                elif self._iteration == 5:
                    # 模拟 MuJoCo 原生 Backspace 挂起 Reset，同时触发自定义回调。
                    self._pending_native_reset = True
                    self._key_callback(viewer_module.KEY_RESET)
            return self._iteration <= 5

        def sync(self) -> None:
            self.sync_calls += 1
            if self._pending_native_reset:
                mujoco.mj_resetData(self._model, self._data)
                self._pending_native_reset = False
            observed_times.append(float(self._data.time))
            observed_base_x.append(float(self._data.qpos[0]))

    # 每次循环 0.0006 s：第 1 帧不足 1 步，第 2 帧累计 0.0012 s 后推进 1 步。
    timestamps = iter([0.0, 0.0006, 0.0012, 0.0018, 0.0024, 0.0030])
    observed_times: list[float] = []
    observed_base_x: list[float] = []
    handle_box: list[FakeHandle] = []

    def fake_launch_passive(
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        key_callback: Callable[[int], None] | None = None,
    ) -> FakeHandle:
        handle = FakeHandle(model, data, key_callback)
        handle_box.append(handle)
        return handle

    monkeypatch.setattr(mujoco.viewer, "launch_passive", fake_launch_passive)
    monkeypatch.setattr(time, "perf_counter", lambda: next(timestamps))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    assert viewer_module.run_viewer() == 0
    # 第 5 帧先 sync 消费原生 mj_resetData，再恢复 stand 并 sync，共 6 次 sync。
    assert handle_box[0].sync_calls == 6
    assert observed_times == pytest.approx([0.0, 0.001, 0.001, 0.001, 0.0, 0.0])
    # 倒数第二次 sync 消费原生 Reset（qpos0: x=0），最终一次 sync 停留在 stand（x=-1.77）。
    assert observed_base_x[-2] == pytest.approx(0.0)
    assert observed_base_x[-1] == pytest.approx(-1.77)


def test_run_viewer_tracks_live_model_timestep_changes(
    g1_assets: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeHandle:
        def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
            self._model = model
            self._data = data
            self._iteration = 0

        def __enter__(self) -> "FakeHandle":
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            return None

        def is_running(self) -> bool:
            self._iteration += 1
            return self._iteration <= 2

        def sync(self) -> None:
            observed_times.append(float(self._data.time))
            if self._iteration == 1:
                # 模拟用户在 Physics 面板将 Timestep 从 0.001 改为 0.002。
                self._model.opt.timestep = 0.002

    # 两帧各经过 0.002 s：第 1 帧按 0.001 s 走 2 步（t=0.002），第 2 帧按 0.002 s 走 1 步（t=0.004）。
    timestamps = iter([0.0, 0.002, 0.004])
    observed_times: list[float] = []

    def fake_launch_passive(
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        key_callback: Callable[[int], None] | None = None,
    ) -> FakeHandle:
        del key_callback
        return FakeHandle(model, data)

    monkeypatch.setattr(mujoco.viewer, "launch_passive", fake_launch_passive)
    monkeypatch.setattr(time, "perf_counter", lambda: next(timestamps))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    assert viewer_module.run_viewer() == 0
    assert observed_times == pytest.approx([0.002, 0.004])
