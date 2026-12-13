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
        def __init__(self, key_callback: Callable[[int], None] | None) -> None:
            self._key_callback = key_callback
            self._iteration = 0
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
                    self._key_callback(viewer_module.KEY_RESET)
            return self._iteration <= 5

        def sync(self) -> None:
            self.sync_calls += 1
            observed_times.append(float(captured[0].time))

    # 每次循环 0.0006 s：第 1 帧不足 1 步，第 2 帧累计 0.0012 s 后推进 1 步。
    timestamps = iter([0.0, 0.0006, 0.0012, 0.0018, 0.0024, 0.0030])
    captured: list[mujoco.MjData] = []
    observed_times: list[float] = []
    handle_box: list[FakeHandle] = []

    def fake_launch_passive(
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        key_callback: Callable[[int], None] | None = None,
    ) -> FakeHandle:
        captured.append(data)
        handle = FakeHandle(key_callback)
        handle_box.append(handle)
        return handle

    monkeypatch.setattr(mujoco.viewer, "launch_passive", fake_launch_passive)
    monkeypatch.setattr(time, "perf_counter", lambda: next(timestamps))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    assert viewer_module.run_viewer() == 0
    assert handle_box[0].sync_calls == 5
    # 第 1 帧未满 1 ms，第 2 帧累计满 1 ms 推进 1 步，第 4 帧暂停，第 5 帧重置归零。
    assert observed_times == pytest.approx([0.0, 0.001, 0.001, 0.001, 0.0])
