"""``mujoco.viewer`` 最小类型声明。"""

from collections.abc import Callable
from types import TracebackType

from . import MjData, MjModel

class Handle:
    def is_running(self) -> bool: ...
    def sync(self) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Handle: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

def launch_passive(
    model: MjModel,
    data: MjData,
    *,
    key_callback: Callable[[int], None] | None = None,
    show_left_ui: bool = True,
    show_right_ui: bool = True,
) -> Handle: ...
