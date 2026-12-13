"""共享 pytest fixtures。"""

import mujoco
import pytest

from humanoid_table_tennis.assets import ensure_g1_assets
from humanoid_table_tennis.simulation import load_model


@pytest.fixture(scope="session")
def g1_assets() -> None:
    ensure_g1_assets()


@pytest.fixture(scope="session")
def scene_model(g1_assets: None) -> mujoco.MjModel:
    return load_model()
