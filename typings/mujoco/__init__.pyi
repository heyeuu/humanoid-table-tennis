"""Minimal type stubs for the MuJoCo API used by this project.

MuJoCo 4.1 does not ship a ``py.typed`` marker or ``.pyi`` files.  This stub only
declares the small API surface that the project actually calls; extend it when a
new MuJoCo symbol is used.  Runtime behaviour is covered by pytest.
"""

from typing import Self

import numpy as np
from numpy.typing import NDArray

class MjModel:
    nq: int
    nv: int
    nu: int
    nbody: int
    ngeom: int
    nsite: int
    nlight: int
    njnt: int
    nkey: int

    geom_size: NDArray[np.float64]
    geom_pos: NDArray[np.float64]
    geom_type: NDArray[np.int32]
    body_pos: NDArray[np.float64]
    site_pos: NDArray[np.float64]
    body_mass: NDArray[np.float64]
    body_parentid: NDArray[np.int32]
    jnt_qposadr: NDArray[np.int32]
    jnt_dofadr: NDArray[np.int32]
    jnt_range: NDArray[np.float64]
    actuator_trnid: NDArray[np.int32]
    key_qpos: NDArray[np.float64]
    key_ctrl: NDArray[np.float64]

    @classmethod
    def from_xml_path(cls, path: str) -> Self: ...
    @classmethod
    def from_xml_string(cls, xml: str) -> Self: ...

class MjData:
    def __init__(self, model: MjModel) -> None: ...

    qpos: NDArray[np.float64]
    qvel: NDArray[np.float64]
    ctrl: NDArray[np.float64]
    time: float
    xpos: NDArray[np.float64]
    site_xpos: NDArray[np.float64]
    site_xmat: NDArray[np.float64]
    geom_xpos: NDArray[np.float64]

class mjtObj:
    mjOBJ_UNKNOWN: int
    mjOBJ_BODY: int
    mjOBJ_GEOM: int
    mjOBJ_SITE: int
    mjOBJ_JOINT: int
    mjOBJ_ACTUATOR: int
    mjOBJ_KEY: int
    mjOBJ_LIGHT: int

def mj_name2id(m: MjModel, objtype: int, name: str) -> int: ...
def mj_id2name(m: MjModel, objtype: int, obj_id: int) -> str | None: ...
def mj_step(m: MjModel, d: MjData) -> None: ...
def mj_forward(m: MjModel, d: MjData) -> None: ...
def mj_resetDataKeyframe(m: MjModel, d: MjData, key: int) -> None: ...
