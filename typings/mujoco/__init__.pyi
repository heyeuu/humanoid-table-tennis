"""项目调用的 MuJoCo API 最小类型声明。"""

from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

class MjOption:
    timestep: float
    integrator: int
    cone: int
    density: float
    viscosity: float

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
    npair: int

    opt: MjOption
    geom_size: NDArray[np.float64]
    geom_pos: NDArray[np.float64]
    geom_type: NDArray[np.int32]
    geom_bodyid: NDArray[np.int32]
    geom_contype: NDArray[np.int32]
    geom_conaffinity: NDArray[np.int32]
    geom_group: NDArray[np.int32]
    geom_friction: NDArray[np.float64]
    geom_fluid: NDArray[np.float64]
    body_pos: NDArray[np.float64]
    body_inertia: NDArray[np.float64]
    site_pos: NDArray[np.float64]
    site_group: NDArray[np.int32]
    body_mass: NDArray[np.float64]
    body_parentid: NDArray[np.int32]
    jnt_qposadr: NDArray[np.int32]
    jnt_dofadr: NDArray[np.int32]
    jnt_range: NDArray[np.float64]
    actuator_trnid: NDArray[np.int32]
    pair_geom1: NDArray[np.int32]
    pair_geom2: NDArray[np.int32]
    pair_solref: NDArray[np.float64]
    pair_solimp: NDArray[np.float64]
    pair_friction: NDArray[np.float64]
    pair_solreffriction: NDArray[np.float64]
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
    qfrc_fluid: NDArray[np.float64]
    ctrl: NDArray[np.float64]
    time: float
    ncon: int
    contact: Any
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
    mjOBJ_PAIR: int

class mjtGeom:
    mjGEOM_SPHERE: int
    mjGEOM_CAPSULE: int
    mjGEOM_CYLINDER: int
    mjGEOM_BOX: int
    mjGEOM_MESH: int

class mjtIntegrator:
    mjINT_EULER: int
    mjINT_IMPLICITFAST: int

class mjtCone:
    mjCONE_PYRAMIDAL: int
    mjCONE_ELLIPTIC: int

def mj_name2id(m: MjModel, objtype: int, name: str) -> int: ...
def mj_id2name(m: MjModel, objtype: int, obj_id: int) -> str | None: ...
def mj_step(m: MjModel, d: MjData) -> None: ...
def mj_forward(m: MjModel, d: MjData) -> None: ...
def mj_kinematics(m: MjModel, d: MjData) -> None: ...
def mj_resetData(m: MjModel, d: MjData) -> None: ...
def mj_resetDataKeyframe(m: MjModel, d: MjData, key: int) -> None: ...
