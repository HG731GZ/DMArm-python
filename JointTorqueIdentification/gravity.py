"""从端 UR5e 和固定夹钳的关节抗重力矩，支持单帧和整段轨迹。"""

from math import pi
from pathlib import Path
from threading import local

import numpy as np
import pinocchio as pin

from . import AXES


# 标准 DH 表供既有权重的参数校验及离线雅可比使用。各行为 a、d、α、质量及本节 DH 系质心。
# https://www.universal-robots.com/developer/hardware-and-motion/robot-motion-dh-parameters/
UR5E_LINKS = (
    (0.0,     0.1625,  pi / 2, 3.761, (0.0,    -0.02561,  0.00193)),
    (-0.425,  0.0,     0.0,    8.058, (0.2125,  0.0,      0.11336)),
    (-0.3922, 0.0,     0.0,    2.846, (0.15,    0.0,      0.0265)),
    (0.0,     0.1333,  pi / 2, 1.370, (0.0,    -0.0018,   0.01634)),
    (0.0,     0.0997, -pi / 2, 1.300, (0.0,     0.0018,   0.01634)),
    (0.0,     0.0996,  0.0,    0.365, (0.0,     0.0,     -0.001159)),
)
GRAVITY_BASE_M_S2 = (0.0, 0.0, -9.81)  # 基座 Z 轴向上时的物理重力加速度
GRIPPER_MASS_KG = 1.120
GRIPPER_COM_M = (0.008, -0.005, 0.046)  # 夹钳质心在法兰坐标系中的位置
GRIPPER_INERTIA_KG_M2 = (0.001859, 0.001859, 0.001859, 0.0, 0.0, 0.0)

# 检查点保存建模参数。质心处惯量按 UR 的 xx、yy、zz、xy、xz、yz 顺序记录，静力计算只用质量和质心。
GRAVITY_PARAMETERS = {
    "ur5e_standard_dh_links": UR5E_LINKS,
    "gravity_base_m_s2": GRAVITY_BASE_M_S2,
    "gripper_mass_kg": GRIPPER_MASS_KG,
    "gripper_com_flange_m": GRIPPER_COM_M,
    "gripper_inertia_at_com_kg_m2": GRIPPER_INERTIA_KG_M2,
}


def _load_model():
    path = Path(__file__).resolve().parent / "ur_description" / "ur5e.urdf"
    model = pin.buildModelFromUrdf(str(path))
    model.gravity.linear = np.array(GRAVITY_BASE_M_S2)
    # tool0 对应控制器的零偏置工具系，夹钳质心和质心惯量均在此系表达。
    tool = model.frames[model.getFrameId("tool0", pin.BODY)]
    xx, yy, zz, xy, xz, yz = GRIPPER_INERTIA_KG_M2
    inertia = np.array(((xx, xy, xz), (xy, yy, yz), (xz, yz, zz)))
    payload = pin.Inertia(GRIPPER_MASS_KG, np.array(GRIPPER_COM_M), inertia)
    model.appendBodyToJoint(tool.parentJoint, payload, tool.placement)
    return model


_MODEL = _load_model()


class _GravityWorkspace(local):
    """各线程共享固定的刚体模型，各自复用可写的 Pinocchio Data。"""

    def __init__(self):
        self.data = _MODEL.createData()


_workspace = _GravityWorkspace()


def gravity_torque(q) -> np.ndarray:
    """按实际关节角（rad）计算各轴抵消重力所需的电机力矩（N·m），末维为 J1～J6。"""
    q = np.asarray(q, dtype=np.float64)
    if q.shape[-1:] != (AXES,):
        raise ValueError("关节角末维必须是 J1～J6")
    data = _workspace.data
    if q.ndim == 1:
        return pin.computeGeneralizedGravity(_MODEL, data, q)

    torque = np.empty(q.shape, dtype=np.float64)
    for angles, output in zip(q.reshape(-1, AXES), torque.reshape(-1, AXES)):
        output[:] = pin.computeGeneralizedGravity(_MODEL, data, angles)
    return torque
